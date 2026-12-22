import glob
import os
import re

from logic.lib_files import read_status
from logic.lib_time import now_et

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'logs')


def get_cron_pipeline_matrix():
    """Build the scheduled pipeline job matrix and tail of the cron execution log.

    Returns
    -------
    dict
        Dictionary with ``jobs`` (list of job status dicts) and ``cron_log_text`` (tail string).

    Notes
    -----
    [AI written]
    """
    temp_cron_file = os.path.join(LOGS_DIR, 'temp_cron_log.log')
    cron_log_content = ""
    if os.path.exists(temp_cron_file):
        try:
            file_size = os.path.getsize(temp_cron_file)
            read_bytes = min(file_size, 65536)
            with open(temp_cron_file, 'rb') as f:
                if file_size > read_bytes:
                    f.seek(file_size - read_bytes)
                raw = f.read(read_bytes).replace(b'\x00', b'')
            text = raw.decode('utf-8', errors='replace')
            lines = text.splitlines(keepends=True)
            if file_size > read_bytes and len(lines) > 1:
                lines = lines[1:]  # Drop potentially partial leading line after seek
            cron_log_content = "".join(lines[-40:])
        except Exception as e:
            cron_log_content = f"Error reading log: {e}"

    now_dt = now_et()
    cur_m = now_dt.hour * 60 + now_dt.minute
    s_data = read_status()
    cron_status = s_data.get('cron_status', {}) if isinstance(s_data.get('cron_status'), dict) else {}

    def get_job_status(event_key, job_time_str):
        """Resolve the current display status for a scheduled pipeline job.

        Parameters
        ----------
        event_key : str
            Key inside ``status.json['cron_status']``.
        job_time_str : str
            Human-readable scheduled time string (e.g., ``'03:15 AM'`` or ``'5-Min Cadence'``).

        Returns
        -------
        str
            Status label such as ``'Active'``, ``'Completed'``, ``'Running'``, or ``'Scheduled'``.

        Notes
        -----
        [AI written]
        """
        if job_time_str == '5-Min Cadence':
            return 'Active'

        if event_key and event_key in cron_status:
            return cron_status[event_key]

        try:
            parts = job_time_str.split(' ')[0].split(':')
            h, m = int(parts[0]), int(parts[1])
            if 'PM' in job_time_str and h < 12:
                h += 12
            job_m = h * 60 + m
            return 'Completed' if cur_m >= job_m else 'Scheduled'
        except Exception:
            return 'Scheduled'

    edgar_today = s_data.get('edgar_filings_symbols_today', 0)
    pipeline_jobs = [
        {
            'time': '00:00 AM',
            'event': 'daily_status_reset',
            'name': 'Daily System & Status Reset',
            'script': 'lib_files.reset_daily_status()',
            'description': 'Resets daily cron pipeline matrix to Scheduled, cycles EDGAR filing counters, and resets daily status flags.',
            'frequency': 'Daily at 00:00 AM ET',
            'status': get_job_status('daily_status_reset', '00:00 AM')
        },
        {
            'time': '03:15 AM',
            'event': 'sec_edgar_pipeline',
            'name': 'SEC EDGAR Pipeline (CIK · RSS/EFTS · XBRL)',
            'script': 'step_sec_edgar_pipeline()',
            'description': f'Refreshes Ticker→CIK map, scans 10-K/10-Q filings ({edgar_today} matched today), and updates XBRL Parquet store.',
            'frequency': 'Daily at 03:15 AM ET',
            'status': get_job_status('sec_edgar_pipeline', '03:15 AM')
        },
        {
            'time': '04:00 AM',
            'event': 'daily_fundamentals',
            'name': 'Daily Fundamental & Corporate Actions Ingestion',
            'script': 'DM.save_fVar_data() & save_corporate_actions_for_day()',
            'description': 'Writes daily Schwab fundamental variables & corporate splits/dividends into Parquet Lakehouse (with inline retries).',
            'frequency': 'Daily at 04:00 AM ET',
            'status': get_job_status('daily_fundamentals', '04:00 AM')
        },
        {
            'time': '5-Min Cadence',
            'event': 'quote_ingestion',
            'name': 'High-Frequency Quote Ingestion',
            'script': 'DM.save_qVar_data(date, time)',
            'description': 'Pulls live level-1 Schwab quote snapshots across u00 universe and writes atomic 5m ticks to data/staging/ (+ EOD 1d bar snapshot).',
            'frequency': 'Every 5 Mins (288 Daily Bars)',
            'status': 'Active'
        },
        {
            'time': '23:30 PM',
            'event': 'universe_regeneration',
            'name': 'Universe Regeneration & Maintenance',
            'script': 'UM.regen_csv("u00") & backfill',
            'description': 'Re-scans universe criteria, records point-in-time universe_1d snapshot, and backfills missing trading days/new symbols.',
            'frequency': 'Daily at 23:30 PM ET',
            'status': get_job_status('universe_regeneration', '23:30 PM')
        },
        {
            'time': '23:40 PM',
            'event': 'nightly_compaction',
            'name': 'Nightly Staging & Monthly Compaction',
            'script': 'DM.compact_staging_days() & DM.compact_month()',
            'description': 'Compacts staging tick folders into daily files, consolidates monthly Zstd Parquet archives + SHA256SUMS, and refreshes UI cache.',
            'frequency': 'Daily at 23:40 PM ET',
            'status': get_job_status('nightly_compaction', '23:40 PM')
        },
        {
            'time': '23:55 PM',
            'event': 'daily_notification',
            'name': 'Daily System Status Notification',
            'script': 'send_daily_notification()',
            'description': 'Dispatches daily Schwab refresh token countdown and status summary via Ntfy.',
            'frequency': 'Daily at 23:55 PM ET',
            'status': get_job_status('daily_notification', '23:55 PM')
        }
    ]

    return {
        'jobs': pipeline_jobs,
        'cron_log_text': cron_log_content
    }


def get_symbol_change_logs(months_limit=6):
    """Parse recent monthly universe change log files into structured entries.

    Parameters
    ----------
    months_limit : int, optional
        Maximum number of most recent monthly log files to read (default ``6``).

    Returns
    -------
    list[dict]
        List of parsed log entry dicts ordered newest first.

    Notes
    -----
    [AI written]
    """
    pattern = os.path.join(LOGS_DIR, 'universe_change__*.log')
    all_files = glob.glob(pattern)
    
    # Sort files by extracted year and month in descending order
    def parse_file_date(filepath):
        """Extract a sortable ``(year, month)`` tuple from a universe change log filename.

        Parameters
        ----------
        filepath : str
            Path to a ``universe_change__MM_YYYY.log`` file.

        Returns
        -------
        tuple[int, int]
            ``(year, month)`` sort key, or ``(0, 0)`` if the filename does not match.

        Notes
        -----
        [AI written]
        """
        basename = os.path.basename(filepath)
        match = re.search(r'universe_change__(\d{2})_(\d{4})\.log', basename)
        if match:
            month, year = int(match.group(1)), int(match.group(2))
            return (year, month)
        return (0, 0)
        
    sorted_files = sorted(all_files, key=parse_file_date, reverse=True)
    recent_files = sorted_files[:months_limit]
    
    entries = []
    
    for filepath in recent_files:
        filename = os.path.basename(filepath)
        try:
            with open(filepath, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
                for line in reversed(lines):
                    match = re.match(r'^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+-\s+(.*)$', line)
                    if match:
                        timestamp, text = match.group(1), match.group(2)
                        
                        entry_type = 'info'
                        added_count = 0
                        removed_count = 0
                        added_symbols = []
                        removed_symbols = []
                        
                        if text.startswith('Added'):
                            entry_type = 'add'
                            m_add = re.match(r'Added (\d+)\s*(?:stocks|symbols)?:\s*(.*)', text, re.IGNORECASE)
                            if m_add:
                                added_count = int(m_add.group(1))
                                added_symbols = [s.strip() for s in m_add.group(2).split(',') if s.strip()]
                        elif text.startswith('Removed'):
                            entry_type = 'remove'
                            m_rem = re.match(r'Removed (\d+)\s*(?:stocks|symbols)?:\s*(.*)', text, re.IGNORECASE)
                            if m_rem:
                                removed_count = int(m_rem.group(1))
                                removed_symbols = [s.strip() for s in m_rem.group(2).split(',') if s.strip()]
                        elif 'Generated universe' in text:
                            entry_type = 'regen'
                            
                        entries.append({
                            'timestamp': timestamp,
                            'text': text,
                            'type': entry_type,
                            'added_count': added_count,
                            'removed_count': removed_count,
                            'added_symbols': added_symbols,
                            'removed_symbols': removed_symbols,
                            'file': filename
                        })
                    else:
                        entries.append({
                            'timestamp': 'N/A',
                            'text': line,
                            'type': 'info',
                            'added_count': 0,
                            'removed_count': 0,
                            'added_symbols': [],
                            'removed_symbols': [],
                            'file': filename
                        })
        except Exception as e:
            print(f"Error reading log {filename}: {e}")
            
    return entries


def get_system_error_logs():
    """Collect reversed log lines from all ``*error*.log`` files under ``logs/``.

    Returns
    -------
    list[dict]
        List of dictionaries each containing ``filename`` and ``line``.

    Notes
    -----
    [AI written]
    """
    pattern = os.path.join(LOGS_DIR, '*error*.log')
    error_files = sorted(glob.glob(pattern), reverse=True)
    
    error_entries = []
    
    for filepath in error_files:
        filename = os.path.basename(filepath)
        try:
            with open(filepath, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
                for line in reversed(lines):
                    error_entries.append({
                        'filename': filename,
                        'line': line
                    })
        except Exception as e:
            print(f"Error reading error log {filename}: {e}")
            
    return error_entries
