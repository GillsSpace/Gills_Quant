from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Sequence
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")


def now_et() -> datetime:
    """Return the current timezone-aware datetime in America/New_York.

    Returns
    -------
    datetime
        Current Eastern Time timestamp with ``ET_TZ`` timezone info.

    Notes
    -----
    [AI written]
    """
    return datetime.now(ET_TZ)


@lru_cache(maxsize=1)
def _get_xnys_calendar():
    """Return a cached ``exchange_calendars`` XNYS calendar instance.

    Returns
    -------
    ExchangeCalendar
        NYSE (``XNYS``) trading calendar object.

    Notes
    -----
    [AI written]
    """
    import exchange_calendars as xcals
    return xcals.get_calendar("XNYS")


def _coerce_date_str(day_or_dt: str | date | datetime | None = None) -> str:
    """Normalize a date, datetime, string, or ``None`` into a ``YYYY-MM-DD`` string in ET.

    Parameters
    ----------
    day_or_dt : str or date or datetime or None, optional
        Date input to normalize; defaults to the current ET date when ``None``.

    Returns
    -------
    str
        Date string formatted as ``YYYY-MM-DD``.

    Notes
    -----
    [AI written]
    """
    if day_or_dt is None:
        return now_et().strftime("%Y-%m-%d")
    if isinstance(day_or_dt, datetime):
        if day_or_dt.tzinfo is not None:
            day_or_dt = day_or_dt.astimezone(ET_TZ)
        return day_or_dt.strftime("%Y-%m-%d")
    if isinstance(day_or_dt, date):
        return day_or_dt.strftime("%Y-%m-%d")
    return str(day_or_dt)[:10]


@lru_cache(maxsize=8192)
def _nyse_session_info(d_str: str) -> tuple[bool, str]:
    """Look up whether a date is an open NYSE session and its regular close time in ET.

    Parameters
    ----------
    d_str : str
        Date string in ``YYYY-MM-DD`` format.

    Returns
    -------
    tuple[bool, str]
        Pair of ``(is_open_session, close_time_et)`` where ``close_time_et`` is ``HH:MM``.

    Notes
    -----
    Falls back to weekday-only detection with a ``16:00`` close if ``exchange_calendars`` fails.
    [AI written]
    """
    try:
        cal = _get_xnys_calendar()
        if not cal.is_session(d_str):
            return False, "16:00"
        close_ts = cal.session_close(d_str).tz_convert("America/New_York")
        return True, close_ts.strftime("%H:%M")
    except Exception:
        return datetime.strptime(d_str, "%Y-%m-%d").weekday() < 5, "16:00"


def is_nyse_trading_day(day_or_dt: str | date | datetime | None = None) -> bool:
    """Check whether the given date is an open NYSE trading session.

    Parameters
    ----------
    day_or_dt : str or date or datetime or None, optional
        Date to check; defaults to the current ET date when ``None``.

    Returns
    -------
    bool
        ``True`` if the date is an open NYSE session (excludes weekends and holidays).

    Notes
    -----
    [AI written]
    """
    return _nyse_session_info(_coerce_date_str(day_or_dt))[0]


def get_nyse_close_time(day_or_dt: str | date | datetime | None = None) -> str:
    """Get the NYSE regular session close time in Eastern Time.

    Parameters
    ----------
    day_or_dt : str or date or datetime or None, optional
        Date to inspect; defaults to the current ET date when ``None``.

    Returns
    -------
    str
        Close time formatted as ``HH:MM`` (``'16:00'`` normally, ``'13:00'`` on early closes).

    Notes
    -----
    Early-close half-days include Black Friday, July 3, and Dec 24.
    [AI written]
    """
    return _nyse_session_info(_coerce_date_str(day_or_dt))[1]


def get_nyse_trading_days(start_day: str, end_day: str) -> list[str]:
    """Return sorted NYSE open session date strings within an inclusive range.

    Parameters
    ----------
    start_day : str
        Inclusive start date in ``YYYY-MM-DD`` format.
    end_day : str
        Inclusive end date in ``YYYY-MM-DD`` format.

    Returns
    -------
    list[str]
        Sorted ``YYYY-MM-DD`` strings for open NYSE sessions in ``[start_day, end_day]``.

    Notes
    -----
    [AI written]
    """
    s_str = _coerce_date_str(start_day)
    e_str = _coerce_date_str(end_day)
    if s_str > e_str:
        return []
    try:
        cal = _get_xnys_calendar()
        sessions = cal.sessions_in_range(s_str, e_str)
        return [s.strftime("%Y-%m-%d") for s in sessions]
    except Exception:
        return return_day_str_range(s_str, e_str, exclude_weekends=True)


def get_nyse_close_map(days: Sequence[str]) -> dict[str, str]:
    """Build a mapping from date strings to NYSE regular session close times in ET.

    Parameters
    ----------
    days : Sequence[str]
        Sequence of date strings (at least ``YYYY-MM-DD`` prefix).

    Returns
    -------
    dict[str, str]
        Mapping of ``{YYYY-MM-DD: 'HH:MM'}`` close times for each provided day.

    Notes
    -----
    [AI written]
    """
    return {str(d)[:10]: get_nyse_close_time(str(d)[:10]) for d in days}


def is_nyse_rth(dt: datetime | None = None) -> bool:
    """Check whether a timestamp falls within NYSE regular trading hours.

    Parameters
    ----------
    dt : datetime or None, optional
        Timestamp to evaluate; defaults to the current ET datetime when ``None``.

    Returns
    -------
    bool
        ``True`` if ``dt`` is on an open NYSE session between ``09:30`` and ``close_et`` inclusive.

    Notes
    -----
    [AI written]
    """
    cur = dt.astimezone(ET_TZ) if (dt is not None and dt.tzinfo is not None) else (dt or now_et())
    if not is_nyse_trading_day(cur):
        return False
    t_str = cur.strftime("%H:%M")
    close_str = get_nyse_close_time(cur)
    return "09:30" <= t_str <= close_str


def round_to_nearest_5m(dt: datetime) -> datetime:
    """Round a datetime object to the nearest 5-minute boundary.

    Parameters
    ----------
    dt : datetime
        Datetime value to round.

    Returns
    -------
    datetime
        Datetime rounded to the nearest 5 minutes with seconds and microseconds zeroed.

    Notes
    -----
    [Wills]
    """
    discard = timedelta(minutes=dt.minute % 5,
                        seconds=dt.second,
                        microseconds=dt.microsecond)
    dt -= discard
    if discard >= timedelta(minutes=2.5):
        dt += timedelta(minutes=5)
    return dt


def return_datetime_shift(dt: datetime, mins: int = None, n: int = None) -> datetime:
    """Shift a datetime object forward or backward by minutes or 5-minute intervals.

    Parameters
    ----------
    dt : datetime
        Base datetime to shift.
    mins : int, optional
        Number of minutes to shift; takes precedence over ``n``.
    n : int, optional
        Number of 5-minute intervals to shift when ``mins`` is ``None``.

    Returns
    -------
    datetime
        Shifted datetime, or the original ``dt`` if both ``mins`` and ``n`` are ``None``.

    Notes
    -----
    [Wills]
    """
    if mins is not None:
        shifted_dt = dt + timedelta(minutes=mins)
    elif n is not None:
        shifted_dt = dt + timedelta(minutes=5 * n)
    else:
        shifted_dt = dt
    return shifted_dt


def return_time_str_range(start: str, end: str = None, n=None) -> list:
    """Generate a list of ``HH:MM`` time strings spaced at 5-minute intervals.

    Parameters
    ----------
    start : str
        Inclusive start time in ``HH:MM`` format (or ``None`` when using ``end`` and ``n``).
    end : str, optional
        Inclusive end time in ``HH:MM`` format.
    n : int, optional
        Number of 5-minute intervals to emit starting at ``start`` or ending at ``end``.

    Returns
    -------
    list
        Ordered list of ``HH:MM`` time strings in 5-minute increments.

    Notes
    -----
    [Wills]
    """
    time_range = []
    if n is None:
        start_dt = datetime.strptime(start, "%H:%M")
        end_dt = datetime.strptime(end, "%H:%M")
        current_dt = start_dt
        while current_dt <= end_dt:
            time_range.append(current_dt.strftime("%H:%M"))
            current_dt += timedelta(minutes=5)
    elif n is not None:
        if start is not None:
            start_dt = datetime.strptime(start, "%H:%M")
            for i in range(n):
                time_range.append(start_dt.strftime("%H:%M"))
                start_dt += timedelta(minutes=5)
        elif end is not None:
            end_dt = datetime.strptime(end, "%H:%M")
            for i in range(n):
                time_range.append(end_dt.strftime("%H:%M"))
                end_dt -= timedelta(minutes=5)
            time_range.reverse()
    return time_range


def return_day_str_range(start: str, end: str = None, n=None, exclude_weekends: bool = False) -> list:
    """Generate a list of ``YYYY-MM-DD`` date strings spaced at daily intervals.

    Parameters
    ----------
    start : str
        Inclusive start date in ``YYYY-MM-DD`` format (or ``None`` when using ``end`` and ``n``).
    end : str, optional
        Inclusive end date in ``YYYY-MM-DD`` format.
    n : int, optional
        Number of daily entries to emit starting at ``start`` or ending at ``end``.
    exclude_weekends : bool, optional
        If ``True``, omit Saturdays and Sundays from the generated list.

    Returns
    -------
    list
        Ordered list of ``YYYY-MM-DD`` date strings.

    Notes
    -----
    [AI re-factored]
    """
    day_range = []
    if n is None:
        start_dt = datetime.strptime(start, "%Y-%m-%d")
        end_dt = datetime.strptime(end, "%Y-%m-%d")
        current_dt = start_dt
        while current_dt <= end_dt:
            if not (exclude_weekends and current_dt.weekday() >= 5):
                day_range.append(current_dt.strftime("%Y-%m-%d"))
            current_dt += timedelta(days=1)
    elif n is not None:
        if start is not None:
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            while len(day_range) < n:
                if not (exclude_weekends and start_dt.weekday() >= 5):
                    day_range.append(start_dt.strftime("%Y-%m-%d"))
                start_dt += timedelta(days=1)
        elif end is not None:
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            while len(day_range) < n:
                if not (exclude_weekends and end_dt.weekday() >= 5):
                    day_range.append(end_dt.strftime("%Y-%m-%d"))
                end_dt -= timedelta(days=1)
            day_range.reverse()
    return day_range


def return_time_str_shift(time_str: str, mins: int = None, n: int = None) -> str:
    """Shift an ``HH:MM`` time string by minutes or 5-minute intervals.

    Parameters
    ----------
    time_str : str
        Base time string in ``HH:MM`` format.
    mins : int, optional
        Number of minutes to shift; takes precedence over ``n``.
    n : int, optional
        Number of 5-minute intervals to shift when ``mins`` is ``None``.

    Returns
    -------
    str
        Shifted time string in ``HH:MM`` format.

    Notes
    -----
    [AI re-factored]
    """
    time_dt = datetime.strptime(time_str, "%H:%M")
    if mins is not None:
        shifted_dt = time_dt + timedelta(minutes=mins)
    elif n is not None:
        shifted_dt = time_dt + timedelta(minutes=5 * n)
    else:
        shifted_dt = time_dt
    return shifted_dt.strftime("%H:%M")
