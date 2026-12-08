from datetime import date, datetime, timedelta
from functools import lru_cache
from typing import Sequence
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")


def now_et() -> datetime:
    """Returns current timezone-aware datetime in America/New_York."""
    return datetime.now(ET_TZ)


@lru_cache(maxsize=1)
def _get_xnys_calendar():
    import exchange_calendars as xcals
    return xcals.get_calendar("XNYS")


def _coerce_date_str(day_or_dt: str | date | datetime | None = None) -> str:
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
    try:
        cal = _get_xnys_calendar()
        if not cal.is_session(d_str):
            return False, "16:00"
        close_ts = cal.session_close(d_str).tz_convert("America/New_York")
        return True, close_ts.strftime("%H:%M")
    except Exception:
        return datetime.strptime(d_str, "%Y-%m-%d").weekday() < 5, "16:00"


def is_nyse_trading_day(day_or_dt: str | date | datetime | None = None) -> bool:
    """Returns True if the given date is an open NYSE session (excludes weekends & NYSE holidays)."""
    return _nyse_session_info(_coerce_date_str(day_or_dt))[0]


def get_nyse_close_time(day_or_dt: str | date | datetime | None = None) -> str:
    """
    Returns NYSE regular session close time in ET (`'16:00'` on normal sessions,
    `'13:00'` on early-close half-days such as Black Friday, July 3, and Dec 24).
    """
    return _nyse_session_info(_coerce_date_str(day_or_dt))[1]


def get_nyse_trading_days(start_day: str, end_day: str) -> list[str]:
    """Returns sorted NYSE open session date strings (`YYYY-MM-DD`) in `[start_day, end_day]`."""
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
    """Returns a `{YYYY-MM-DD: 'HH:MM'}` close-time map for the given NYSE trading days."""
    return {str(d)[:10]: get_nyse_close_time(str(d)[:10]) for d in days}


def is_nyse_rth(dt: datetime | None = None) -> bool:
    """Returns True when `dt` falls within active NYSE regular trading hours (`09:30` .. `close_et`)."""
    cur = dt.astimezone(ET_TZ) if (dt is not None and dt.tzinfo is not None) else (dt or now_et())
    if not is_nyse_trading_day(cur):
        return False
    t_str = cur.strftime("%H:%M")
    close_str = get_nyse_close_time(cur)
    return "09:30" <= t_str <= close_str


def round_to_nearest_5m(dt: datetime) -> datetime:
    """Round a datetime object to the nearest 5 minutes."""
    discard = timedelta(minutes=dt.minute % 5,
                        seconds=dt.second,
                        microseconds=dt.microsecond)
    dt -= discard
    if discard >= timedelta(minutes=2.5):
        dt += timedelta(minutes=5)
    return dt


def return_datetime_shift(dt: datetime, mins: int = None, n: int = None) -> datetime:
    """Return a datetime object shifted by a certain number of minutes or 5-minute intervals."""
    if mins is not None:
        shifted_dt = dt + timedelta(minutes=mins)
    elif n is not None:
        shifted_dt = dt + timedelta(minutes=5 * n)
    else:
        shifted_dt = dt
    return shifted_dt


def return_time_str_range(start: str, end: str = None, n=None) -> list:
    """
    Return a list of time strings in 5 minute intervals

    If start and end are provided, return the range between them.
    If start and n are provided, return n intervals starting from start.
    If end and n are provided, return n intervals ending at end.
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
    """
    Return a list of day strings in daily intervals

    If start and end are provided, return the range between them.
    If start and n are provided, return n intervals starting from start.
    If end and n are provided, return n intervals ending at end.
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
    """Return a time string shifted by a certain number of minutes or 5-minute intervals."""
    time_dt = datetime.strptime(time_str, "%H:%M")
    if mins is not None:
        shifted_dt = time_dt + timedelta(minutes=mins)
    elif n is not None:
        shifted_dt = time_dt + timedelta(minutes=5 * n)
    else:
        shifted_dt = time_dt
    return shifted_dt.strftime("%H:%M")
