from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")
UTC = timezone.utc
START_AT = datetime(2026, 11, 2, 9, 30, tzinfo=NY)
LAST_RELEASE_AT = datetime(2027, 10, 29, 15, 30, tzinfo=NY)
FINAL_EXIT_AT = datetime(2027, 11, 1, 10, 30, tzinfo=NY)
FULL_HOLIDAYS = frozenset(
    {
        date(2026, 11, 26),
        date(2026, 12, 25),
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
    }
)
HALF_DAYS = frozenset({date(2026, 11, 27), date(2026, 12, 24)})
RELEASE_TIMES = tuple(time(hour, 30) for hour in (9, 10, 11, 12, 14, 15))
HALF_DAY_TIMES = RELEASE_TIMES[:4]


def aware(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError("A timezone-aware timestamp is required")
    return value.astimezone(NY)


def is_trading_day(day: date) -> bool:
    return day.weekday() < 5 and day not in FULL_HOLIDAYS


def weekly_training_day(day: date) -> date | None:
    """This NY ISO week's Monday, or Tuesday only when Monday is closed.

    A Tuesday fallback never shifts the observation window: its source week
    remains the preceding Monday through Sunday. There is no Wednesday fallback.
    """
    if not isinstance(day, date) or isinstance(day, datetime):
        raise ValueError("An explicit New York calendar date is required")
    monday = day - timedelta(days=day.weekday())
    if is_trading_day(monday):
        return monday
    tuesday = monday + timedelta(days=1)
    return tuesday if is_trading_day(tuesday) else None


def session_nodes(day: date) -> tuple[datetime, ...]:
    if not is_trading_day(day):
        return ()
    times = HALF_DAY_TIMES if day in HALF_DAYS else RELEASE_TIMES
    return tuple(datetime.combine(day, slot, NY) for slot in times)


def week_bounds(at: datetime | str) -> tuple[datetime, datetime]:
    """NY ISO week [Monday 00:00, next Monday 00:00), including DST changes."""
    day = aware(at).date()
    monday = day - timedelta(days=day.weekday())
    return datetime.combine(monday, time(), NY), datetime.combine(
        monday + timedelta(days=7), time(), NY
    )


class NYSEMarketHoursClock:
    """Actual open hours, not release counts; half-days close at 13:00 NY.

    These verified dates cover the historical training and full live period.
    A close boundary is integrated only; this creates no trading/valuation node.
    """

    first_date = date(2026, 10, 19)
    last_date = date(2027, 11, 1)
    version = "nyse-open-hours-2026-10-19_2027-11-01/2"

    def __init__(self):
        self._hours_cache = {}

    def to_dict(self):
        return {
            "version": self.version,
            "timezone": "America/New_York",
            "first_date": self.first_date.isoformat(),
            "last_date": self.last_date.isoformat(),
            "regular_open": "09:30",
            "regular_close": "16:00",
            "half_day_close": "13:00",
            "holidays": sorted(d.isoformat() for d in FULL_HOLIDAYS),
            "half_days": sorted(d.isoformat() for d in HALF_DAYS),
        }

    def hours(self, then, as_of):
        begin, end = aware(then), aware(as_of)
        lower = datetime.combine(self.first_date, time(), NY)
        upper = datetime.combine(self.last_date + timedelta(days=1), time(), NY)
        if begin > end or begin < lower or end > upper:
            raise ValueError(
                "Ordered times inside the verified market-clock coverage are required"
            )
        signature = (
            self.version,
            self.first_date,
            self.last_date,
            tuple(sorted(FULL_HOLIDAYS)),
            tuple(sorted(HALF_DAYS)),
        )
        key = (signature, begin.timestamp(), end.timestamp())
        cached = self._hours_cache.get(key)
        if cached is not None:
            return cached
        day = begin.date()
        seconds = 0.0
        while day <= end.date():
            if is_trading_day(day):
                opening = datetime.combine(day, time(9, 30), NY)
                closing = datetime.combine(
                    day, time(13) if day in HALF_DAYS else time(16), NY
                )
                start = max(begin, opening)
                finish = min(end, closing)
                if finish > start:
                    seconds += finish.timestamp() - start.timestamp()
            day += timedelta(days=1)
        result = seconds / 3600.0
        if len(self._hours_cache) >= 65536:
            self._hours_cache.clear()
        self._hours_cache[key] = result
        return result
