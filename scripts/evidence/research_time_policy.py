"""Overall campaign time policy; per-trajectory deadlines remain independent."""
import math


def remaining_hours(started_at: float, hours: float | None, now: float) -> float | None:
    if hours is None:
        return None
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Overall hours must be positive and finite, or None for no limit")
    return hours - (now - started_at) / 3600


def wall_expired(started_at: float, hours: float | None, now: float) -> bool:
    left = remaining_hours(started_at, hours, now)
    return left is not None and left <= 0
