"""Textbook replenishment policy maths (generic methods, no vendor-specific logic).

    safety stock   = z x sigma(daily demand) x sqrt(lead time in days)
    reorder point  = mean daily demand x lead time + safety stock
    max stock      = reorder point + mean daily demand x review/cover days

z is the standard normal quantile for the cycle service level, e.g. 0.95 -> 1.645.
Stock quantities are rounded up to whole units, so a policy never under-covers.
"""

from __future__ import annotations

import math
from statistics import NormalDist


def z_for_service_level(service_level: float) -> float:
    """Standard normal quantile for a cycle service level strictly between 0 and 1."""
    if not 0 < service_level < 1:
        raise ValueError(f"service_level must be between 0 and 1 (exclusive), got {service_level}")
    return NormalDist().inv_cdf(service_level)


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} must not be negative, got {value}")


def safety_stock(service_level: float, sigma_daily_demand: float, lead_time_days: float) -> int:
    """z x sigma x sqrt(lead time), rounded up; never below zero."""
    _check_non_negative(sigma_daily_demand=sigma_daily_demand, lead_time_days=lead_time_days)
    z = z_for_service_level(service_level)
    return max(0, math.ceil(z * sigma_daily_demand * math.sqrt(lead_time_days)))


def reorder_point(mean_daily_demand: float, lead_time_days: float, safety_stock_units: int) -> int:
    """Mean demand over the lead time plus safety stock, rounded up."""
    _check_non_negative(
        mean_daily_demand=mean_daily_demand,
        lead_time_days=lead_time_days,
        safety_stock_units=safety_stock_units,
    )
    return math.ceil(mean_daily_demand * lead_time_days + safety_stock_units)


def max_stock(reorder_point_units: int, mean_daily_demand: float, cover_days: float) -> int:
    """Reorder point plus a fixed number of days of average demand, rounded up."""
    _check_non_negative(
        reorder_point_units=reorder_point_units,
        mean_daily_demand=mean_daily_demand,
        cover_days=cover_days,
    )
    return math.ceil(reorder_point_units + mean_daily_demand * cover_days)
