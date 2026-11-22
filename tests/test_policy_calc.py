"""Policy maths tests: no database needed."""

import math

import pytest

from db.policy_calc import max_stock, reorder_point, safety_stock, z_for_service_level


@pytest.mark.parametrize(
    ("service_level", "expected_z"),
    [(0.50, 0.0), (0.90, 1.2816), (0.95, 1.6449), (0.98, 2.0537), (0.99, 2.3263)],
)
def test_z_matches_normal_tables(service_level, expected_z):
    assert z_for_service_level(service_level) == pytest.approx(expected_z, abs=1e-4)


@pytest.mark.parametrize("bad", [0, 1, -0.1, 1.5])
def test_z_rejects_service_level_outside_open_interval(bad):
    with pytest.raises(ValueError):
        z_for_service_level(bad)


def test_safety_stock_worked_example():
    # 0.95 -> z 1.6449; sigma 4; lead time 9 days -> 1.6449 * 4 * 3 = 19.74 -> 20
    assert safety_stock(0.95, 4.0, 9) == 20


def test_safety_stock_zero_when_no_variability():
    assert safety_stock(0.98, 0.0, 14) == 0


def test_safety_stock_never_negative_below_50_percent_service():
    assert safety_stock(0.30, 5.0, 10) == 0


def test_reorder_point_worked_example():
    # 10 a day for 9 days + 20 safety stock
    assert reorder_point(10.0, 9, 20) == 110


def test_reorder_point_rounds_up():
    assert reorder_point(0.35, 7, 2) == math.ceil(0.35 * 7 + 2)


def test_reorder_point_at_least_safety_stock():
    ss = safety_stock(0.97, 3.2, 21)
    assert reorder_point(0.0, 21, ss) >= ss


def test_max_stock_at_least_reorder_point():
    assert max_stock(110, 10.0, 28) == 390
    assert max_stock(110, 0.0, 28) == 110


@pytest.mark.parametrize(
    "call",
    [
        lambda: safety_stock(0.95, -1, 5),
        lambda: safety_stock(0.95, 1, -5),
        lambda: reorder_point(-1, 5, 0),
        lambda: max_stock(10, 1, -1),
    ],
)
def test_negative_inputs_rejected(call):
    with pytest.raises(ValueError):
        call()
