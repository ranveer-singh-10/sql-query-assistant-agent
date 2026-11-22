"""Build and populate the inventory database with synthetic data.

    python db/seed.py            # fresh database only; refuses if data already exists
    python db/seed.py --reset    # drop everything and rebuild
    python db/seed.py --database inventory_eval   # the evaluation database (created if missing)

Runs as the admin/owner role (POSTGRES_USER). Steps, all in one transaction:
  1. drop existing objects, apply db/schema.sql and db/roles.sql
  2. set the app_writer and agent_reader passwords from .env
  3. generate reference data, daily sales, purchase orders, a baseline forecast,
     replenishment policies and stock levels
  4. write the ground-truth demand pattern of each item to data/item_patterns.csv

The evaluation database gets exactly the same data, plus the eval_runner grading role (db/eval_roles.sql).

Everything uses a fixed random seed and fixed dates (no "today"), so every rebuild is
identical and evaluation reference answers never drift. Synthetic data only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from psycopg import sql

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from db.connection import connect, conninfo, eval_db, main_db  # noqa: E402
from db.policy_calc import max_stock, reorder_point, safety_stock  # noqa: E402

SEED = 42
HISTORY_START = date(2023, 1, 1)
HISTORY_END = date(2025, 12, 31)          # 3 years of daily sales (2024 is a leap year)
DISCONTINUED_AFTER = date(2025, 6, 30)    # last sales date for discontinued items
OLD_POLICY_FROM = date(2025, 1, 1)
CURRENT_POLICY_FROM = date(2026, 1, 1)
FORECAST_HISTORY_END = HISTORY_END        # end of a complete calendar month
FORECAST_WINDOW_MONTHS = 3
FORECAST_HORIZON_MONTHS = 12
MAX_STOCK_COVER_DAYS = 28
SEED_TIMESTAMP = datetime(2025, 12, 31, 23, 0, tzinfo=timezone.utc)

PATTERNS_CSV = ROOT / "data" / "item_patterns.csv"
TABLES = [
    "forecasts", "forecast_runs", "replenishment_policies", "purchase_orders",
    "stock_levels", "sales_history", "items", "suppliers", "locations",
]

LOCATIONS = [
    # code, name, region, demand multiplier
    ("NTH", "Northern Distribution Centre", "North", 1.3),
    ("MID", "Midlands Warehouse", "Midlands", 1.0),
    ("STH", "Southern Branch", "South", 0.7),
]

SUPPLIERS = [
    # name, country, default lead time (days), minimum order value
    ("Northbridge Supplies", "United Kingdom", 7, 250),
    ("Harbour Industrial", "United Kingdom", 10, 500),
    ("Greenfield Tools", "Germany", 21, 1000),
    ("Summit Electrical", "United Kingdom", 14, 300),
    ("Riverside Plumbing Supply", "Netherlands", 12, 400),
    ("Oakline Safety", "Poland", 28, 750),
    ("Brightway Trading", "United Kingdom", 5, 150),
]

# category -> (SKU prefix, cycle service level target, supplier indexes, item names)
CATEGORIES = {
    "Fasteners": ("FAS", 0.95, [0, 6], [
        "M6 hex bolt, box of 100", "M8 hex bolt, box of 50", "M6 nyloc nut, box of 100",
        "M8 washer, box of 200", "Wood screw 4x40, box of 200", "Wood screw 5x60, box of 100",
        "Wall plug 6mm, pack of 100", "Coach screw 8x100, box of 25", "Rivet 4mm, box of 500",
        "Threaded rod M10, 1m",
    ]),
    "Electrical": ("ELE", 0.97, [3, 1], [
        "13A plug top", "Double socket, white", "Single switch, white", "2.5mm twin and earth, 50m",
        "1.5mm twin and earth, 50m", "LED batten 4ft", "Junction box 30A", "Cable ties 200mm, pack of 100",
        "Consumer unit 10-way", "RCD 63A",
    ]),
    "Plumbing": ("PLB", 0.95, [4, 1], [
        "15mm copper pipe, 3m", "22mm copper pipe, 3m", "15mm push-fit elbow", "22mm push-fit tee",
        "PTFE tape", "Radiator valve pair", "Basin waste", "Flexible tap connector 300mm",
        "Isolating valve 15mm", "Silicone sealant, white",
    ]),
    "Tools": ("TOL", 0.90, [2, 6], [
        "Claw hammer 16oz", "Screwdriver set, 6 piece", "Tape measure 5m", "Spirit level 600mm",
        "Hacksaw", "Utility knife", "Adjustable spanner 250mm", "SDS drill bit set",
        "Combination pliers", "Socket set, 40 piece",
    ]),
    "Safety": ("SAF", 0.98, [5, 0], [
        "Safety glasses", "Hi-vis vest, size L", "Nitrile gloves, box of 100", "Ear defenders",
        "Dust mask FFP2, pack of 10", "Safety boots, size 9", "Hard hat, white", "First aid kit",
        "Knee pads", "Fire extinguisher 2kg",
    ]),
}

# Pattern mix across the 50 items.
PATTERN_COUNTS = {"steady": 15, "seasonal": 12, "trending": 10, "slow_moving": 13}

# Day-of-week demand shape (Monday first), normalised to average 1.
DOW = np.array([1.10, 1.10, 1.05, 1.05, 1.15, 0.85, 0.70])
DOW = DOW / DOW.mean()


@dataclass
class Item:
    item_id: int
    sku: str
    name: str
    category: str
    unit_cost: float
    unit_price: float
    supplier_idx: int
    lead_time_days: int
    is_active: bool
    pattern: str
    base_daily_rate: float = 0.0
    seasonal_amplitude: float = 0.0
    seasonal_peak_day: int = 0
    annual_trend: float = 0.0
    sale_probability: float = 0.0


def build_items(rng: np.random.Generator) -> list[Item]:
    patterns = [p for p, n in PATTERN_COUNTS.items() for _ in range(n)]
    rng.shuffle(patterns)
    items: list[Item] = []
    for category, (prefix, _sl, supplier_idxs, names) in CATEGORIES.items():
        for n, name in enumerate(names, start=1):
            supplier_idx = supplier_idxs[0] if rng.random() < 0.7 else supplier_idxs[1]
            base_lead = SUPPLIERS[supplier_idx][2]
            unit_cost = round(float(rng.lognormal(mean=2.3, sigma=0.9)), 2)
            item = Item(
                item_id=len(items) + 1,
                sku=f"{prefix}-{n:03d}",
                name=name,
                category=category,
                unit_cost=unit_cost,
                unit_price=round(unit_cost * float(rng.uniform(1.3, 1.8)), 2),
                supplier_idx=supplier_idx,
                lead_time_days=int(max(2, base_lead + rng.integers(-2, 4))),
                is_active=True,
                pattern=patterns[len(items)],
            )
            if item.pattern == "slow_moving":
                item.sale_probability = round(float(rng.uniform(0.05, 0.25)), 3)
                item.base_daily_rate = round(float(rng.uniform(1.0, 2.5)), 2)  # mean units per sale
            else:
                item.base_daily_rate = round(float(rng.uniform(4, 30)), 2)
            if item.pattern == "seasonal":
                item.seasonal_amplitude = round(float(rng.uniform(0.3, 0.6)), 2)
                item.seasonal_peak_day = int(rng.integers(1, 366))
            if item.pattern == "trending":
                item.annual_trend = round(float(rng.choice([-1, 1, 1]) * rng.uniform(0.15, 0.5)), 2)
            items.append(item)

    # Two steady items are discontinued part-way through 2025.
    steady = [i for i in items if i.pattern == "steady"]
    for item in rng.choice(steady, size=2, replace=False):
        item.is_active = False
    return items


def generate_sales(rng: np.random.Generator, items: list[Item], days: list[date]) -> np.ndarray:
    """Daily quantity sold, shape (items, locations, days)."""
    t = np.arange(len(days))
    doy = np.array([d.timetuple().tm_yday for d in days])
    dow = DOW[np.array([d.weekday() for d in days])]
    cutoff = days.index(DISCONTINUED_AFTER)
    qty = np.zeros((len(items), len(LOCATIONS), len(days)), dtype=np.int64)

    for i, item in enumerate(items):
        for j, (*_, loc_mult) in enumerate(LOCATIONS):
            if item.pattern == "slow_moving":
                p = min(0.95, item.sale_probability * loc_mult)
                sold = rng.random(len(days)) < p
                sizes = 1 + rng.poisson(item.base_daily_rate - 1, len(days))
                q = np.where(sold, sizes, 0)
            else:
                factor = np.ones(len(days))
                if item.pattern == "seasonal":
                    factor = 1 + item.seasonal_amplitude * np.cos(
                        2 * np.pi * (doy - item.seasonal_peak_day) / 365.25)
                elif item.pattern == "trending":
                    factor = (1 + item.annual_trend) ** (t / 365.25)
                q = rng.poisson(item.base_daily_rate * loc_mult * dow * factor)
            if not item.is_active:
                q[cutoff + 1:] = 0
            qty[i, j] = q
    return qty


def generate_purchase_orders(rng, items, qty, days) -> list[tuple]:
    rows = []
    for i, item in enumerate(items):
        supplier_id = item.supplier_idx + 1
        last_order_day = DISCONTINUED_AFTER - timedelta(days=item.lead_time_days) if not item.is_active else HISTORY_END
        for j in range(len(LOCATIONS)):
            mean_daily = qty[i, j].mean()
            interval = int(rng.integers(14, 43)) if item.pattern != "slow_moving" else int(rng.integers(45, 91))
            order_qty = max(1, int(round(mean_daily * interval)))
            order_date = HISTORY_START + timedelta(days=int(rng.integers(0, interval)))
            while order_date <= last_order_day:
                expected = order_date + timedelta(days=item.lead_time_days)
                received = expected + timedelta(days=int(rng.integers(-2, 6)))
                received = max(received, order_date)
                if rng.random() < 0.02:
                    status, received_date, qty_received = "cancelled", None, 0
                elif received > HISTORY_END:
                    status, received_date, qty_received = "open", None, 0
                else:
                    partial = rng.random() < 0.05
                    qty_received = max(1, int(order_qty * rng.uniform(0.5, 0.95))) if partial else order_qty
                    status, received_date = "received", received
                rows.append((supplier_id, item.item_id, j + 1, order_date, expected, received_date,
                             order_qty, qty_received, item.unit_cost, status))
                order_date += timedelta(days=interval + int(rng.integers(-3, 4)))
    rows.sort(key=lambda r: (r[3], r[1], r[2]))  # chronological, so po_id follows order date
    return [(f"PO-{n:06d}", *r) for n, r in enumerate(rows, start=1)]


def build_policies(rng, items, qty, days) -> list[tuple]:
    """Current policies (from 2025 demand) for active items, plus older rows (from 2024
    demand, slightly lower service level) for discontinued items and ~30% of the rest."""
    idx_2024 = [k for k, d in enumerate(days) if d.year == 2024]
    idx_2025 = [k for k, d in enumerate(days) if d.year == 2025]
    rows = []

    def policy(item, j, idx, sl, effective_from, note):
        demand = qty[item.item_id - 1, j, idx]
        mean, sigma = float(demand.mean()), float(demand.std(ddof=1))
        ss = safety_stock(sl, sigma, item.lead_time_days)
        rop = reorder_point(mean, item.lead_time_days, ss)
        mx = None if item.pattern == "slow_moving" else max_stock(rop, mean, MAX_STOCK_COVER_DAYS)
        return (item.item_id, j + 1, effective_from, sl, item.lead_time_days, ss, rop, mx,
                "seed", SEED_TIMESTAMP, note)

    for item in items:
        sl = CATEGORIES[item.category][1]
        for j in range(len(LOCATIONS)):
            if not item.is_active or rng.random() < 0.3:
                rows.append(policy(item, j, idx_2024, round(sl - 0.02, 2), OLD_POLICY_FROM,
                                   "Baseline policy from 2024 demand"))
            if item.is_active:
                rows.append(policy(item, j, idx_2025, sl, CURRENT_POLICY_FROM,
                                   "Baseline policy from 2025 demand"))
    return rows


def build_forecasts(items, qty, days, run_id: int) -> list[tuple]:
    """3-month moving average of monthly demand totals, held flat for 12 months ahead."""
    month_index = np.array([d.year * 12 + d.month - 1 for d in days])
    last = FORECAST_HISTORY_END.year * 12 + FORECAST_HISTORY_END.month - 1
    window = [last - k for k in range(FORECAST_WINDOW_MONTHS)]
    horizon = [date((m // 12), m % 12 + 1, 1)
               for m in range(last + 1, last + 1 + FORECAST_HORIZON_MONTHS)]
    rows = []
    for item in items:
        if not item.is_active:
            continue
        for j in range(len(LOCATIONS)):
            series = qty[item.item_id - 1, j]
            monthly = [series[month_index == m].sum() for m in window]
            value = round(float(np.mean(monthly)), 2)
            for month_start in horizon:
                rows.append((run_id, item.item_id, j + 1, month_start, value))
    return rows


def build_stock_levels(rng, items, policies) -> list[tuple]:
    current = {}
    for p in policies:  # later effective_from wins
        key = (p[0], p[1])
        if key not in current or p[2] > current[key][2]:
            current[key] = p
    rows = []
    for item in items:
        for j in range(len(LOCATIONS)):
            _, _, _, _, _, ss, rop, mx, *_ = current[(item.item_id, j + 1)]
            if not item.is_active:
                on_hand = int(rng.integers(0, 6))
            else:
                ceiling = mx if mx is not None else rop * 2 + 2
                on_hand = int(rng.integers(int(ss * 0.5), ceiling + 1))
            rows.append((item.item_id, j + 1, on_hand, SEED_TIMESTAMP))
    return rows


def write_patterns_csv(items: list[Item]) -> None:
    PATTERNS_CSV.parent.mkdir(exist_ok=True)
    fields = ["sku", "name", "category", "pattern", "base_daily_rate", "seasonal_amplitude",
              "seasonal_peak_day", "annual_trend", "sale_probability", "is_active", "last_sale_date"]
    with PATTERNS_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for it in items:
            w.writerow([it.sku, it.name, it.category, it.pattern, it.base_daily_rate,
                        it.seasonal_amplitude or "", it.seasonal_peak_day or "",
                        it.annual_trend or "", it.sale_probability or "", it.is_active,
                        "" if it.is_active else DISCONTINUED_AFTER.isoformat()])


def copy_rows(cur, table: str, columns: list[str], rows) -> None:
    stmt = sql.SQL("COPY {} ({}) FROM STDIN").format(
        sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns)))
    with cur.copy(stmt) as copy:
        for row in rows:
            copy.write_row(row)


def create_database_if_missing(name: str) -> None:
    with connect("admin", dbname="postgres", autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone()
        if not exists:
            print(f"Creating database {name}...")
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def has_data(conn) -> bool:
    exists = conn.execute("SELECT to_regclass('public.items') IS NOT NULL").fetchone()[0]
    return bool(exists) and conn.execute("SELECT EXISTS (SELECT 1 FROM items)").fetchone()[0]


def summary(conn) -> list[tuple[str, int, str]]:
    """Row count and content checksum per table (to confirm rebuilds are identical)."""
    out = []
    for table in reversed(TABLES):
        q = sql.SQL("SELECT count(*), md5(coalesce(string_agg(t::text, '|' ORDER BY t::text), '')) "
                    "FROM {} AS t").format(sql.Identifier(table))
        count, checksum = conn.execute(q).fetchone()
        out.append((table, count, checksum[:12]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reset", action="store_true", help="drop existing data and rebuild")
    parser.add_argument("--database", default=main_db(),
                        help=f"database to build (default {main_db()}; evaluation database: {eval_db()})")
    args = parser.parse_args()

    is_eval = args.database == eval_db()
    if not is_eval and args.database != main_db():
        print(f"--database must be {main_db()} or {eval_db()}")
        return 1
    roles = ("app_writer", "agent_reader", "eval_runner") if is_eval else ("app_writer", "agent_reader")
    for role in roles:
        conninfo(role)  # fail early if a password is missing from .env

    rng = np.random.default_rng(SEED)
    days = [HISTORY_START + timedelta(days=k) for k in range((HISTORY_END - HISTORY_START).days + 1)]
    items = build_items(rng)
    qty = generate_sales(rng, items, days)
    purchase_orders = generate_purchase_orders(rng, items, qty, days)
    policies = build_policies(rng, items, qty, days)
    stock = build_stock_levels(rng, items, policies)

    create_database_if_missing(args.database)

    # Autocommit, so conn.transaction() below is one real transaction: all or nothing.
    with connect("admin", dbname=args.database, autocommit=True) as conn:
        if has_data(conn) and not args.reset:
            print("The database already has data. Run with --reset to drop it and rebuild.")
            return 1

        with conn.transaction():
            cur = conn.cursor()
            print("Dropping existing objects and applying schema and roles...")
            cur.execute("DROP VIEW IF EXISTS current_replenishment_policies")
            for table in TABLES:
                cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(sql.Identifier(table)))
            cur.execute((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
            cur.execute((ROOT / "db" / "roles.sql").read_text(encoding="utf-8"))
            if is_eval:
                cur.execute((ROOT / "db" / "eval_roles.sql").read_text(encoding="utf-8"))
            for role in roles:
                cur.execute(sql.SQL("ALTER ROLE {} WITH PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(conninfo(role)["password"])))

            print("Loading data...")
            cur.executemany("INSERT INTO locations (code, name, region) VALUES (%s, %s, %s)",
                            [loc[:3] for loc in LOCATIONS])
            cur.executemany(
                "INSERT INTO suppliers (name, country, default_lead_time_days, min_order_value) "
                "VALUES (%s, %s, %s, %s)", SUPPLIERS)
            cur.executemany(
                "INSERT INTO items (sku, name, category, unit_of_measure, unit_cost, unit_price, "
                "supplier_id, lead_time_days, is_active) VALUES (%s, %s, %s, 'each', %s, %s, %s, %s, %s)",
                [(i.sku, i.name, i.category, i.unit_cost, i.unit_price, i.supplier_idx + 1,
                  i.lead_time_days, i.is_active) for i in items])

            def sales_rows():
                for i in range(len(items)):
                    for j in range(len(LOCATIONS)):
                        for k, d in enumerate(days):
                            yield (i + 1, j + 1, d, int(qty[i, j, k]))

            copy_rows(cur, "sales_history", ["item_id", "location_id", "sale_date", "quantity_sold"],
                      sales_rows())
            copy_rows(cur, "purchase_orders",
                      ["po_number", "supplier_id", "item_id", "location_id", "order_date",
                       "expected_date", "received_date", "quantity_ordered", "quantity_received",
                       "unit_cost", "status"], purchase_orders)
            copy_rows(cur, "replenishment_policies",
                      ["item_id", "location_id", "effective_from", "service_level", "lead_time_days",
                       "safety_stock", "reorder_point", "max_stock", "created_by", "created_at", "notes"],
                      policies)
            copy_rows(cur, "stock_levels", ["item_id", "location_id", "on_hand_qty", "updated_at"], stock)

            run_id = cur.execute(
                "INSERT INTO forecast_runs (created_at, method, parameters, history_end_date, "
                "horizon_months, notes) VALUES (%s, %s, %s, %s, %s, %s) RETURNING run_id",
                (SEED_TIMESTAMP, "moving_average",
                 json.dumps({"window_months": FORECAST_WINDOW_MONTHS, "bucket": "month"}),
                 FORECAST_HISTORY_END, FORECAST_HORIZON_MONTHS,
                 "Baseline: 3-month moving average of monthly demand, held flat")).fetchone()[0]
            copy_rows(cur, "forecasts", ["run_id", "item_id", "location_id", "month_start", "forecast_qty"],
                      build_forecasts(items, qty, days, run_id))

        cur = conn.cursor()
        cur.execute("ANALYZE")
        rows = summary(conn)

    write_patterns_csv(items)
    print(f"\nDatabase {args.database}")
    print(f"{'table':<24}{'rows':>9}  checksum")
    for table, count, checksum in rows:
        print(f"{table:<24}{count:>9}  {checksum}")
    print(f"\nItem patterns written to {PATTERNS_CSV.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
