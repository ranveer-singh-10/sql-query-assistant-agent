-- Schema for the SQL Query Assistant Agent's inventory database.
-- Synthetic data only. PostgreSQL 17.
-- Applied by db/seed.py as the admin/owner role; seed.py drops existing objects first.

-- ---------------------------------------------------------------------------
-- Reference data
-- ---------------------------------------------------------------------------

CREATE TABLE locations (
    location_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code          text NOT NULL UNIQUE,
    name          text NOT NULL,
    region        text NOT NULL
);

CREATE TABLE suppliers (
    supplier_id             integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name                    text NOT NULL UNIQUE,
    country                 text NOT NULL,
    default_lead_time_days  integer NOT NULL CHECK (default_lead_time_days > 0),
    min_order_value         numeric(12, 2) NOT NULL DEFAULT 0 CHECK (min_order_value >= 0)
);

CREATE TABLE items (
    item_id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sku              text NOT NULL UNIQUE,
    name             text NOT NULL,
    category         text NOT NULL,
    unit_of_measure  text NOT NULL DEFAULT 'each',
    unit_cost        numeric(12, 2) NOT NULL CHECK (unit_cost >= 0),
    unit_price       numeric(12, 2) NOT NULL CHECK (unit_price >= 0),
    supplier_id      integer NOT NULL REFERENCES suppliers (supplier_id),
    lead_time_days   integer NOT NULL CHECK (lead_time_days > 0),
    is_active        boolean NOT NULL DEFAULT true
);

CREATE INDEX items_supplier_idx ON items (supplier_id);
CREATE INDEX items_category_idx ON items (category);

-- ---------------------------------------------------------------------------
-- Transactions and stock
-- ---------------------------------------------------------------------------

-- One row per item, location and day (days with no sales have quantity 0).
CREATE TABLE sales_history (
    item_id        integer NOT NULL REFERENCES items (item_id),
    location_id    integer NOT NULL REFERENCES locations (location_id),
    sale_date      date    NOT NULL,
    quantity_sold  integer NOT NULL CHECK (quantity_sold >= 0),
    PRIMARY KEY (item_id, location_id, sale_date)
);

CREATE INDEX sales_history_date_idx ON sales_history (sale_date);

-- Current on-hand stock per item and location.
CREATE TABLE stock_levels (
    item_id      integer NOT NULL REFERENCES items (item_id),
    location_id  integer NOT NULL REFERENCES locations (location_id),
    on_hand_qty  integer NOT NULL CHECK (on_hand_qty >= 0),
    updated_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (item_id, location_id)
);

-- One line per purchase order (a known simplification: no header/lines split).
CREATE TABLE purchase_orders (
    po_id              integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    po_number          text    NOT NULL UNIQUE,
    supplier_id        integer NOT NULL REFERENCES suppliers (supplier_id),
    item_id            integer NOT NULL REFERENCES items (item_id),
    location_id        integer NOT NULL REFERENCES locations (location_id),
    order_date         date    NOT NULL,
    expected_date      date    NOT NULL,
    received_date      date,
    quantity_ordered   integer NOT NULL CHECK (quantity_ordered > 0),
    quantity_received  integer NOT NULL DEFAULT 0 CHECK (quantity_received >= 0),
    unit_cost          numeric(12, 2) NOT NULL CHECK (unit_cost >= 0),
    status             text    NOT NULL CHECK (status IN ('open', 'received', 'cancelled')),
    CHECK (expected_date >= order_date),
    CHECK (received_date IS NULL OR received_date >= order_date),
    CHECK (quantity_received <= quantity_ordered),
    CHECK (status <> 'received' OR received_date IS NOT NULL),
    CHECK (status <> 'open' OR received_date IS NULL)
);

CREATE INDEX purchase_orders_item_location_idx ON purchase_orders (item_id, location_id);
CREATE INDEX purchase_orders_status_idx ON purchase_orders (status);

-- ---------------------------------------------------------------------------
-- Forecasting
-- ---------------------------------------------------------------------------

CREATE TABLE forecast_runs (
    run_id            integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at        timestamptz NOT NULL DEFAULT now(),
    method            text    NOT NULL,
    parameters        jsonb   NOT NULL DEFAULT '{}'::jsonb,
    history_end_date  date    NOT NULL,
    horizon_months    integer NOT NULL CHECK (horizon_months > 0),
    notes             text
);

-- Monthly forecast quantity; month_start is the first day of the calendar month.
CREATE TABLE forecasts (
    run_id        integer NOT NULL REFERENCES forecast_runs (run_id),
    item_id       integer NOT NULL REFERENCES items (item_id),
    location_id   integer NOT NULL REFERENCES locations (location_id),
    month_start   date    NOT NULL CHECK (extract(day FROM month_start) = 1),
    forecast_qty  numeric(12, 2) NOT NULL CHECK (forecast_qty >= 0),
    PRIMARY KEY (run_id, item_id, location_id, month_start)
);

-- ---------------------------------------------------------------------------
-- Replenishment policies (append-only: a change is a new row with a new effective_from)
-- ---------------------------------------------------------------------------

CREATE TABLE replenishment_policies (
    policy_id       integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    item_id         integer NOT NULL REFERENCES items (item_id),
    location_id     integer NOT NULL REFERENCES locations (location_id),
    effective_from  date    NOT NULL,
    service_level   numeric(5, 4) NOT NULL CHECK (service_level > 0 AND service_level < 1),
    lead_time_days  integer NOT NULL CHECK (lead_time_days > 0),
    safety_stock    integer NOT NULL CHECK (safety_stock >= 0),
    reorder_point   integer NOT NULL CHECK (reorder_point >= 0),
    max_stock       integer CHECK (max_stock >= 0),
    created_by      text    NOT NULL DEFAULT current_user,
    created_at      timestamptz NOT NULL DEFAULT now(),
    notes           text,
    UNIQUE (item_id, location_id, effective_from),
    CHECK (reorder_point >= safety_stock),
    CHECK (max_stock IS NULL OR max_stock >= reorder_point)
);

-- The policy in force today for each item and location: the latest row whose
-- effective_from is not in the future.
CREATE VIEW current_replenishment_policies AS
SELECT DISTINCT ON (item_id, location_id)
       policy_id,
       item_id,
       location_id,
       effective_from,
       service_level,
       lead_time_days,
       safety_stock,
       reorder_point,
       max_stock,
       created_by,
       created_at,
       notes
FROM replenishment_policies
WHERE effective_from <= CURRENT_DATE
ORDER BY item_id, location_id, effective_from DESC;
