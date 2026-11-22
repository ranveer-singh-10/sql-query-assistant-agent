-- The grading role for the evaluation database. Applied by db/seed.py, after roles.sql, only when seeding
-- the evaluation database (never the main one). The password is set from .env (EVAL_RUNNER_PASSWORD).
--
--   eval_runner : applies reference and generated change scripts while grading, always inside a
--                 transaction that is rolled back. SELECT, INSERT, UPDATE, DELETE on the data tables of
--                 this database only. No DDL, and no CONNECT on the main database (roles.sql there
--                 revokes CONNECT from PUBLIC and grants it only to app_writer and agent_reader).

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'eval_runner') THEN
        CREATE ROLE eval_runner LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    END IF;
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO eval_runner', current_database());
END
$$;

GRANT USAGE ON SCHEMA public TO eval_runner;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM eval_runner;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM eval_runner;

GRANT SELECT, INSERT, UPDATE, DELETE ON
    locations, suppliers, items, sales_history, stock_levels, purchase_orders,
    forecast_runs, forecasts, replenishment_policies
    TO eval_runner;
GRANT SELECT ON current_replenishment_policies TO eval_runner;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO eval_runner;

ALTER ROLE eval_runner SET statement_timeout = '15s';
ALTER ROLE eval_runner SET idle_in_transaction_session_timeout = '60s';
