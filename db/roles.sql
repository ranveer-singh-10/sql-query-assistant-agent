-- Least-privilege roles. Applied by db/seed.py as the admin/owner role, after schema.sql.
-- Passwords are not stored here: seed.py sets them from .env.
--
--   app_writer   : the Streamlit app's data entry. SELECT, INSERT, UPDATE on data-entry
--                  tables; INSERT (not UPDATE) on replenishment_policies. No DELETE, no DDL.
--   agent_reader : runs the agent's reporting scripts. SELECT only, read-only
--                  transactions by default, 5 second statement timeout.

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_writer') THEN
        CREATE ROLE app_writer LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    END IF;
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'agent_reader') THEN
        CREATE ROLE agent_reader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION;
    END IF;
END
$$;

-- Database access: only the named roles may connect, and nobody else can make temp tables.
DO $$
BEGIN
    EXECUTE format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database());
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO app_writer, agent_reader', current_database());
END
$$;

REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO app_writer, agent_reader;

-- Start from nothing, then grant exactly what each role needs.
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM app_writer, agent_reader;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM app_writer, agent_reader;

-- app_writer
GRANT SELECT, INSERT, UPDATE ON
    locations, suppliers, items, sales_history, stock_levels, purchase_orders
    TO app_writer;
GRANT SELECT ON forecast_runs, forecasts, current_replenishment_policies TO app_writer;
GRANT SELECT, INSERT ON replenishment_policies TO app_writer;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO app_writer;

-- agent_reader
GRANT SELECT ON ALL TABLES IN SCHEMA public TO agent_reader;  -- includes the view

-- Defence in depth for agent_reader. The grants above are the real barrier: a session
-- can switch read-only off, but it still has no write privileges.
ALTER ROLE agent_reader SET default_transaction_read_only = on;
ALTER ROLE agent_reader SET statement_timeout = '5s';
ALTER ROLE agent_reader SET idle_in_transaction_session_timeout = '60s';
