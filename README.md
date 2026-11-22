# SQL Query Assistant Agent

An agent that turns plain-English requests into PostgreSQL scripts, grounded in a live schema and a data dictionary, plus an evaluation of **cost vs accuracy across Claude and OpenAI models and settings**.

All data is **synthetic**: an inventory database of 50 items, 3 locations and 7 suppliers with three years of daily sales, purchase orders, a baseline forecast and textbook replenishment policies.

> Work in progress. Phase 1 (database foundations) is in place; the agent, evaluation harness and Streamlit front end follow.

## Setup (Windows, PowerShell)

Needs Python 3.13 and Docker Desktop.

```powershell
git clone https://github.com/ranveer-singh-10/sql-query-assistant-agent.git
cd sql-query-assistant-agent

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env   # then fill in the API keys and database passwords

docker compose up -d          # PostgreSQL 17, bound to localhost only
python db/seed.py             # build the schema and roles, load synthetic data
pytest                        # unit tests, plus role tests against the database
```

`python db/seed.py --reset` drops everything and rebuilds. The seed is fixed, so every rebuild is identical.

## Database roles

| Role | Used by | Can do |
|---|---|---|
| admin (`POSTGRES_USER`) | `db/seed.py` only | create the schema, load data |
| `app_writer` | Streamlit data entry | SELECT, INSERT, UPDATE on data-entry tables; INSERT on policies. No DELETE, no DDL |
| `agent_reader` | the agent's test runs | SELECT only, read-only transactions, 5 second timeout |

## Layout

```
db/      schema.sql, roles.sql, seed.py, policy_calc.py, connection.py
agent/   provider adapters, data_dictionary.yaml
config/  pricing.yaml (model prices, with source and date checked)
data/    item_patterns.csv (ground-truth demand pattern per item)
tests/
```
