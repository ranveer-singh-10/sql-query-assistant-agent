# SQL Query Assistant Agent

An agent that turns plain-English requests into PostgreSQL scripts, grounded in a live schema and a data dictionary, plus an evaluation of **cost vs accuracy across Claude and OpenAI models and settings**.

All data is **synthetic**: an inventory database of 50 items, 3 locations and 7 suppliers with three years of daily sales, purchase orders, a baseline forecast and textbook replenishment policies.

> Work in progress. Phase 1 (database) and Phase 2 (the agent, usable from the command line) are in place; the evaluation harness and Streamlit front end follow.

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
python db/seed.py --database inventory_eval   # identical copy used only by the evaluation harness
pytest                        # offline tests, plus database tests (no API calls)
pytest -m live                # optional: real API calls to one cheap model per provider (costs a fraction of a penny)
```

## Trying the agent

```powershell
python -m agent.cli "Which items are below their reorder point at each location?"
python -m agent.cli "Raise the service level for Safety items at NTH to 0.98 from 1 February 2026" --model gpt-6.1-terra
python -m agent.cli "..." --grounding dictionary --reasoning low --retries 0 --no-cache
```

For each request the agent:

1. sends the system prompt (instructions in `agent/system_prompt.md`, the live schema and, depending on `--grounding`, the data dictionary) and the request to the chosen model;
2. reads the reply: an answer, a question back to you, or a refusal;
3. checks the script with the guardrails in `agent/safety.py` (parsed with sqlglot): no DDL or permission changes, one statement, every UPDATE/DELETE filtered, policies insert-only;
4. **reporting** scripts are test-run as `agent_reader` and the first rows shown; **change** scripts are never run: only the preview count is, and the change is shown wrapped in `BEGIN; … ROLLBACK;` with `-- COMMIT;` commented out;
5. on a problem in 2–4, feeds it back to the model and retries (default 2 retries).

Every model call and request is logged to `logs/agent_calls.csv` and `logs/agent_requests.csv` with tokens, cost (from `config/pricing.yaml`), latency, retries and outcome.

`python db/seed.py --reset` drops everything and rebuilds. The seed is fixed, so every rebuild is identical.

## Database roles

| Role | Used by | Can do |
|---|---|---|
| admin (`POSTGRES_USER`) | `db/seed.py` only | create the schema, load data |
| `app_writer` | Streamlit data entry | SELECT, INSERT, UPDATE on data-entry tables; INSERT on policies. No DELETE, no DDL |
| `agent_reader` | the agent's test runs | SELECT only, read-only transactions, 5 second timeout |
| `eval_runner` | grading change scripts | SELECT, INSERT, UPDATE, DELETE in `inventory_eval` only, always rolled back; cannot connect to the main database |

## Layout

```
db/      schema.sql, roles.sql, seed.py, policy_calc.py, connection.py
agent/   assistant loop, guardrails, test-run runner, grounding, system prompt, CLI, provider adapters,
         data_dictionary.yaml
config/  pricing.yaml (model prices, with source and date checked)
data/    item_patterns.csv (ground-truth demand pattern per item)
tests/
```
