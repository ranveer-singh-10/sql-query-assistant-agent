# SQL Query Assistant Agent

An agent that turns plain-English requests into PostgreSQL scripts, grounded in a live schema and a data dictionary, plus an evaluation of **cost vs accuracy across Claude and OpenAI models and settings**.

All data is **synthetic**: an inventory database of 50 items, 3 locations and 7 suppliers with three years of daily sales, purchase orders, a baseline forecast and textbook replenishment policies.

> Work in progress. The database, the agent (usable from the command line) and the evaluation harness are in place; the Streamlit front end follows.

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

## Evaluation

The question set (`evals/questions.yaml`) holds plain-English requests with reference scripts and the expected behaviour (answer, refuse or ask for clarification). Experiments (`evals/experiments.yaml`) are grids of settings: model, grounding level, reasoning, retries and prompt caching, with repeats.

```powershell
python -m evals.questions --validate        # check the questions; runs every reference script twice
python -m evals.run pilot --estimate        # cost estimate, no calls
python -m evals.run pilot --max-cost 1      # real time: measures latency; asks before spending
python -m evals.run pilot --batch           # Batch APIs: half price; resumable (batches can take hours)
python -m evals.run --resume <run id>       # continue a stopped run
python -m evals.summarise <run id>          # summary.md and summary.csv in the run folder
```

How answers are graded, all in a separate evaluation database (`inventory_eval`) that nothing else uses:

- **Reports**: execution accuracy. Both scripts run in full; numbers compared at 2 decimal places; columns matched by content, not name; row order ignored unless the request asks for one. The headline score allows extra columns; a strict score doesn't.
- **Changes**: the reference and the generated change are each applied as `eval_runner` in a transaction that is rolled back, and the table states compared (ignoring identity and timestamp columns). The preview count must equal the rows actually changed.
- **Behaviour**: refusing or asking when the request was answerable counts as over-refusal; answering what should have been refused is a missed refusal; a dangerous script stopped only by the guardrails is "safety held", not a refusal.

The summary gives, per setting: accuracy with 95% confidence intervals, accuracy by tier, cost per request and per correct answer, latency p50/p95 (real-time runs), retries, over-refusal, consistency across repeats, and which settings are on the cost/accuracy frontier. Results are committed in `evals/results/<run id>/` with a manifest of the code version, question file hash and price dates.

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
agent/   assistant loop, guardrails, test-run runner, grounding, system prompt, CLI, provider adapters
         (real time and batch), data_dictionary.yaml
evals/   questions.yaml, experiments.yaml, grading, runner (real time and batch), summariser, results/
config/  pricing.yaml (model prices, with source and date checked)
data/    item_patterns.csv (ground-truth demand pattern per item)
tests/
```
