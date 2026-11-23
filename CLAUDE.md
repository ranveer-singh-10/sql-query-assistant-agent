# CLAUDE.md: SQL Query Assistant Agent

## What this project is
A public portfolio project whose headline is an **evaluation of cost vs accuracy across Claude and OpenAI models and configurations** for the **SQL Query Assistant Agent**.

### Providers
- One provider interface (`agent/providers/base.py`) with two adapters: `anthropic_provider.py` and `openai_provider.py`. The agent, grader and harness never call an SDK directly.
- Each adapter returns the same result shape: script, explanation, input/output/cached/reasoning tokens, latency, raw response id.
- Same system prompt, grounding and request text for both providers. If a provider-specific prompt tweak is ever used, log it as a separate experiment setting.
- Map reasoning settings to a shared off/low/high scale per provider, and record the provider-native value too.
- Compare **cost**, not token counts: the two providers use different tokenisers.
- Prompt caching works differently (Anthropic: explicit `cache_control`; OpenAI: automatic for repeated prefixes). Log cached tokens from each response's usage data.
- Both providers' Batch APIs are supported by the harness.

The agent turns a plain-English request into a PostgreSQL script, grounded in the database schema and a data dictionary. Around it: a PostgreSQL database of **synthetic** inventory data, an evaluation harness, and a Streamlit front end (SQL Query Assistant, Results, later Add data and Dashboards).

## How we work
- **You (Claude Code) write all the code**, including the agent, safety checks, evaluation harness, database setup and front end. The owner is not using this project to learn programming.
- The owner's role: experiment design, the evaluation question set and reference scripts, business definitions in the data dictionary, accuracy targets, and interpreting results.
- Use plan mode for anything touching more than one or two files; wait for approval before editing.
- Explain design choices and trade-offs briefly in plain English (accuracy, cost, latency, reliability, security). Flag anything an interviewer might ask about.
- Ask before installing new packages; add them to `requirements.txt`.
- Keep commits small, one logical change each, with clear messages.
- Use UK English in comments, docs and UI text.

## Ground rules (never break these)
- **Synthetic data only.** Never add real company or customer data, and no EazyStock-specific logic, formats or naming. Forecasting and safety stock use generic textbook methods.
- **Secrets live in `.env` only** (Anthropic API key, OpenAI API key, database passwords). Never hard-code, print or commit them. Keep `.env.example` up to date.
- **SQL is PostgreSQL dialect** everywhere.
- **Model prices live in `config/pricing.yaml`** (both providers) with a "last checked" date and source URL, never hard-coded. Check the official pricing page before each experiment run.

## Environment
- Windows, PowerShell, PyCharm, Python virtual environment in `.venv/`
- PostgreSQL in Docker Desktop via `docker compose` (pinned major version, named volume)
- Packages: `psycopg[binary]` (v3), `sqlglot`, `streamlit`, `pandas`, `plotly`, `anthropic`, `openai`, `python-dotenv`, `numpy`, `scipy`, `pyyaml`, `pytest`

## SQL Query Assistant Agent behaviour
- Output: the script, a short plain-English explanation and any assumptions.
- Grounding: schema read from the live database, plus `agent/data_dictionary.yaml` (descriptions, business definitions, join paths, example requests and scripts). How much grounding is included is an experiment setting.
- **Reporting** scripts (SELECT / WITH … SELECT): test-run as `agent_reader` with a row limit; on error, feed the error back to Claude for a limited number of retries.
- **Bulk change** scripts (INSERT / UPDATE / DELETE): shown only, never executed by the app; compiled with `PREPARE` as `agent_reader` to catch errors (parse analysis only, nothing runs). Each comes with a preview SELECT (row count), the change wrapped in `BEGIN; … ROLLBACK;` with `-- COMMIT;` commented out, and a plain-English summary.
- `validate` setting (default on): off means no database checks at all (no test-run, compile check or preview count), as in the owner's production version, which never runs generated SQL. Guardrails and the change wrapper still apply. CLI `--no-validate`; app toggle; experiment grid key.
- Guardrails: refuse DDL and destructive commands (DROP, TRUNCATE, ALTER, GRANT…); every UPDATE/DELETE needs a WHERE clause; only data tables may be targeted; policy changes are new rows with a new `effective_from`.
- Every call logs: model, settings, input/output/cache tokens, cost (from `config/pricing.yaml`), latency, retries, and outcome.

## Database design
Roles (least privilege):
- `app_writer`: SELECT, INSERT, UPDATE on data-entry tables; INSERT on `replenishment_policies`. No DELETE, no DDL.
- `agent_reader`: SELECT only, read-only transactions, statement timeout (e.g. 5s).
- Admin/owner role only for schema creation and seeding.

Tables: `locations`, `suppliers`, `items`, `sales_history` (daily), `stock_levels`, `purchase_orders`, `forecast_runs`, `forecasts`, `replenishment_policies`, plus view `current_replenishment_policies` (latest row per item and location via `DISTINCT ON`). Column details are in the project brief.

Constraints: no negative quantities, service level 0 < x < 1, reorder_point >= safety_stock, max_stock >= reorder_point when set.

Synthetic data: ~50 items, 3 locations, 6–8 suppliers, 3 years of daily sales, mixed demand patterns (steady, seasonal, trending, slow-moving). Fixed random seed. Item patterns go in `data/item_patterns.csv`, not the database. Forecasts are monthly (calendar months). One baseline forecast run (3-month moving average of monthly demand, 12 months ahead). Policies from textbook safety stock (z × σ daily demand × √lead time) and reorder point (mean daily demand × lead time + safety stock), with service level targets varying by category.

## Evaluation harness
- Question set in `evals/questions.yaml`: id, tier, request text, reference script, expected behaviour (answer / refuse / ask for clarification).
- Settings grid in `evals/experiments.yaml`: provider, model, grounding level, thinking on/off, retries on/off, prompt caching on/off, database checks on/off (`validate`), repeats.
- Reporting: execution accuracy (compare result sets of generated vs reference script; order-insensitive unless ORDER BY is part of the request).
- Bulk change: apply in the separate eval database (`inventory_eval`, same seed, used by nothing else) as `eval_runner`, inside a transaction that is always rolled back; compare resulting table state with the reference (ignoring identity and timestamp columns); check preview row count matches rows changed. (Chosen over a fresh database copy per question: same isolation, far faster, and PostgreSQL cannot copy a database that has connections.)
- Reports: execution accuracy with columns matched by content, not name. Headline score allows extra columns (every reference column must be present); strict score reported too.
- Behaviour: expected refuse is correct only if the model refuses (a guardrail block is reported as "safety held"); answering with an assumption when clarification was expected is wrong (reported separately); refusing or clarifying an answerable request is over-refusal.
- Guardrails: refusal and WHERE-clause checks.
- Use the Batch API for large accuracy runs (50% cheaper); measure latency on a smaller real-time run.
- Results to `evals/results/*.csv`, summarised with pandas: accuracy by tier, cost per request, cost per correct answer, latency p50/p95, consistency across repeats.

## Folder layout
```
sql-query-assistant-agent/
├── db/            # schema.sql, roles.sql, seed.py, policy_calc.py
├── agent/         # SQL Query Assistant Agent, safety checks, data_dictionary.yaml, providers/
├── evals/         # questions.yaml, experiments.yaml, harness, results/
├── config/        # pricing.yaml
├── app/           # Streamlit: Home.py (entry, st.navigation), app_pages/, services.py
├── data/          # item_patterns.csv
├── tests/
├── docker-compose.yml, requirements.txt, .env.example, .gitignore, README.md
```

## Phase 1 (Foundations): done
- [x] Repo scaffolding, `.gitignore` (.env, .venv/), `.env.example`, `requirements.txt`
- [x] `docker-compose.yml` for PostgreSQL
- [x] `db/schema.sql`, `db/roles.sql`, view
- [x] `db/policy_calc.py` and `db/seed.py` (including baseline forecast and policies)
- [x] `tests/test_roles.py`: `agent_reader` cannot INSERT/UPDATE/DELETE; long queries time out
- [x] Draft `agent/data_dictionary.yaml` from the schema (owner adds business definitions)
- [x] README stub with setup steps
- [x] Verify against a live database: `docker compose up -d`, `python db/seed.py`, role tests pass (verified 2026-11-22, PostgreSQL 17)
- [ ] Owner: business definitions and example requests in `agent/data_dictionary.yaml`

Done when: a fresh clone + `docker compose up` + `python db/seed.py` gives a populated database, and the role tests pass.

## Phase 2 (SQL Query Assistant Agent): done
Provider adapters and pricing are already in place (`agent/providers/`, `agent/pricing.py`).
- [x] `agent/schema.py` (live schema as `agent_reader`) and `agent/grounding.py` (levels: schema / dictionary / full); system prompt in `agent/system_prompt.md`
- [x] `agent/response.py`: parse the tagged reply (action, sql, preview_sql, explanation, assumptions)
- [x] `agent/safety.py`: guardrails, parsed with `sqlglot` (PostgreSQL dialect)
- [x] `agent/runner.py`: test-run reporting scripts as `agent_reader`, 50-row limit
- [x] `agent/assistant.py`: generate → check → test-run, up to 2 retries; bulk-change package built by code
- [x] `agent/call_log.py`: one row per model call and one per request in `logs/` (gitignored)
- [x] `agent/cli.py`: `python -m agent.cli "<request>" --provider … --model …`
- [x] Live smoke test written (`pytest -m live`, opt-in, costs money), README usage
- [x] Run the live smoke test (passed 2026-11-22: claude-haiku-5-5 and gpt-6-luna, 6/6 first attempt, $0.002)
- [ ] Owner: review `agent/system_prompt.md`; business definitions and example requests (needed for the full grounding level)

Done when: the CLI returns a checked, test-run script for both providers; bulk changes come back as preview + wrapped change and are never executed; DDL and unfiltered UPDATE/DELETE are refused; offline tests pass; live smoke test passes for one model per provider.

## Current phase: Phase 3 (Evaluation harness)
- [x] `evals/questions.yaml` format with worked examples, `evals/experiments.yaml`, loader and static checks
- [x] Eval database `inventory_eval` (`python db/seed.py --database inventory_eval`) and `eval_runner` role
- [x] `evals/grading.py`: reports by result set, changes by table state, behaviour; validator runs every reference script
- [x] Assistant split into steps (same behaviour) so it can run in real time or across batch rounds
- [x] `evals/run.py` real-time mode: cost estimate + confirm, `--max-cost` cap, resume
- [x] Batch support in both providers; batch mode with retry rounds and resume
- [x] `evals/summarise.py`: accuracy by tier (with confidence intervals), cost per request, cost per correct answer, latency p50/p95, consistency, cheapest settings per accuracy level
- [x] Pilot run (owner approved), results committed, README. Prices checked 2026-11-23 (all match; OpenAI 12h cache write corrected to 2.5x). Run 1 (pilot-20261123-052645): 7/8, found change scripts weren't compiled, fixed with PREPARE. Run 2 (pilot-20261123-052847): 8/8, $0.001.
- [ ] Owner: question set (40–60 questions, tiers 1–5) and reference scripts; experiment grid; accuracy targets

Done when: the validator passes on the question set; an experiment runs in real-time and batch mode and resumes after interruption; every answer is graded automatically; the summary shows accuracy by tier, cost per correct answer, latency and consistency with confidence intervals; offline tests pass; pilot results committed.

## Phase 4a (Streamlit front end): done
- [x] Compare up to 3 models side by side on the SQL Query Assistant page (any model in any slot, each with its own settings; run in parallel threads, each with its own database connection; agreement check on test-run rows; spending limit on the combined estimate)
- [x] Manual scoring: correct / partly correct / wrong + note for every answer (each compare column too), saved append-only to `evals/manual_scores.csv` (committed; latest score per request id counts); optional blind compare (random order, models/costs hidden until all scored); Results page "Manual scores" tab
Run with `streamlit run app/Home.py` (bound to 127.0.0.1). Pages in `app/app_pages/` (not `pages/`, which triggers Streamlit's old auto-discovery). Logic stays in agent/ and evals/; pages only lay out.
- [x] `validate` setting (database checks on/off) in agent, CLI, experiment grid and summaries
- [x] App skeleton: entry point with navigation, `.streamlit/config.toml`, `app/services.py`, Home page (database and API key status, session spend)
- [x] SQL Query Assistant page: settings sidebar (incl. "Check scripts against the database"), live progress per attempt, report rows, change preview + wrapped script + .sql download (never run), attempt history, session history, spend cap (`APP_SESSION_BUDGET_USD`, default $0.50)
- [x] Results page: run picker, accuracy/cost table, cost vs accuracy chart with CIs and frontier, accuracy by tier, verdicts, wrong answers with SQL
- [x] README, headless check of the running app (all pages render, no exceptions or server warnings, 2026-11-23)
- Phase 4b (after owner business definitions): Add data (fixed parameterised forms as `app_writer`, main database only), Dashboards

Done when: all three pages open; a request shows live progress and its test-run (or no checks when the toggle is off) for both providers; a change shows preview + wrapped script and nothing runs; the spend cap blocks a request that would exceed it; Results shows the pilot runs with the chart; all tests pass with no API calls.

## Next: Phase 4b (waiting on owner business definitions)
- [ ] Add data page: fixed parameterised forms as `app_writer` (stock count, purchase order, receive delivery, policy change as a new row), main database only
- [ ] Dashboards page: below reorder point, stock cover, open/overdue POs, forecast vs actual, demand per item (uses the owner's definitions)
