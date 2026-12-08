# NBA Player Performance Forecaster

Probabilistic NBA player-props modeling project focused on points forecasts, EV estimation, and backtesting.

The current baseline is designed to be reproducible offline (synthetic benchmark harness) while still supporting real NBA API data through caching when available.

## Current Status

- Core data contract is unified around lowercase stat columns: `points`, `assists`, `rebounds`, `minutes`.
- Backtest pipeline is wired end-to-end without import/signature mismatches.
- `run_model` supports executable demo modes for single props and correlated parlays.
- Deterministic smoke tests are in place for features, probability math, and backtest integration.
- Baseline benchmark artifacts are generated and saved under `nba_model/evaluation/artifacts/`.
- Per-book scraper package (`nba_model/scrapers/`) registers 20 books — 10 actively producing parsed data (PrizePicks, Underdog, Pick6, ParlayPlay for player props; BetMGM, Caesars, DraftKings, Bovada, Kalshi for team lines; VegasInsider aggregator for real 11-book player-prop odds → `betting_lines`). Cross-book consensus rolls into both player and team charts as `book mean X.X`. All parser-bearing paths were re-verified end-to-end on 2026-07-22: FanDuel + DraftKings MLB team lines are **live-verified** (fresh fetch → rows in DB today); the NBA paths are mechanically proven against stored captures and wait only on in-season content (full verification matrix in `notes.txt`).
- NBA API ingest (`nba_model/data/nba_results_ingestion.py`) populates a `games` table (8K+ team-game rows) and bulk player game logs (90K+ rows across 3 seasons + 1K players) from `leaguegamefinder` / `playergamelogs`.
- Streamlit + Tk UIs both expose Player charts, Team charts, Game Results, and Player Stats Browse. All graphing inputs go through `nba_model/web/input_validation.py` (stat type / team code / season / rolling window).
- Streamlit web app is at full feature parity with the desktop Tk UI: Single prop (full model tuning), Manual lines import (admin-only DB save), and an admin-only Operations console join the Player/Team chart, Compare, browse, and Parlay views. Every web chart renders via Plotly (zoom / hover / legend-toggle); the line board highlights the best-EV side and offers a compact "line ladder" layout.
- Hourly self-update path (`nba_model/data/hourly_update.py` + `scripts/scheduler/`): a real Chrome (`:9222`) host re-scrapes books, refreshes game logs, and recomputes predictions every hour via launchd (cron fallback) — currently switched off; see the next bullet. Scraped lines are stored change-only (a new `web_prop_cards` / `web_team_lines` row lands only when the book actually moves the line/odds; `last_seen_at_utc` tracks unchanged re-sights).
- **Scraping autopilot — DISABLED (owner, 2026-09-28).** The launchd scraping loop (dedicated Chrome on `:9222`, hourly ETL at :05, keep-awake, session-health alerts) is built but **not running**: the owner unloaded the LaunchAgents because several books are geo-blocked from California (BetMGM, Underdog; BetRivers/HardRock are 21+), so unattended runs produced little usable data. The blocked list and reasons live in `data/config/blocked_books.txt`. No new lines are scraped until the agents are re-enabled; the flagship and Streamlit apps serve whatever is already in the DB. The runbook below is kept, marked inactive, for when the owner turns it back on.
- **Book Edge Scanner** (`nba_model/model/edge_scanner.py` + the "Line edge scanner" Streamlit view): pick one or more books and rank the whole slate's props by *model-vs-line edge* (not cross-book arbitrage). Three model modes: `chart_mean` (default quick screen — fitted normal, μ = last-N mean, σ = sample std), `rolling`, and `full` (`--model-mode full` — the complete prop_board projection: rolling μ/σ + team priors + per-stat default distribution, sharing the exact helpers the hourly `predictions` recompute uses so the two can't drift). DFS books without a posted price use the -110 breakeven (52.4%). Not validated for real-money betting — see `notes.txt` WS10.
- **Cross-book layer + paper-trading tooling**: `nba_model/model/cross_book_arb.py` + the "Cross-book" Streamlit view separate three signals — line shopping (best over/under book), middle candidates (wide line gaps), and TRUE two-way arb (flagged only from real posted odds in `betting_lines` whose raw implied probabilities sum < 1; never from assumed -110). The WS10 measurement stack — `bet_log` table, `bet_slip` export CLI, `calibration_report`, `hourly_update --settle-bet-log` — is built and waiting on in-season market data (see "Paper trading / bet_log" below).
- **Team-line priors wired into the live model**: `blend_team_prior()` (pace + implied team total from the cross-book `team_priors` table) now nudges `run_single_prop`, `prop_board`, and the hourly recompute so the model μ and the chart book-mean share one signal.
- Production-ready auth + billing scaffold: native Streamlit OIDC (Google + Microsoft) sign-in, Stripe-powered Free vs Premium tiers (with a **Customer Portal "Manage subscription"** link for premium users), FastAPI webhook handler with HMAC verification, replay tolerance, idempotency, body-size cap (256 KiB), per-IP rate limiting (120/60s), slowloris timeout, and the OWASP-recommended HTTP security headers. The subscription store is env-selectable (SQLite for local/self-host, managed Postgres via `SUBSCRIPTIONS_DB_URL`). Full threat model + 4-layer hardening pass + adversarial / data-poisoning input validation in [docs/SECURITY.md](docs/SECURITY.md).
- Expanded Player Charts: box/quantile, calendar heatmap, win/loss + starter/bench + vs-opponent splits, pace+minutes, cumulative line-vs-actual ribbon, CLV proxy, model-EV-vs-fitted-EV, parlay correlation heatmap, and a Kelly-stake suggestion. The player view also surfaces a per-book "line movement (last 48h)" summary from `web_prop_cards` history.
- Admin dashboard (subscribers / MRR estimate / churn) gated to `is_admin()`; Stripe `STRIPE_MODE=test|live` env toggle; webhook alert on `invoice.payment_failed`; free-tier app-layer scan throttle; optional first-sign-in trial (`ENABLE_TRIAL`).
- ETL alerting: daily + hourly reports embed an `alert` marker and accept `--alert-webhook-url`. The hourly recompute persists predictions for points/assists/rebounds/pra. The distribution sweep settles each stat at a realistic per-stat line by default (no more `line == mean` degeneracy).
- **Multi-sport scaffolding:** idempotent `sport` column on core tables, per-`(book, sport)` scraper resolution, registry-driven stat validation. `sports/` package: NBA live; MLB data layer beta (ingest + **FanDuel and DraftKings team lines, both live-verified**); NFL/NHL/soccer stubs. Streamlit sport-picker shows roadmap cards for non-live sports. Rollout plan: [docs/MULTI_SPORT_PLAN.md](docs/MULTI_SPORT_PLAN.md). Active tracker: `notes.txt`.
- **New flagship UI (Phases 1–3 complete, deploy-ready)**: a standalone trading-terminal-style frontend — read-only FastAPI service in `api/` + React/TypeScript/Vite/Tailwind/ECharts app in `frontend/` — parallel to (not replacing) the Streamlit and Tk UIs. Eight views: Slate Dashboard, Player Detail (line-movement replay with play/pause + scrubber), Edge Scanner, Cross-book (line shopping / middles / TRUE two-way arb), Team Charts, **Parlay builder** (correlation-aware joint probability vs the naive independent product, compute-only), **Paper Trades** (`bet_log` picks + CLV + calibration/Brier), and a client-side **Watchlist** (localStorage, shareable `?w=` links). Redesigned design system (self-hosted fonts, type scale, shared ECharts theme, skeleton loading), full mobile pass (bottom tab bar, 44px tap targets), per-IP rate limiting, optional `FLAGSHIP_ACCESS_CODE` gate, and hardened error handling. Local run: `.venv/bin/python3 -m uvicorn api.main:app --port 8000` + `npm run dev` in `frontend/` → http://localhost:5173. Single-container deploy: `docker compose up flagship` (→ :8080, strict smoke check 18/18 in-container; the image ships **no** database — compose bind-mounts `data/database` read-only, and without the mount `/api/health` returns 503 "database file not mounted"). Cloud deploy: Fly.io + Tigris object storage with hourly compressed DB publish (`publish_db.sh --to-object-store`), atomic in-app swap, and one-command rollback — commands in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) §16 (awaiting the Fly account step).
- **1006 tests passing** in the core suite (regression + stress + adversarial + edge-scanner + cross-book + bet-log/paper-trading + billing + multi-sport + money-math/data-integrity review + LLM-benchmark suites; note `test_daily_etl.py` requires network access to stats.nba.com), plus 113 API tests (`.venv/bin/python3 -m pytest api/tests -q`) and 104 frontend component tests + clean `tsc` (`npm run test` in `frontend/`) run separately. `bandit` MEDIUM/HIGH = 0; `pip-audit` clean.

## Repository Layout

- `nba_model/logging_utils.py` - shared structured logging (stdlib only): JSON-lines file formatter (UTC ISO ts + `extra=` fields) + human console, `LOG_LEVEL`-configurable, via `get_logger` / `configure_logging`. Used by the ETL / ingest / publish / paper-trading CLIs.
- `nba_model/data/` - API loading, caching, and database utilities
  - `nba_results_ingestion.py` - bulk team-game + player-game-log ingest from `nba_api`
- `nba_model/model/` - feature engineering, probability, simulation, EV, parlay modeling
  - `edge_scanner.py` - slate-wide model-vs-line ranking (3 model modes; see "Edge Scanner model modes")
  - `cross_book_arb.py` - line shopping / middle candidates / TRUE two-way arb detection across books
  - `browser_prop_parser.py` / `team_line_parser.py` - orchestrators that run each scraper's preprocessor over stored web snapshots
  - `web_text_ingestion.py` - generic fetch path (Playwright + CDP via Chrome :9222)
- `nba_model/scrapers/` - per-book scraper registry
  - `base.py` - `BookScraper` dataclass + shared regex helpers
  - `team_names.py` - canonical NBA team-name normalizer (cross-book joining)
  - one module per book: `prizepicks.py`, `underdog.py`, `pick6.py`, `parlayplay.py`, `betmgm.py`, `caesars.py`, `draftkings.py`, `bovada.py`, `kalshi.py`, plus 11 stub configs
- `nba_model/evaluation/` - backtesting and benchmark runners
  - `bet_slip.py` / `calibration_report.py` - paper-trading slip export (`bet_log`) + reliability/Brier reporting (WS10)
  - `llm_forecast.py` - LLM calibration benchmark (WS11): collects LLM P(over) forecasts into `llm_forecasts`; scored by `calibration_report --source llm`
- `nba_model/tests/` - smoke and integration-style tests
- `nba_model/visualization/` - distribution plotting + Player/Team chart builders (`player_charts.py` powers both UIs; also exposes `fetch_recent_games` / `fetch_player_recent_results` / `list_seasons` for the browse views)
- `api/` - **read-only FastAPI service** backing the new flagship UI (wraps the same `player_charts` / `edge_scanner` / consensus functions Streamlit uses; pydantic models; input validation via `nba_model/web/input_validation.py`; tests in `api/tests/`)
- `frontend/` - **flagship React UI** (TypeScript + Vite + Tailwind + ECharts; trading-terminal design system; talks to `api/` through the Vite `/api` proxy — see `frontend/README.md`)
- `nba_model/web/` - Streamlit web frontend + auth + Stripe membership glue
  - `app.py` - the Streamlit app (Player charts, Team charts, Game Results, Player Stats Browse, plus premium views)
  - `auth.py` - native OIDC wrapper + tier-based feature gating
  - `input_validation.py` - validators for all chart inputs + ingested odds
  - `subscriptions.py` - subscription store; SQLite by default, managed Postgres when `SUBSCRIPTIONS_DB_URL` is set
  - `stripe_helpers.py` - Checkout URL builder + signature helpers
  - `webhook_app.py` - FastAPI app that handles Stripe webhooks
  - `parlay_compare.py` - cross-comparison helpers for the Parlay analysis view
  - `cross_book_view.py` - Streamlit-free helpers for the Cross-book view (KPI math, table shaping, model-mode fallback)
  - `edge_scanner_view.py` - Streamlit-free helpers for the Line edge scanner view (model-mode selector labels + label→mode map; re-exports the shared model-mode fallback)
- `sports/` - **multi-sport registry** (top-level, sibling to `nba_model`)
  - `__init__.py` - `Sport` dataclass + `SPORTS` registry + `get_sport(key)` lookup
  - `nba.py` - NBA config (live)
  - `nfl.py`, `mlb.py`, `nhl.py` - per-sport stubs with stat types, ranges, team codes, open questions
  - `soccer/__init__.py` - parent + 6 sub-league `Sport` configs (EPL, La Liga, Serie A, Bundesliga, Ligue 1, UCL); commented-out Copa Libertadores + Copa Sudamericana entries for the future South American phase
- `data/DATABASE_INVENTORY.txt` - auto-generated snapshot of what's actually in the SQLite DB (refresh: `python3 -m nba_model.data.audit_db`)
- `docs/API_TO_DATABASE.md` - how data flows from APIs to SQLite and how we clean it
- `docs/MULTI_SPORT_PLAN.md` - architecture + rollout order + per-sport open questions for the NFL → MLB → NHL → soccer expansion

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Docker (web app)

The fastest way to run the Streamlit web app on any machine with Docker:

```bash
# Build once.
docker build -t nba-model .

# Open-access mode (BILLING_ENABLED=0 by default - matches the launch
# configuration; no Stripe / OIDC secrets required).
docker run --rm -p 8501:8501 -v "$(pwd)/data:/app/data" nba-model
```

Or via docker-compose. The `tests` and `etl-bulk` services are gated
behind the `tools` profile (one-shots, kept out of the default `up`).
The `webhook` service is gated behind the `billing` profile (Stripe-only).

```bash
# Long-running services
docker compose up streamlit                       # web UI on http://localhost:8501
docker compose --profile billing up webhook        # FastAPI Stripe webhook on :8000

# One-shot services
docker compose --profile tools run --rm tests      # full pytest suite
docker compose --profile tools run --rm etl-bulk   # bulk nba_api ingest
docker compose --profile tools run --rm \
  -e SEASONS="2025-26 2024-25" etl-bulk            # multi-season refresh

docker compose down                                # tear everything down
```

The image is ~1.4 GB (matplotlib + pandas/numpy/scipy + streamlit + plotly),
boots to healthy in ~2 s, and runs at ~70 MB resident memory. The container
deliberately excludes Playwright / Chromium — scraping paths assume a real
Chrome on `:9222` on the developer's host, which a container can't replicate
without losing the auth session anyway.

The `tests` service bind-mounts the whole repo (test files are excluded
from the image at build time via `.dockerignore` to keep the prod image
lean) and installs pytest at start time — the production lockfile has a
pycookiecheat ↔ cryptography conflict that drops dev packages on partial
install, so we add pytest only when actually running tests.

All four services share the bind-mounted `./data` directory, so the
SQLite DB written by `etl-bulk` is immediately visible to `streamlit`
(and to your local Python) without rebuilding.

To re-engage Stripe + OIDC billing in the container:

```bash
export BILLING_ENABLED=1
# Edit .streamlit/secrets.toml first (see .streamlit/secrets.toml.example),
# then uncomment the secrets bind-mount line in docker-compose.yml.
docker compose up streamlit webhook
```

## Run Commands

### 1) Single Prop or Parlay Demo

```bash
python3 -m nba_model.run_model --mode single --player "LeBron James" --n-games 100
python3 -m nba_model.run_model --mode parlay --player "LeBron James" --n-games 100
python3 -m nba_model.run_model --mode both --player "LeBron James" --n-games 100
```

## Security

The threat model and the full mitigation matrix live in
**[docs/SECURITY.md](docs/SECURITY.md)**. Highlights:

- **Auth**: native Streamlit OIDC (Google + Microsoft); session cookies signed
  with `cookie_secret`; `st.logout` invalidates the cookie; admin override is
  email-allowlist only.
- **Authorization**: tier (`free` vs `premium`) is the single source of
  truth, resolved on every request through `auth.current_user()`. Free-tier
  users have a server-side player allowlist + stat allowlist + N-games cap
  enforced inside dispatch (defense in depth, not just UI hiding).
- **SQL injection**: all queries parameter-bound. The single f-string SQL
  fragment (`fetch_team_chart_data`) interpolates only allowlisted
  expressions and `assert`s at the call site.
- **Webhook**: HMAC verified by `stripe.Webhook.construct_event` with a
  300s replay tolerance; body size capped at 256 KiB before buffering;
  `asyncio.wait_for` body-read timeout (slowloris defense, 408 on timeout);
  per-IP sliding-window rate limit (default 120 req / 60 s, 429 with
  `Retry-After`); idempotent on `event_id`; `TrustedHostMiddleware` honors
  `WEBHOOK_TRUSTED_HOSTS`; `/docs`, `/redoc`, `/openapi.json` all return 404.
- **HTTP security headers** (every webhook response): HSTS 2yr+preload, CSP
  `default-src 'none'`, X-Content-Type-Options nosniff, X-Frame-Options
  DENY, Referrer-Policy no-referrer, Permissions-Policy denying camera /
  mic / geo / payment / USB, Cross-Origin-Opener-Policy + Cross-Origin-
  Resource-Policy same-origin. `Server:` header overridden to "webhook" so
  scanners can't fingerprint Uvicorn.
- **Subscription DB**: `chmod 0600`, WAL mode, SQLite extensions disabled,
  one-time `journal_mode=WAL` flip behind a process-wide `_INIT_LOCK` +
  `busy_timeout=5000` on every connection (concurrent-write contention is
  flake-free), email validated by regex + length + punycode/IDN reject
  before being used as a primary key.
- **Adversarial input + data-poisoning** (AI threat model): every numeric
  user input goes through `nba_model/web/input_validation.py` (NaN / inf /
  per-stat plausible range / hard caps on n_games, n_sims, parlay legs).
  `is_plausible_betting_line` runs at insert time so scraper-poisoned rows
  ("Jokic 9999.5 points", unknown stat types, zero-odds) are dropped before
  they pollute consensus mean / EV math.
- **Logging**: webhook never logs payload bodies, emails, or customer ids -
  only event_id + event_type. Bad-signature attempts log only the exception
  type, never the raw header.
- **Dependencies**: pinned with `~=` ranges and a `requirements.lock` for
  reproducible deploys. `pip-audit` + `bandit` + secret-pattern grep run
  via `scripts/security_scan.sh` (currently clean: bandit MEDIUM/HIGH = 0,
  pip-audit "No known vulnerabilities").

Run the security regression tests + dependency / static analysis scans:

```bash
# 80+ security cases: regression (test_security.py) + stress + fuzz +
# adversarial inputs (test_security_stress.py)
.venv/bin/python3 -m pytest nba_model/tests/test_security.py \
                              nba_model/tests/test_security_stress.py -v

# pip-audit (CVEs in installed packages) + bandit (SAST) + secret-pattern grep
.venv/bin/python3 -m pip install -r requirements-dev.txt
./scripts/security_scan.sh

# crash-consistent backup of the subscriptions DB (uses SQLite .backup)
./scripts/backup_subscriptions.sh
```

## Production deployment (auth + Stripe memberships)

The web app supports **Google + Microsoft OIDC sign-in** via Streamlit's
native `st.login` (1.42+) and gates premium features behind a Stripe
subscription. See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for the full
deployment walkthrough — recommended target is **Streamlit Community Cloud**
for the app + a small FastAPI webhook handler on Render/Railway/Fly.

Quick summary of what's wired:

- `nba_model/web/auth.py` — wraps `st.user`/`st.login`/`st.logout`, resolves
  the current tier (`free` / `premium`), exposes `paywall(feature)` for
  feature-gating callers, and an admin-email override for the project owner.
- `nba_model/web/subscriptions.py` — subscription store with one row per
  email and idempotent Stripe-event recording. Backend is env-selected:
  SQLite at `data/database/subscriptions.db` for local/self-host, or
  managed Postgres when `SUBSCRIPTIONS_DB_URL=postgres://…` is set
  (Streamlit Cloud / Render). The public API is identical across backends.
- `nba_model/web/stripe_helpers.py` — builds the Checkout URL from either a
  pre-built **Payment Link** or a server-side Checkout Session, and a
  **Customer Portal** session URL (`customer_portal_url`, return URL via
  `STRIPE_PORTAL_RETURN_URL`) so premium users can self-manage / cancel.
- `nba_model/data/publish_db.py` + `scripts/publish_db.sh` — the nightly
  DB-publish hook: backs up `nba_data.db`, refuses to publish while the DB is
  locked, logs row counts, supports `--dry-run`, then commits + pushes the
  refreshed DB so a read-only cloud deploy redeploys with fresh data
  (DEPLOYMENT.md §14).
- `nba_model/web/webhook_app.py` — FastAPI app on `/stripe/webhook` that
  verifies signatures with the Stripe SDK and updates the subscription store
  on `checkout.session.completed`, `customer.subscription.{created,updated,
  deleted}`, `invoice.paid`, `invoice.payment_failed`.
- `.streamlit/secrets.toml.example` — full template with placeholders for
  OIDC + Stripe + admin allowlist. Copy to `secrets.toml` (gitignored).

**Free vs Premium feature matrix** (configured in `auth.py`):

| Feature                          | Free preview                          | Premium |
|----------------------------------|---------------------------------------|---------|
| Players viewable                 | `Nikola Jokic`, `LeBron James`        | All     |
| Stats                            | `points`                              | All 7   |
| Last N games                     | up to 5                               | up to 200 |
| Player charts                    | yes                                   | yes     |
| Team charts                      | yes (preview stats only)              | yes (all stats) |
| Game Results browser             | yes                                   | yes     |
| Player Stats Browse              | yes                                   | yes     |
| Line edge scanner                | preview players/stats (8 scans/min)   | full slate, unthrottled |
| Cross-book (line shop / arb)     | preview players/stats (8 scans/min)   | full slate, unthrottled |
| All-stats overview               | locked                                | yes     |
| Parlay analysis (single + multi) | locked                                | yes     |
| Admin dashboard                  | n/a                                   | admin-only (subscribers / MRR / churn) |

### 1a) Player Charts Web App (Streamlit)

A browser frontend dedicated to the Player Charts feature. Pick a team / player /
stat in the left sidebar; the main pane re-renders every chart and the EV
summary on selection change. Switching player reloads everything live.

```bash
.venv/bin/python3 -m streamlit run nba_model/web/app.py
```

Then open http://localhost:8501. Layout:

- **Sidebar**: DB path, team filter, player dropdown, **view mode** radio
  (`Player charts | Team charts | Compare players | Line edge scanner |
  Cross-book | Game Results | Player Stats Browse` for free; premium adds `All stats
  overview | Single prop (model) | Parlay analysis | Manual lines import`;
  admins also get `Operations (admin)` + `Admin (dashboard)`), stat, last-N
  games, rolling window, distribution overlay checkboxes (normal / poisson /
  negative-binomial),
  "Reload DB indexes" button to bust caches. All numeric/categorical inputs
  (stat type, team code, season, n_games, rolling window) are validated through
  `nba_model/web/input_validation.py` before they hit the DB or model code; bad
  values surface as a friendly `st.error` instead of a stack trace.
- **KPI row**: games / mean / std / market median line / count of `+EV` book sides.
- **Tabs in the main pane:**
  - **Overview** — recent-N-games chart with rolling mean, plus distribution
    histogram with the selected fitted distribution overlays and a vertical
    dashed line per book at that book's current line.
  - **Splits** — home/away + rest-day-bucket chart and tables, plus
    **Win/Loss** and **Starter/Bench** (minutes ≥ 20 heuristic) tables, a
    **box / quantile** chart of the stat with the book line overlaid, and a
    **calendar heatmap** of mean stat by weekday × month.
  - **Hit Rate + Custom Line** — historical-over-rate-per-book bar chart with a
    tick at each book's break-even, then a sortable book-lines table with
    progress-bar columns for `P(over)` and `hit_rate`, then a custom-line probe
    form (line + American odds → fitted P(over), historical over-rate, EV per
    unit for OVER and UNDER, a `+EV/-EV` verdict, and a **Kelly stake**
    suggestion for the best side — full + half-Kelly).
  - **Line Movement** — open→current line drift per book from
    `betting_line_snapshots` (empty-state when no snapshots are stored yet).
  - **Raw data** — the actual game-log rows used to build the charts.

The Player charts view above is one of a growing set of top-level view modes.
The others:
- **Team charts** (free + premium): per-game team aggregates for
  `points / assists / rebounds / pra / 3pm / fgm`. `points` carries a posted
  `book mean` reference from the cross-book consensus
  `(game_total - team_spread) / 2` per book (the only stat books surface at
  the lobby level). The other stats get a clearly-labeled `props-derived team
  mean` — the sum of the team's players' cross-book consensus prop lines —
  shown only when at least 5 rostered players have a current prop (thin /
  offseason coverage shows an empty-state); it is a derived signal, never a
  posted book line. Free tier sees preview stats; premium sees all team
  stats. (`minutes` is player-only — a team minutes total is ~constant.)
- **Line edge scanner** (free preview + premium): pick one or more books and
  see every current prop ranked by model-vs-line edge (P(over) under the
  fitted normal vs the implied breakeven). Filters for books / stats / history
  window / min-edge / min-P(over) / only-+EV, a model-mode toggle
  (last-N mean | rolling window | **Full model (beta)** — the WS9 `full` mode:
  rolling μ/σ + team priors + per-stat distribution, with a graceful fallback to
  last-N mean if the mode is ever unavailable, sharing the same labeling and
  fallback contract as the Cross-book view via `nba_model/web/edge_scanner_view.py`),
  a KPI row (props scanned / +EV / freshness),
  a sortable table with progress-bar columns for `p_over` and `model_edge`
  (full mode fills the appended `distribution` / `model_mode` columns per row),
  CSV export, and an "open in Player Charts" jump. Free-tier preview limits and
  the 8-scans/min throttle apply to every mode, `full` included. Free tier is limited to the
  preview players/stats; premium scans the full slate. CLI equivalent:
  `python3 -m nba_model.model.edge_scanner --books underdog prizepicks --min-edge 0.05`
  (add `--model-mode full` for the full prop_board projection — see
  "Edge Scanner model modes" below).
- **Cross-book** (free preview + premium): the WS8 layer that compares **books
  against each other** for the same prop (`nba_model/model/cross_book_arb.py`).
  Three distinct signals, kept separate on purpose:
  - **Line shopping** — best over line (the lowest) / best under line (the
    highest) across the books quoting a prop.
  - **Middle candidate** — the low/high gap is wide enough (≥ 1.0 stat unit by
    default) that a result could land between the legs and win both. A
    *candidate*, never guaranteed.
  - **TRUE arb** — over @ book A + under @ book B whose **real posted** American
    odds sum to < 1.0 (raw implied) in an executable direction (`over_line ≤
    under_line`) → locked profit. **This is NOT guaranteed arbitrage unless both
    legs carry real posted odds.** DFS books (PrizePicks / Underdog / Pick6 /
    ParlayPlay) post no American odds, so the scanner assumes -110; a -110/-110
    pair implies 1.0476 > 1 and can **never** be arb. DFS-only rows are therefore
    line shopping / middle candidates, never arb flags — arb rows come only from
    `betting_lines` (real odds). Controls mirror the Edge Scanner (books / stats /
    history window / freshness) plus a min-line-gap slider and a "2+ books"
    toggle; the model-mode selector adds a **Full model (beta)** option
    (the WS9 `full` mode — team priors + per-stat distribution — with a
    graceful fallback to last-N mean if the mode is ever unavailable).
    KPI row: pairs scanned / max gap / count ≥ threshold / **true arb
    count (real odds only)** / freshness. Sortable table (progress-bar
    `line_gap` + P(over) at each end), a visually distinct true-arb section, CSV
    export, and an "open in Player Charts" jump. CLI equivalents:
    `python3 -m nba_model.model.cross_book_arb --books underdog prizepicks --min-gap 0.5`
    (line shopping / middles) and `... --arb-only` (true two-way arb from
    `betting_lines`).
- **Compare players** (free + premium): overlay 2–3 players' distributions
  for the same stat to find the strongest fit for a parlay leg.
- **Game Results** (free): recent NBA matchups with final scores + winner.
  Filter by season / season type (Regular Season / Playoffs / Play-In /
  Pre Season) / team. Reads from `games` (populated by
  `nba_results_ingestion.py`).
- **Player Stats Browse** (free): searchable league-wide recent player
  game logs. Pair `Stat filter` + `Min value` to find e.g. "last 200 games
  where someone scored ≥ 30." Player names resolve via
  `nba_active_players_ref` (530 active players) so abbreviated rows still
  show canonical names.
- **All stats (overview)** (premium): every stat for the selected player on
  one page.
- **Single prop (model)** (premium): the desktop "Single Prop" tab ported
  to the web — full tuning surface (rolling window, opp def, league avg
  def, defense sensitivity, blowout threshold + penalty, defense /
  minutes / sigma severity sliders) calling `run_single_prop`. The
  distribution-family selector is sourced from
  `simulation.SUPPORTED_DISTRIBUTIONS` so it tracks whatever the model
  team ships.
- **Parlay analysis** (premium): single-prop or multi-leg parlay with
  cross-comparison of model + chart-data + historical results.
- **Manual lines import** (premium read; **admin-only save**): paste board /
  CSV / pipe / tab rows, preview the parsed records (with input-validation
  filtering for adversarial values), and — only as an admin —
  write them into `betting_lines`. Parsing logic is shared with the desktop
  UI via `nba_model.model.manual_lines.parse_manual_lines_text`.
- **Operations (admin)** — **admin-only at all times, including in
  open-access mode**: subprocess launcher for the same CLIs the desktop
  "Operations" tab drives — Daily ETL, Web-Text (validate / fetch / sync
  players), Browser Parser, Evaluation suite (real-data benchmark,
  distribution sweep, line comparison, monthly diagnostics), market
  Reverse-Engineering, and DB Audit. Output streams live into the page.
  Scraping ops require a real Chrome on `:9222` on the same host running
  Streamlit (Streamlit Cloud cannot satisfy this).

All web charts now render via Plotly (no static matplotlib in the web
views) so zoom / hover / legend-toggle work everywhere. The distribution
figure can be toggled between two layouts from the sidebar: **Distribution
view** (histogram + per-book vertical markers + a top-rail of triangles
with the best-EV side highlighted with a gold-bordered star) and **Line
ladder** (compact one-row-per-book layout sorted by line value, much
easier to read when 6+ books are posting).

The web app uses the same `nba_model/visualization/player_charts.py` module as
the desktop UI, so any new figure builder added there automatically becomes
available to both surfaces. The desktop UI mirrors the new browse views as
the **Game Results** and **Player Stats Browse** notebook tabs.

### 1b) Simple Desktop UI

Run from a lightweight local UI (Single Prop + Parlay with PrizePicks/Underdog inputs):

```bash
python3 -m nba_model.simple_ui
```

In the Parlay tab you can input:
- sportsbook (`prizepicks`, `underdog`, or `custom`)
- leg stats and lines
- parlay odds and odds format (`american`, `decimal`, or `multiplier`)
- bounded sliders for correlation/volatility severity, plus reset-to-default

In the Single Prop tab you can also tune:
- opponent/league defense inputs and defense sensitivity
- blowout threshold + blowout penalty
- bounded severity sliders (defense, minutes penalty, and sigma)
- selectable distribution family (`normal`, `student_t`, `binomial`, `poisson`, `exponential`, `uniform`, `lognormal`, `power_law`)
- reset-to-default button for one-click baseline restore

In the `Manual Lines Import` tab you can paste sportsbook rows and write them into
`betting_lines` for market-line backtests. Supported row formats (pipe/csv/tab):
- `player | stat | line | over_odds | under_odds`
- `player | game_date | book | stat | line | over_odds | under_odds`
- raw board text paste is also supported (auto-extracts player + matchup + line + stat blocks)
After parsing, use the table preview to verify rows and delete selected entries before saving.

#### Player Charts tab (highlighted feature)

Pick a team and player, choose a stat (`points / assists / rebounds / pra / minutes`)
and a window of recent games — the UI pulls from the local SQLite DB and renders
four interactive matplotlib charts plus an EV summary:

- **Overview view**
  - Recent-N-games bar chart with rolling-mean overlay and a dashed horizontal
    line at the median book line for that stat.
  - Distribution histogram of recent values with one or more fitted distributions
    on top (toggle any combination of normal / poisson / negative-binomial), and
    one colored vertical dashed line per book at that book's current line.
- **Splits view**
  - Home vs away mean (with sample sizes).
  - Mean by rest-day bucket (`0-1`, `2`, `3+` days since last game).
- **Hit Rate + Custom Line view**
  - Horizontal bar chart of historical over-rate vs each book's line in the last N
    games, with a tick mark at the book's break-even probability.
  - Custom-line probe: type a hypothetical line and American odds → fitted
    P(over), historical over-rate over the same window, EV per unit for OVER and
    UNDER, and a `+EV/-EV` verdict.
- **Always-visible summary text:** per-book table of `line | odds_over |
  odds_under | P(over) | EV_over | EV_under | hit%`, plus home/away and
  rest-days splits.

The team dropdown filters the player list. Player names not in the DB fall through
to the `nba_api` static lookup, so you can chart any active player even if no game
logs have been ingested for them yet.

#### Operations tab

Every back-end pipeline can be launched and monitored from the desktop UI without
touching the shell. Each section in the sub-notebook builds the right CLI args
behind the scenes, runs the subprocess in its own process group, streams stdout
live to the output panel, and exposes a Stop button (sends SIGTERM):

- **Daily ETL** — db path, season, players, all skip flags, web URLs (file or
  inline), browser auth state file, `--chrome-debug-port`, login URL,
  `--validate-session-before-etl`, `--web-text-force-poll`.
- **Web Text** — Login (headed), Validate Session, Fetch URL, Connect Chrome
  (CDP capture), Extract Chrome Cookies, Sync Active Players Ref. Shared inputs:
  target URL, auth state file, chrome debug port, user data dir.
- **Browser Parser** — urls-file, min parse confidence, max snapshots per URL.
- **Evaluation** — shared start/end date, stat types, windows, distributions;
  buttons for Real-data Benchmark, Distribution Sweep, Line Comparison, Monthly
  Diagnostics.
- **Reverse-Engineering** — source, poll seconds, thresholds, stability runs/
  tolerance, continuous toggle.

Optional flags:
- `--window` (rolling window)
- `--line` (prop line)
- `--odds` (American odds)
- `--opp-def-rating`
- `--spread`
- `--league-avg-def-rating`
- `--defense-sensitivity`
- `--blowout-threshold`
- `--blowout-penalty`
- `--distribution`
- `--defense-severity`
- `--minutes-penalty-severity`
- `--sigma-severity`
- `--correlation-severity`
- `--volatility-severity`
- `--plot` (single mode only)

### 2) Deterministic Smoke Tests (No Live API Required)

```bash
python3 -m unittest nba_model.tests.test_smoke
```

### 3) Baseline Benchmark (Deterministic, Offline)

```bash
python3 -m nba_model.evaluation.run_baseline_benchmark
```

Outputs:
- `nba_model/evaluation/artifacts/baseline_benchmark.csv`
- `nba_model/evaluation/artifacts/baseline_benchmark_summary.md`

### 4) Batch Backtest (Multi-Player / Multi-Window)

Run real-data batch backtests with significance stats (Wilson CI + z-test vs breakeven):

```bash
python3 -m nba_model.evaluation.run_batch_backtest \
  --players "LeBron James" "Stephen Curry" "Nikola Jokic" \
  --windows 5 7 10 15 \
  --stat-types points \
  --distributions normal student_t lognormal \
  --start-date 2024-11-01 \
  --end-date 2025-03-15
```

Notes:
- For points backtests, minutes projection uses spread from game rows when available, then falls back to spread aliases in `betting_lines` (`spread`, `game_spread`, `line_spread`, `vegas_spread`, etc.).

Artifacts are saved under `nba_model/evaluation/artifacts/` with timestamped filenames.

### 4b) DB Inventory Audit

`data/DATABASE_INVENTORY.txt` is an auto-generated snapshot of what's actually in
the SQLite DB. Refresh it any time with:

```bash
.venv/bin/python3 -m nba_model.data.audit_db
# or print to terminal as well:
.venv/bin/python3 -m nba_model.data.audit_db --stdout
# or print only (no file write):
.venv/bin/python3 -m nba_model.data.audit_db --no-write --stdout
```

Sections in the report: tables + row counts, `game_logs` coverage by team
(parsed from `matchup`) and date range, top players by games logged,
`betting_lines` book × stat-type matrix, `betting_line_snapshots` ranges,
`predictions` per stat, `team_defense` seasons, `web_text_snapshots` per URL,
`web_prop_cards` per book, `players` table state, `nba_active_players_ref`
freshness, and a **Known data-quality flags** section that explicitly calls out
gaps (e.g. `players.team` empty for most rows, missing prediction stat types,
orphan `betting_lines` rows).

Same audit is also reachable from the desktop UI: **Operations tab → DB Audit →
Refresh DB inventory** (writes the file *and* streams the full report to the
operations log; an "Open inventory file" button reveals it in your OS file
viewer).

> Current snapshot (re-run after each ETL): the DB holds 90k+ `game_logs`
> rows across 3 seasons and 1k+ players, all 30 teams represented. The
> `players` table is now backfilled (528 of 531 rows have a team; the
> remaining two are draftees with no game logs yet), so the Player Charts
> team-filter dropdown is populated.

### 4c) Bulk NBA Results Ingestion (`leaguegamefinder` + `playergamelogs`)

Fast bulk ingest of team-game results and league-wide player game logs from
`nba_api`. Populates the `games` table (one row per team per game) and
upserts into `game_logs`. This is the canonical way to refresh historical
data — much faster than the legacy per-player `data_loader.py` path because
it issues a single league-wide request per season.

```bash
# Default: regular season + playoffs for the current 3 seasons
python3 -m nba_model.data.nba_results_ingestion

# Custom seasons + games-only refresh (no player logs)
python3 -m nba_model.data.nba_results_ingestion \
  --seasons 2025-26 2024-25 2023-24 \
  --skip-player-logs
```

Behavior:
- `season_type` (Regular Season / Playoffs / Play-In / Pre Season) is derived
  from the `SEASON_ID` prefix in `nba_api`'s response so playoff games are
  correctly tagged even though the endpoint doesn't return `SEASON_TYPE`
  directly.
- `games` uses `INSERT OR REPLACE` on `(game_id, team_id)` so re-runs cleanly
  refresh scores once the game finalizes.
- `game_logs` uses `INSERT OR IGNORE` keyed on `(player_id, game_id)`.
- Built-in retry with exponential backoff handles `nba_api`'s typical
  `ReadTimeout`/throttle errors without surfacing to the caller.
- Both passes are idempotent — safe to run on a cron / GitHub Actions
  schedule without coordinating against the daily ETL.

The frontends consume this directly:
- Streamlit: `Game Results` and `Player Stats Browse` view modes (free tier).
- Tk: `Game Results` and `Player Stats Browse` notebook tabs.
- Programmatic: `pc.fetch_recent_games(...)` and `pc.fetch_player_recent_results(...)` from `nba_model.visualization.player_charts`.

### 4d) Per-Book Scraper Registry (Cross-Book Consensus)

The `nba_model/scrapers/` package registers 20 books that the chart UIs use
to compute the cross-book "book mean" reference line (player props +
implied team totals). Each book exports a `BookScraper` describing its
domain(s), Playwright wait selectors, session markers (login-wall vs
authenticated content), and optional parser hooks.

**Currently producing parsed data (10 of 20):**

| Book | Type | Mechanism |
|---|---|---|
| PrizePicks, Underdog, Pick6, ParlayPlay | Player props (DFS pickem) | Per-book `prop_preprocess` emits `"<name> <line> <stat> <side>"` segments; generic `_CARD_PATTERNS` in `browser_prop_parser.py` extract them. Pick6's parser expands abbreviated names (`J. Brunson`) via `nba_active_players_ref`. |
| BetMGM, Caesars, DraftKings, Bovada | Team lines (spread/total/moneyline) | Per-book `team_line_extractor` returns one record per (game, market, side) using NBA team names normalized via `scrapers/team_names.py`. |
| Kalshi | Team moneylines | Decimal-odds → American conversion; index page only exposes moneyline at the lobby level. |
| VegasInsider (aggregator) | Player-prop **real American odds** from ~11 books → `betting_lines` | `scrapers/vegasinsider.py:extract_odds_rows` parses the cross-book odds grid (over-only cells per book column); `data/vegasinsider_odds_ingestion.py` resolves player_id, attributes each cell to the **underlying** book, and inserts with `source='vegasinsider'` provenance. This is the real-odds source `--use-market-lines` / cross-book line-shopping were starved for. Over-only ⇒ `under_odds` NULL ⇒ feeds market-line math, not two-way arb. |

**Stub-only (config without parser yet):** fliff, sleeper, dabble, fanduel, betrivers, fanatics, espnbet, hardrockbet, oddsshark, bettingpros. Their fetch path runs and stores snapshots; add a parser by implementing `prop_preprocess` (DFS shape) or `team_line_extractor` (sportsbook shape) in their `nba_model/scrapers/<book>.py` once an authenticated NBA-page sample is on disk.

**Fetch-path / blocker status (2026-07-21 live probe, NBA offseason):**
- **espnbet → theScore Bet** — ESPN BET rebranded; scraper now targets `sportsbook.thescore.bet` (`espnbet.com` alias). Loads cleanly over CDP (old ENV/cert blocker cleared); offseason shows NBA *futures* only, so the `team_line_extractor` awaits an in-season game capture.
- **DraftKings** — **MLB team lines LIVE-VERIFIED (2026-07-22)**: the fetch now uses an `event-cell` wait selector + a `body.innerText` `js_extractor` (DK's virtualized grid is dropped by the generic HTML-parse path), and the DK-specific `extract_team_lines_dk` handles DK's token order (moneyline after each over/under block); 84 rows / 11 games land in `web_team_lines` (sport='mlb'). The DK **NBA** board is offseason-empty (futures only) so its NBA extractor still awaits an in-season capture, but its fetch is now robust (~25KB fresh capture).
- **Fliff** — board renders in an emulator iframe; a `js_extractor` (`scrapers/fliff.py:extract_iframe_text`) reaches it (parent frame is marketing only). Domain `getfliff.com` (+`fliff.com` alias). Re-verified 2026-07-22: live capture shows a real MLB/WNBA/MLS slate, but as game **moneylines**, not PP-style More/Less **player** props — so `prop_preprocess` is still pending a More/Less player board (MECH-verified fetch only).
- **Fanatics** — marketing-only on the web (real board is app-gated); blocked-with-proof.
- **BettingPros** — NBA odds/props pages are Premium/JS-gated and server-side-thin; blocked-with-proof.
- **OddsShark** — `/nba/computer-picks` is model projections, not real book odds; out of scope for the odds tables.
- **sleeper / dabble / hardrockbet** — mobile-app-only (hardrockbet also 21+ account-gated); marked blocked, stub configs kept.

**End-to-end flow (single book):**
```bash
# 1. Snapshot via real Chrome on :9222 (after manual login in that Chrome window)
python3 -m nba_model.model.web_text_ingestion \
  --urls "https://app.prizepicks.com/board/nba" \
  --chrome-debug-port 9222

# 2. Parse stored snapshot into web_prop_cards
python3 -m nba_model.model.browser_prop_parser \
  --urls "https://app.prizepicks.com/board/nba"

# 3. Parse stored snapshot into web_team_lines (sportsbooks)
python3 -m nba_model.model.team_line_parser \
  --urls "https://www.ma.betmgm.com/en/sports/basketball-7"
```

Cross-book consensus is read by the chart code via:
- `db.get_consensus_prop_lines(player_name, stat_type, side, since_hours, min_books)`
- `db.get_consensus_team_lines(away_team, home_team, market_type, side, since_hours, min_books)`

Both return `mean_line`, `min_line`, `max_line`, `n_books`, and the contributing-book list. The chart's `book mean X.X` reference line is derived from these — for player charts directly, for team `points` via `(game_total - team_spread) / 2` per book. Non-points team charts have no lobby line, so `get_consensus_prop_lines` also feeds a `props-derived team mean` = Σ of the team's players' consensus prop lines (`player_charts._fetch_props_derived_team_reference`; ≥5-player floor, `matchup`-based roster) — a derived signal, drawn distinctly and never labeled a book line.

### 5) Daily ETL Runner (Game Logs + Defense + Odds + Reverse Engineering)

Run a single daily pipeline job with retry + JSON report output:

```bash
python3 -m nba_model.data.daily_etl \
  --players "LeBron James" "Stephen Curry" \
  --season 2024-25 \
  --retries 2 \
  --retry-delay-seconds 1 \
  --report-dir nba_model/data/artifacts
```

Notes:
- By default, it force-refreshes game logs, updates `team_defense`, ingests odds, and then runs `reverse_engineering` in continuous mode.
- Odds step auto-skips when no API key is set (`ODDS_API_KEY`/`THE_ODDS_API_KEY`).
- Odds polling is rate-limited by default to once per 24 hours in CLI runs (`--odds-min-hours-between-polls 24`).
- Use `--force-odds-poll` to bypass that guard for a manual refresh.
- Use `--web-text-urls` (or `--web-text-urls-file`) to fetch raw visible text directly from public web pages.
- Browser parser step now runs after web-text ingestion and attempts to extract structured prop cards (`player`, `stat`, `line`, `side`, `book`, `timestamp`) into `web_prop_cards`.
- Parsed names are auto-classified with `nba_active_players_ref` as `active_nba` vs `non_nba`, and each row keeps `parse_confidence` + raw card text for auditability.
- Use `--skip-browser-parser` to disable parsing, and tune extraction with `--browser-parser-min-parse-confidence`, `--browser-parser-max-snapshots-per-url`, and `--browser-parser-max-total-snapshots`.
- For authenticated web sessions, pass `--browser-auth-state-file` and/or `--browser-user-data-dir` so web-text ingestion runs in browser context with your saved login state.
- Web-text polling is also guarded per URL by default (`--web-text-min-hours-between-polls 24`).
- Not every site will parse equally well with raw text extraction (dynamic JS pages, bot protection, and custom HTML layouts can limit coverage).
- Reverse-engineering auto-skips when the odds step is skipped/failed; use `--skip-reverse-engineering` to disable it explicitly.
- Use `--reverse-engineering-single-pass` to run one pass instead of continuous polling.
- For automation, set guardrails with `--reverse-engineering-max-runs` or `--reverse-engineering-max-wait-minutes`.
- Use `--all-db-players` to refresh every player currently in the local `players` table.
- Use `--min-players N` to auto-expand from active NBA players if the selected pool is smaller than `N`.
- Use `--skip-zero-game-players` to skip non-explicit players that currently have no local game logs.
- Use `--strict` for cron jobs to return non-zero exit code on failed/partial runs.

Example ETL run with the same continuous thresholds:

```bash
python3 -m nba_model.data.daily_etl \
  --skip-game-logs \
  --skip-team-defense \
  --reverse-engineering-source both \
  --reverse-engineering-poll-seconds 300 \
  --reverse-engineering-min-inferred-rows 25 \
  --reverse-engineering-min-book-stat-groups 2 \
  --reverse-engineering-min-player-segment-groups 5 \
  --reverse-engineering-require-stability-runs 2 \
  --reverse-engineering-stability-tolerance 0.10
```

Example to grow game-log refresh beyond the default 5-player seed:

```bash
python3 -m nba_model.data.daily_etl \
  --all-db-players \
  --min-players 150 \
  --skip-zero-game-players \
  --game-log-games 200 \
  --skip-odds \
  --skip-reverse-engineering
```

Example odds polling with once-per-day guard while the program is running:

```bash
python3 -m nba_model.data.daily_etl \
  --skip-game-logs \
  --skip-team-defense \
  --odds-min-hours-between-polls 24
```

Example direct website text ingestion (no API key) while ETL is running:

```bash
python3 -m nba_model.data.daily_etl \
  --skip-game-logs \
  --skip-team-defense \
  --skip-odds \
  --skip-reverse-engineering \
  --web-text-urls "https://example.com/sportsbook/nba/props" \
  --web-text-min-hours-between-polls 24
```

Authenticated browser-session ingestion (manual runs only):

```bash
.venv/bin/playwright install chromium

.venv/bin/python -m nba_model.data.daily_etl \
  --skip-game-logs \
  --skip-team-defense \
  --skip-odds \
  --skip-reverse-engineering \
  --web-text-urls-file data/config/web_text_urls.txt \
  --browser-auth-state-file data/config/auth/underdog_state.json \
  --browser-user-data-dir data/config/auth/underdog_profile
```

Notes:
- Browser-auth mode expects Playwright installed in the Python environment you use to run the command.
- Recommended runtime is project `.venv` (`.venv/bin/python ...`) so browser dependencies stay isolated.
- This project auto-prefers local `.playwright-browsers/` binaries when available.

#### PrizePicks — CDP Workflow (Required for Multi-Layer Bot Protection)

PrizePicks runs Cloudflare + PerimeterX + DataDome simultaneously. All three tie session cookies to the browser's TLS fingerprint, so Playwright's Chromium is blocked at the network layer regardless of JS-side stealth patches. The only reliable approach is to route everything through a **real running Chrome** via Chrome DevTools Protocol (CDP).

**One-time setup — install dependencies:**

```bash
.venv/bin/python3 -m pip install playwright-stealth pycookiecheat
```

**Step 1: Launch Chrome with remote debugging**

```bash
open -na "Google Chrome" --args \
    --remote-debugging-port=9222 \
    --user-data-dir=/tmp/pp-chrome-profile
```

**Step 2: Log in to PrizePicks** in that Chrome window. Complete any Cloudflare/location verification until you see the player props board.

**Step 3: Extract the full session (cookies + localStorage JWT)**

```bash
.venv/bin/python3 -m nba_model.model.web_text_ingestion \
  --connect-chrome https://app.prizepicks.com/board/nba \
  --browser-auth-state-file data/config/auth/prizepicks_state.json \
  --chrome-debug-port 9222
```

**Step 4: Validate the session**

```bash
.venv/bin/python3 -m nba_model.model.web_text_ingestion \
  --validate-session https://app.prizepicks.com/board/nba \
  --browser-auth-state-file data/config/auth/prizepicks_state.json \
  --chrome-debug-port 9222
```

**Step 5: Fetch/scrape through real Chrome** (keep the Chrome window open while running)

```bash
.venv/bin/python3 -m nba_model.model.web_text_ingestion \
  --urls "https://app.prizepicks.com/board/nba" \
  --browser-auth-state-file data/config/auth/prizepicks_state.json \
  --chrome-debug-port 9222 \
  --force-poll
```

Notes:
- Chrome must remain open with `--remote-debugging-port=9222` for the duration of any scrape run.
- `--connect-chrome` captures both cookies AND `localStorage` (which stores PrizePicks JWT auth tokens) — unlike `--extract-chrome-session` which only captures cookies.
- The `--chrome-debug-port` flag is also accepted by `--validate-session` to route validation through the same real Chrome.
- If Chrome closes unexpectedly, re-run Steps 1–2 and then Step 3 to refresh the session state.
- For UnderDog, Playwright + `playwright-stealth` + `--login` is usually sufficient (lighter bot protection).

Standalone direct web-text CLI:

```bash
python3 -m nba_model.model.web_text_ingestion \
  --urls "https://example.com/sportsbook/nba/props" \
  --min-hours-between-polls 24 \
  --browser-auth-state-file data/config/auth/underdog_state.json
```

Standalone browser-parser CLI (reads from `web_text_snapshots` and writes `web_prop_cards`):

```bash
python3 -m nba_model.model.browser_prop_parser \
  --urls-file data/config/web_text_urls.txt \
  --min-parse-confidence 0.50 \
  --max-snapshots-per-url 2
```

Sync active NBA players reference into DB + local file (used for filtering/classifying non-NBA names):

```bash
python3 -m nba_model.model.web_text_ingestion \
  --sync-active-players-ref \
  --active-players-output-file data/config/active_nba_players.txt
```

#### 5b) Automated Daily ETL (GitHub Actions)

This repository includes a scheduled GitHub Actions workflow (`.github/workflows/daily_etl.yml`) that runs the daily ETL once per day:

- **Schedule**: 08:00 UTC (configurable via the `cron` line in the workflow).
- **Command in CI**: `python -m nba_model.data.daily_etl --strict --skip-game-logs --skip-team-defense --skip-reverse-engineering` (stats.nba.com times out from GitHub’s network; game logs and team defense are for local or self-hosted runs).
- **Full ETL locally**: `python -m nba_model.data.daily_etl --strict`
- **Required secret**: `ODDS_API_KEY` (configure in your GitHub repository Settings → Secrets and variables → Actions). Without it, the odds step is skipped and the run still succeeds.

Daily ETL runs emit:

- A structured JSON report under `nba_model/data/artifacts/`.
- A timestamped log file under `nba_model/data/logs/` (e.g. `daily_etl_YYYYMMDD_HHMMSS.log`).

### 6) Real-Data Multi-Player Benchmark (Player/Window CIs)

```bash
python3 -m nba_model.evaluation.run_real_data_benchmark \
  --players "LeBron James" "Stephen Curry" "Nikola Jokic" "Luka Doncic" \
           "Jayson Tatum" "Giannis Antetokounmpo" "Shai Gilgeous-Alexander" \
           "Kevin Durant" "Anthony Edwards" "Damian Lillard" \
  --windows 5 7 10 15 \
  --stat-types points \
  --distributions normal \
  --start-date 2024-11-01 \
  --end-date 2025-03-15
```

Exports include per-player/window confidence interval artifacts.

### 7) Distribution Sweep Benchmark (ROI + Calibration + Significance)

```bash
python3 -m nba_model.evaluation.run_distribution_sweep \
  --windows 5 7 10 15 \
  --stat-types points assists rebounds pra \
  --distributions normal student_t binomial poisson exponential uniform lognormal power_law \
  --start-date 2024-11-01 \
  --end-date 2025-03-15
```

Exports include distribution/stat summaries for ROI, Brier score, and significance.

### 8) Line Comparison + Monthly Diagnostics

```bash
# Cross-book and model-vs-book value comparison
python3 -m nba_model.evaluation.line_comparison \
  --start-date 2024-11-01 \
  --end-date 2025-03-15 \
  --stat-types points assists rebounds pra \
  --edge-threshold 0.02

# Monthly drift, drawdown, and calibration diagnostics
python3 -m nba_model.evaluation.monthly_diagnostics \
  --start-date 2024-11-01 \
  --end-date 2025-03-15 \
  --stat-types points assists rebounds pra
```

#### Comparing to “the market” vs other forecasting models

- **Model-vs-market**: The pipeline compares **this model** to **sportsbook lines** (the “market”). `line_comparison` produces model-vs-book and book-vs-book outputs; backtests can use market lines via `--use-market-lines` and `--market-book`. So you are checking your forecasts against whatever books you ingest (DraftKings, FanDuel, etc.).
- **Other forecasting models**: There is no built-in comparison to named external models (e.g. ESPN, FiveThirtyEight, or other projection systems). To do that you would need to ingest those models’ predictions into the DB (or a separate table) and add a small comparison script that computes differences vs your model.

#### Using smaller or alternate books (e.g. Fliff, Kalshi)

Odds come from **The Odds API**, which supports many bookmakers (including Fliff, Kalshi, and other smaller or regional books). The code does not hardcode book names; it stores whatever `book` the API returns.

- **Ingest specific books**: In daily ETL or odds ingestion, pass the bookmaker keys the API expects (e.g. `fliff`, `kalshi`):
  ```bash
  python3 -m nba_model.data.daily_etl --strict --skip-game-logs --skip-team-defense \
    --bookmakers fliff kalshi
  ```
  Or with the standalone odds module:
  ```bash
  python3 -m nba_model.model.odds_ingestion \
    --db-path data/database/nba_data.db \
    --bookmakers fliff kalshi
  ```
- **Backtest / comparison using one book**: Use `--market-book` to restrict to that book’s lines:
  ```bash
  python3 -m nba_model.evaluation.run_batch_backtest \
    --use-market-lines --market-book fliff \
    --players "LeBron James" ... --stat-types points ...
  ```
  `line_comparison` uses all books present in `betting_lines`; filter by date/stat and optionally by book in downstream analysis.
- **Caveats**: (1) The Odds API’s list of bookmakers and keys can change; confirm keys (e.g. `fliff`, `kalshi`) in the API docs. (2) Kalshi is prediction-exchange style; their NBA coverage may be event-based rather than traditional player over/under lines, so availability may differ from FanDuel/DraftKings.

### 9) Prop Board Generator (All Player Props for a Game)

Generate a prop-style board for all available player props (both teams) for a given game/date, using rolling-history projections and the per-stat default distributions:

```bash
python3 -m nba_model.model.prop_board \
  --game-date 2025-03-01 \
  --home-team LAL \
  --away-team BOS \
  --stat-types points assists rebounds pra \
  --db-path data/database/nba_data.db
```

Outputs a CSV (to stdout by default) with one row per player/stat/line, including:

- projected `mu` and `sigma`
- chosen `distribution` (from `DEFAULT_DISTRIBUTION_BY_STAT`)
- model `prob_over`
- implied probabilities from book odds
- EV for both over and under.

### 10) Market Data Quality + CLV Proxy

Run basic data-quality checks on `betting_lines` and `betting_line_snapshots`:

```bash
python3 -m nba_model.evaluation.market_data_quality \
  --db-path data/database/nba_data.db \
  --max-snapshot-age-hours 6
```

This produces a JSON summary under `nba_model/evaluation/artifacts/` with counts of missing fields, duplicate snapshots, and a simple snapshot freshness flag.

Compute a simple CLV-style proxy from historical line snapshots:

```bash
python3 -m nba_model.evaluation.clv_proxy \
  --db-path data/database/nba_data.db \
  --start-date 2024-11-01 \
  --end-date 2025-03-15 \
  --stat-types points assists rebounds pra
```

This exports a CSV with open/close line/odds and implied-prob changes per `(player, game_date, stat_type, book, market_key)` that can be joined with model signals offline.

## Production defaults (from benchmarks)

Default distribution per stat type is defined in `nba_model/model/simulation.py` as `DEFAULT_DISTRIBUTION_BY_STAT`. These should be set after running the real-data benchmark and distribution sweep and reviewing artifacts:

1. **Real-data benchmark** (player/window CIs):
   ```bash
   python3 -m nba_model.evaluation.run_real_data_benchmark \
     --windows 5 7 10 15 \
     --stat-types points \
     --distributions normal \
     --start-date 2024-11-01 \
     --end-date 2025-03-15
   ```

2. **Distribution sweep** (ROI/calibration/significance by distribution and stat):
   ```bash
   python3 -m nba_model.evaluation.run_distribution_sweep \
     --windows 5 7 10 15 \
     --stat-types points assists rebounds pra \
     --start-date 2024-11-01 \
     --end-date 2025-03-15
   ```

3. Review artifacts in `nba_model/evaluation/artifacts/` (e.g. `distribution_sweep_distribution_summary_*.csv`, `distribution_sweep_summary_*.md`).
4. Pick the best distribution per stat (e.g. by `avg_roi` or significance) and update `DEFAULT_DISTRIBUTION_BY_STAT` in `nba_model/model/simulation.py`. Use `get_default_distribution(stat_type)` in code when a single default is needed for a given stat.

### Current defaults (2026-06-04 sweep)

| Stat | Default | Why |
|---|---|---|
| points | `normal` | Sweep inconclusive — every distribution that placed bets posted a negative `avg_roi`. Keep baseline. |
| assists | `normal` | Sweep inconclusive — same pattern. |
| rebounds | `poisson` | Only family with a positive `avg_roi` (+8.78%, n=482 bets) in the 2026-06-04 sweep. |
| pra | `normal` | Sweep inconclusive. |

Methodology caveat: the sweep's default `line = expected_value` makes
symmetric families (normal / student_t / uniform) degenerate — `prob_over`
at the mean is ~0.5, the 0.55-edge filter rejects every wager, and these
three return zero bets. Asymmetric families therefore dominate the
`avg_roi` ranking by construction — that's a property of the backtest
harness, not evidence that they fit player props better than normal in
production. To re-rank under realistic conditions, the sweep must run
with `--use-market-lines`, which reads settlement lines from `betting_lines`.

### Backfilling `betting_lines` for `--use-market-lines`

Live odds-API history isn't available in this environment, so the market
lines are derived data-driven from the props we already scrape into
`web_prop_cards` (latest line per player/stat/book/game-day; DFS over/under
default to the -110 breakeven). Re-run workflow:

```bash
# 1. Backfill betting_lines from scraped web_prop_cards (idempotent; re-runnable).
#    --dry-run first to preview candidate/resolved counts.
.venv/bin/python3 -m nba_model.data.historical_odds_backfill \
    --db-path data/database/nba_data.db --dry-run
.venv/bin/python3 -m nba_model.data.historical_odds_backfill \
    --db-path data/database/nba_data.db --lookback-hours 168

# 2. Re-run the distribution sweep against those market lines.
.venv/bin/python3 -m nba_model.evaluation.run_distribution_sweep \
    --use-market-lines --require-market-line \
    --stat-types points assists rebounds pra
```

`historical_odds_backfill` resolves player names via
`nba_active_players_ref` → `players`, drops unresolved names, and skips exact
duplicates + implausible lines on insert, so it is safe to run repeatedly as
the Chrome-host ETL accumulates more `web_prop_cards`. Coverage is still only
as wide as the scraped props; update the production-default distributions
above once a market-line sweep produces a non-degenerate ranking.

Note: `SUPPORTED_DISTRIBUTIONS` now includes `negative_binomial`
(overdispersed counts; method-of-moments parameterization with a
Poisson fallback when variance ≤ mean). The chart-overlay vocabulary
in `player_charts.py` / `plotly_charts.py` (normal / poisson /
negative_binomial) is a visual subset of the model vocabulary — both
share the same canonical names via `normalize_distribution_name`.

### Edge Scanner model modes (WS9 — unify scoring)

`edge_scanner.score_prop_edges(..., model_mode=...)` accepts three modes:

| Mode | μ / σ | Distribution |
|---|---|---|
| `chart_mean` (default) | last-N game mean / sample std | normal |
| `rolling` | rolling μ/σ from the prop_board stack (DataLoader) | normal |
| `full` | rolling μ/σ **+ `blend_team_prior`** (pace + implied team total when the player's team has a prior) | **`get_default_distribution(stat)`** (rebounds → poisson, others → normal) |

`full` mode runs the same projection stack as the hourly `predictions`
recompute — the shared helpers live in `prop_board`
(`build_history_from_games` → `project_stat_moments` / `project_prop_line`),
so the scanner and the stored predictions can't drift. The scored frame keeps
`SCORED_COLUMNS` as its ordered prefix and appends `distribution` + `model_mode`.

```bash
python -m nba_model.model.edge_scanner --model-mode full \
    --books underdog prizepicks --min-edge 0.05
```

## Paper trading / bet_log (WS10 — validation before auto-bet)

Measurement tooling that gates any future auto-betting. **No execution layer.**

- **`bet_log` table** — one row per staked paper pick (line, side, model prob,
  edge, Kelly fraction, stake units, `status` ∈ pending/won/lost/push/void,
  `clv_delta`). `DatabaseManager.insert_bet_log_rows` / `settle_bet_log()` grade
  pending rows against `game_logs` (same stat definitions as
  `backfill_predictions_outcomes`) and fill `clv_delta` from the closing
  `betting_line_snapshots` row when present.
- **Bet-slip export** — `nba_model.evaluation.bet_slip` pulls the slate's edges
  through Edge Scanner **full** mode, applies gates (min edge, min prob, max
  picks, capped fractional Kelly), writes a timestamped CSV + JSON under
  `nba_model/evaluation/artifacts/`, and inserts the picks into `bet_log` as
  `pending`. This is the paper-trading entry point.

  ```bash
  # Preview (no DB writes, no artifacts):
  python -m nba_model.evaluation.bet_slip --books underdog prizepicks \
      --min-edge 0.03 --min-p 0.55 --max-picks 10 --dry-run
  # Commit the slip to bet_log + artifacts (drop --dry-run):
  python -m nba_model.evaluation.bet_slip --books underdog prizepicks \
      --min-edge 0.03 --min-p 0.55 --max-picks 10
  ```
- **Calibration report** — `nba_model.evaluation.calibration_report` builds a
  per-stat reliability table (predicted-prob buckets vs realized rate) + Brier
  score from settled `predictions` or `bet_log`, writing CSV + md artifacts (no
  plotting dependency).

  ```bash
  python -m nba_model.evaluation.calibration_report --source bet_log
  ```
- **Optional hourly maintenance** — `hourly_update --settle-bet-log` (default
  OFF) settles pending `bet_log` rows and refreshes the calibration artifact.

Phase 1 backtests over these tools stay data-starved until real in-season market
data lands in `betting_lines` / `betting_line_snapshots` (a Mac-host ETL task).

## LLM calibration benchmark (WS11 — measurement only)

How calibrated are LLMs at NBA props, scored exactly like the model and the
market? Never used to pick or size bets.

- **`llm_forecasts` table** — one row per (run, model, arm, prop): `prob_over`,
  every raw reply, `parse_status` (ok / invalid / refusal), `retro`,
  `info_cutoff_utc`, `training_cutoff`, the `prediction_id` used as the model
  baseline, and `outcome` / `actual_result` filled by
  `DatabaseManager.settle_llm_forecasts()` (the same code path as
  `backfill_predictions_outcomes`). A read-only open does not require the table.
- **Collector** — `nba_model.evaluation.llm_forecast`. Historical runs need
  `--retro` (rows labeled `retro=1`; forward runs aren't built yet). The
  default `blind` prompt holds player, team, opponent, date, stat, line, and
  the last-N game log before the game — never the outcome or a price; `--arm
  market` adds the de-vigged price and only runs on props with a real
  two-sided price. Replies must be one decimal in [0, 1] (one re-ask, then
  `invalid`). Every reply is cached by prompt hash under
  `data/cache/llm_forecasts/`, so re-runs are free. `--max-cost-usd` (default
  5) blocks a run whose worst-case estimate is higher.

  ```bash
  # Cost estimate + sample prompt, then stop (no API call, no DB write, no files):
  python -m nba_model.evaluation.llm_forecast --retro --provider anthropic \
      --model claude-opus-5-5 --limit 50 --dry-run
  # Real run: needs `pip install anthropic` + ANTHROPIC_API_KEY in the shell env.
  python -m nba_model.evaluation.llm_forecast --retro --provider anthropic \
      --model claude-opus-5-5 --limit 50 --run-id retro-v1
  # OpenAI (or any OpenAI-compatible endpoint via --base-url / --api-key-env):
  # OPENAI_API_KEY + explicit pricing, since list prices aren't bundled.
  python -m nba_model.evaluation.llm_forecast --retro --provider openai \
      --model <model-id> --price-in-per-mtok <usd> --price-out-per-mtok <usd> \
      --limit 50 --run-id retro-v1
  ```

  Keys are read from the environment only and never logged, stored or echoed.
  The prop universe is settled `predictions` rows (backtest sweeps: 13
  players, 2024-11 → 2025-03). By default it keeps half-point lines within
  3 SDs of the player's last-10 mean (`--line-kind any`, `--max-line-z 0` to
  widen), drops lines that exist only as a backtest model mean, samples
  deterministically by `--seed`, and uses the production-config row
  (`get_default_distribution`, window 10) as the model baseline. A run never
  re-answers a prop it already holds; changing the prompt or settings needs a
  new `--run-id`. Market prices count only if scraped before 16:00 UTC on
  game day.
- **Report** — `calibration_report --source llm --run-id RUN` scores every
  LLM next to the model, the market (de-vigged `betting_lines` price, else
  -110 → 0.5238) and a constant 0.5 on the common prop set, with the Brier
  decomposition (reliability / resolution / uncertainty) and ECE. Retro props
  whose model training cutoff is unknown or on/after the game date go in a
  separate "possible leakage" block, never the headline (`--training-cutoff`
  on the collector records a known cutoff). The report also flags points
  props whose model baseline comes from stored backtest rows: those rows
  predate the 2026-12-07 `injury_proxy` look-ahead fix (the feature used to
  read the target game's own minutes), so those model numbers are optimistic
  until the sweeps are re-run (see notes.txt WS11).

  ```bash
  python -m nba_model.evaluation.calibration_report --source llm --run-id retro-v1
  ```

## Baseline Benchmark Results

Baseline benchmark now runs with the same template across:
- `points`
- `assists`
- `rebounds`
- `pra` (points + rebounds + assists)

Latest results are generated into:
- `nba_model/evaluation/artifacts/baseline_benchmark.csv`
- `nba_model/evaluation/artifacts/baseline_benchmark_summary.md`

## Known Limitations

- Benchmark metrics are synthetic and validate pipeline behavior, not live betting edge.
- The Book Edge Scanner ranks **model edge**, not guaranteed arbitrage. Its default `chart_mean` mode uses a simpler normal fit; `--model-mode full` now runs the full prop_board projection (rolling μ/σ + team priors + per-stat distribution) matching the stored predictions, but the scanner is still **not validated for auto-betting** until WS10 paper-trading (`bet_log`) accumulates settled market data (see `notes.txt`).
- Live NBA API calls require network access when cache/database does not already contain player games.
- Cross-book/model-vs-book and monthly diagnostics depend on having populated `betting_lines` and `predictions` data.
- The Book Edge Scanner and Line Movement views need scraped `web_prop_cards` / `betting_line_snapshots` rows from the Chrome-host ETL; both show an empty-state until that data is present.
- The Cross-book view's **line shopping / middle** signals work off the DFS board (`web_prop_cards`), but its **TRUE arb** detection is data-starved until real sportsbook odds are scraped into `betting_lines` in-season — DFS -110 defaults can never be arb, so the arb count stays 0 in the offseason (expected; the view shows a clean empty-state).
- 10 of 20 scrapers are still parser-less. theScore Bet / DraftKings / Fliff have working fetch paths but their NBA extractors await in-season captures (July boards are legitimately empty); Fanatics / Sleeper / Dabble are mobile-app-only, BettingPros is subscription-gated, HardRock needs a 21+ account, and OddsShark publishes projections rather than book odds (see the blocker table in `notes.txt`).
- `betting_lines` market coverage is thin. Use `nba_model.data.historical_odds_backfill` to derive additional market lines from scraped `web_prop_cards` before running `--use-market-lines` sweeps / CLV analysis; coverage is then bounded by how many props the Chrome-host ETL has scraped.

## Operational Runbook (ETL & Odds Ingestion)

- **Scraping autopilot (Mac host, launchd) — INACTIVE since 2026-09-28.** The
  owner disabled the LaunchAgents (California geo-blocks; see
  `data/config/blocked_books.txt`). Don't load them unless the owner re-enables
  scraping; the steps below are kept for that. Full runbook in
  [scripts/scheduler/README.md](scripts/scheduler/README.md). Two LaunchAgents:
  `com.nba.scraping-chrome` keeps a dedicated scraping Chrome alive
  (`--remote-debugging-port=9222`, persistent profile at
  `~/Library/Application Support/nba-scraping-chrome` — never the daily Chrome
  profile; `KeepAlive=true`), `com.nba.hourly` runs the hourly ETL at :05 past
  every hour (wall-clock `StartCalendarInterval`), and the optional
  `com.nba.keep-awake` (`caffeinate -s`) stops system sleep on AC power so the
  loop keeps running. One-time login pass: `scripts/scheduler/login_setup.sh`
  (opens a tab per auth book, live checklist; you type the credentials). Books
  blocked for non-auth reasons (geo/age) go in `data/config/blocked_books.txt`.
  - Load: `sed "s|/ABSOLUTE_PATH_TO_REPO|$(pwd)|g" scripts/scheduler/<agent>.plist > ~/Library/LaunchAgents/<agent>.plist`
    then `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/<agent>.plist`
    (Chrome agent first; sign in to the books once in that window).
  - Unload: `launchctl bootout gui/$(id -u)/com.nba.hourly`,
    `launchctl bootout gui/$(id -u)/com.nba.keep-awake` and
    `launchctl bootout gui/$(id -u)/com.nba.scraping-chrome` (quitting Chrome
    alone just gets it relaunched).
  - Alerts: set `NBA_ALERT_WEBHOOK_URL` in the hourly plist (or pass
    `--alert-webhook-url`); a macOS notification also fires. Book sessions are
    classified every hour (`ok` / `login-needed` / `unreachable`, top-level
    `session_health` in the report) and a re-login alert fires once per NEW
    login-needed — re-signing in to that book in the scraping Chrome is the
    only routine manual step. No automated logins or stored credentials.
- **CDP Chrome tab hygiene (scraping host)**: the fetcher reuses an existing tab
  on the target's DOMAIN (not the exact URL) and reuse skips navigation and
  content waits, so a leftover tab yields a silently-stale capture (this masked a
  DraftKings grid regression on 2026-07-22). The hourly runner now closes every
  open tab on a target host before fetching (default ON; `--no-close-stale-tabs`
  to skip). For manual runs pass `--close-stale-tabs` to
  `python -m nba_model.model.web_text_ingestion` with `--chrome-debug-port`.
- **Check scheduler health**:
  - Verify the `Daily NBA ETL` GitHub Actions workflow is running on schedule and succeeding.
  - On failures, inspect the workflow logs and the **"Show ETL failure summary"** step (which prints per-step status from the last report).
- **When daily ETL fails in GitHub Actions**:
  - Download the **etl-artifacts-** artifact from the failed run; it contains the latest ETL report JSON and logs.
  - In CI, **game_logs** and **team_defense** are skipped by design (stats.nba.com times out from GitHub runners). If the run still fails, the cause is usually the **odds** step (e.g. invalid or missing `ODDS_API_KEY`). Fix odds config or run ETL locally for full data.
  - For full ETL (game logs + team defense), run locally: `python -m nba_model.data.daily_etl --strict`.
- **Inspect ETL artifacts**:
  - JSON ETL reports are stored under `nba_model/data/artifacts/` and include per-step statuses and errors.
  - Detailed ETL logs are stored under `nba_model/data/logs/`.
- **Handling Odds API issues**:
  - Confirm `ODDS_API_KEY` is present and valid (locally via environment variable; in CI via GitHub secret).
  - Review ETL report `steps["odds"]` payload for API error messages and retry behavior.
  - If The Odds API is unavailable, rerun ETL later; game logs and team defense can still be refreshed with `--skip-odds`.
- **Recovering from partial/failed runs**:
  - Use `--strict` in automated contexts so failures surface as non-zero exit codes.
  - For manual recovery, rerun ETL for a narrower player set or with `--use-cache-for-game-logs` to reduce load.

## Roadmap (what's left)

Open-access NBA deploy is shippable today. Full detail + model/auto-bet plan in **`notes.txt`**.

**Near-term (NBA):**
1. **In-season scraping** — Mac hourly ETL + `scripts/publish_db.sh` so the cloud DB stays fresh. This also unblocks everything below: real market data is the missing input.
2. **Stub scrapers** — add parsers for the 11 books that only store snapshots today; sportsbook odds feeds are what make TRUE-arb detection and CLV meaningful.
3. **Validate before any auto-bet** — the tooling shipped (Edge Scanner `full` mode, `cross_book_arb.py`, `bet_log` / `bet_slip` / `calibration_report`); what's left is running it: market-line backtests, a 4–8 week paper-trade, and calibration review (`notes.txt` WS10 Phases 1–2).

**Later:** multi-sport web views (MLB beta data exists off NBA path), structured logging. (Team charts now cover assists/rebounds/pra/3pm/fgm with a props-derived team reference for the non-points stats.) Multi-sport rollout: [docs/MULTI_SPORT_PLAN.md](docs/MULTI_SPORT_PLAN.md).
