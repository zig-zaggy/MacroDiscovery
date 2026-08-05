# User manual

How to actually use what's built. This grows as analytical modules land — right now it covers the data layer, the hypothesis engine, the validation gauntlet, and network analysis.

Everything here is tested against the real store. Where a command's output is shown, that is what it printed.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell; .venv/bin/activate on Unix
pip install -e ".[dev]"
pytest                            # 221 tests
```

### VS Code

`.vscode/settings.json` is committed and does four things: points at `.venv`, adds a **PowerShell (.venv)** terminal profile that activates it explicitly, enables pytest in the Testing panel, and stops the file watcher scanning `data/`.

**Reload the window after pulling** (Ctrl+Shift+P → *Developer: Reload Window*), then open a new terminal. You should see `(.venv)` in the prompt.

The explicit terminal profile exists because the Python extension's own auto-activation is unreliable on Windows PowerShell — it races terminal creation and skips silently when the interpreter came from a settings file rather than being picked interactively. The profile runs `Activate.ps1` before handing over the prompt, so it cannot be missed.

If a terminal still comes up unactivated:

1. **Check the profile is being used.** The terminal dropdown (the `∨` beside `+`) should list *PowerShell (.venv)*. Pick it explicitly if a stale default is winning.
2. **Check the execution policy.** `Get-ExecutionPolicy -Scope CurrentUser` must not be `Restricted`; if it is, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
3. **Activate by hand** — the profile just automates this:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
4. **Skip activation entirely.** Nothing requires it; `.venv\Scripts\python.exe` works from any shell, and that is what every command in this manual falls back to.

To confirm which interpreter you are on:

```python
import sys; print(sys.prefix)   # should end in .venv
```

`.vscode/launch.json` gives you F5 configurations: **Quickstart**, **Current file** (runs from the repo root so `data/store` resolves), and CLI commands including one that prompts for arguments.

Two things worth knowing before you start:

- **`data/` is not in git.** It holds ~300 MB of cache and store. If you're on a fresh clone, see [Rebuilding the data](#rebuilding-the-data).
- **FRED needs a free key**, in `data/.env` as `FRED_API_KEY=...`. Everything else works without credentials.

## What's in the store

| | |
| --- | --- |
| Observations | 6.2M across 1,074 indicators, 219 entities, 1750–2026 |
| Relations | 181,649 bilateral trade edges, 209 countries, 2015–2022 |
| Searchable | 1,065 indicators that are both curated **and** have data |
| Sources | World Bank, FRED, OWID (energy + CO₂), Penn World Table, Ember, Comtrade |

Searchable indicators by domain layer:

| Layer | Count | Layer | Count |
| --- | ---: | --- | ---: |
| Production | 206 | Composition | 110 |
| Trade | 150 | Monetary | 97 |
| Institutions | 138 | Health | 94 |
| Financial | 137 | Physical | 62 |
| | | Environment | 40 |
| | | Innovation | 31 |

## Looking around

Start here. Every command takes `--data` if your store isn't at `./data`.

```powershell
macrodiscovery status              # what is stored, and where it came from
macrodiscovery eda --severity high # data-quality problems worth knowing about
macrodiscovery validate            # check curation metadata against the values
```

`eda` is worth running before you trust anything. It found 22 indicators whose stored units contradicted their own values — labels saying "% of population" over data with a median of 3,200.

### Pull a panel

```powershell
macrodiscovery panel NY.GDP.PCAP.CD NET.TRADE.EIGENVECTOR --start 2015 --end 2022
```

```
Panel: 1688 rows x 2 indicators
Entities: 213   Dataset version: 90939a487e2df4e2

Missingness by indicator:
  NET.TRADE.EIGENVECTOR     18.9% missing
  NY.GDP.PCAP.CD             0.2% missing

Complete-case entities: 147 of 213
```

**Read that last line every time.** Requiring complete data on four ordinary monetary indicators over 1990–2023 reduces **214 countries to 1**. Coverage collapse is the single most important constraint on any cross-country result here, and it is invisible unless you look.

## Working in Python

The CLI is a thin wrapper. For anything exploratory, open the store directly.

```python
import warnings; warnings.simplefilter("ignore")
from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.registry.indicators import IndicatorRegistry

store = ObservationStore("data/store")
registry = IndicatorRegistry.load("data/registry/indicators.json")

# Find something to look at
for ind in registry.by_layer(Layer.ENVIRONMENT, searchable_only=True)[:10]:
    print(f"{ind.id:28} {ind.unit}  {ind.label}")

# Raw observations, provenance intact
obs = store.observations(indicators=["NY.GDP.MKTP.CD"], entities=["BRA"], start=2015, end=2016)
for o in obs:
    print(f"{o.entity} {o.period} = {o.value:,.0f} [{o.unit}]")
    print(f"   released {o.released_at}, from {o.provenance.raw_cache_ref[:40]}")
```

A `DataFrame` when you want one:

```python
df = store.read(["NY.GDP.PCAP.CD", "SP.DYN.LE00.IN"], start=2000, end=2020)
df.pivot_table(index=["entity", "year"], columns="indicator", values="value")
```

### Point-in-time queries

This is the one that matters for anything predictive.

```python
from datetime import date

# What a forecaster could actually see on that date
panel = store.as_of_panel(["FRED.GDPC1"], as_of=date(2024, 5, 1))
```

Real GDP for Q1 2024 was published **five times**, spanning 1.4%:

| Released | Value |
| --- | ---: |
| 2024-04-25 | 22,768.9 |
| 2024-05-30 | 22,749.8 |
| 2024-06-27 | 22,758.8 |
| 2024-09-26 | 23,053.5 |
| 2025-09-25 | 23,082.1 |

`as_of_panel` returns the latest value published by your date, and **excludes observations with no known release date** rather than assuming they were available. Assuming availability is the optimistic error that produces flattering backtests.

## The trade network

```python
from macrodiscovery.graph.relations import RelationStore

rel = RelationStore("data/relations")
adj = rel.adjacency("trades_with", 2022)          # source x target matrix
flows = adj.stack().sort_values(ascending=False)
print(flows.head(5))     # CHN->USA 582.8bn, CAN->USA 458.8bn, ...

print(adj.sum(axis=1).nlargest(5) / 1e9)          # total exports, USD bn
```

`reconcile` is explicit and has no hidden default:

```python
rel.adjacency("trades_with", 2022, reconcile="max")   # "reporter" | "max" | "mean"
```

Bilateral trade is asymmetric — A's reported exports to B rarely match B's reported imports. Both sides are stored with `reported_by`, and the gap is itself informative (it tracks smuggling, transfer pricing, statistical capacity). Currently only exports were ingested, so every edge has one reporting side; `rel.reporting_discrepancy(...)` returns empty until you run `ingest-trade --both-directions`.

## Network position as a variable

```powershell
macrodiscovery network --start 2015 --end 2022        # dry run
macrodiscovery network --start 2015 --end 2022 --write
```

This computes ten metrics per country-year and writes them back as `NET.TRADE.*` indicators — they then behave like any other variable.

| Indicator | Means |
| --- | --- |
| `NET.TRADE.EIGENVECTOR` | Trading heavily with countries that themselves trade heavily |
| `NET.TRADE.BETWEENNESS` | Lying on paths between others; intermediaries and transhipment |
| `NET.TRADE.PAGERANK` | Importance weighted by partners' importance |
| `NET.TRADE.EXPORT_CONCENTRATION` | Herfindahl over destinations; the exposure a shock travels through |
| `NET.TRADE.IMPORT_CONCENTRATION` | Supply dependence on few origins |
| `NET.TRADE.OUT_STRENGTH` / `IN_STRENGTH` | Total exports / imports |
| `NET.TRADE.OUT_DEGREE` / `IN_DEGREE` | Number of partners; reach, not volume |
| `NET.TRADE.CLUSTERING` | Whether your partners trade with each other |
| `NET.TRADE.COMMUNITY` | Trade bloc. A **label**, not a magnitude — community 3 is not greater than 1 |

Two caveats the code enforces so you don't have to remember them:

- **Eigenvector centrality is NaN for 45 countries.** They have no outgoing edges (never ingested as reporters), so the eigenvector isn't unique. NaN is honest; zero would rank an unmeasured country alongside a genuinely peripheral one.
- **Network metrics cannot predict trade flows.** `OUT_STRENGTH` *is* total exports, so "trade centrality explains export value" restates its own construction. The identity filter blocks it automatically.

## Discovery: the full loop

A worked, runnable version lives at [`examples/quickstart.py`](../examples/quickstart.py):

```powershell
.venv\Scripts\python.exe examples\quickstart.py
```

The five steps:

```python
from macrodiscovery.graph.slice import build_slice
from macrodiscovery.modules.base import CandidateRelationship, RunContext, Transform
from macrodiscovery.modules.symbolic import EngineConfig, HypothesisEngine
from macrodiscovery.validation.gauntlet import promote, refutation_for, run_gauntlet
from macrodiscovery.types import IndicatorId

# 1. cut a slice (curated indicators only)
sl = build_slice(store, registry,
                 ["EN.GHG.CO2.PC.CE.AR5", "EG.USE.PCAP.KG.OE", "NY.GDP.PCAP.CD"],
                 start=2015, end=2022, min_coverage=0.7)

# 2. search functional forms
engine = HypothesisEngine(EngineConfig(
    target=IndicatorId("EN.GHG.CO2.PC.CE.AR5"),
    candidates=(IndicatorId("EG.USE.PCAP.KG.OE"), IndicatorId("NY.GDP.PCAP.CD")),
    backend="exhaustive",              # "pysr" once installed
    transform=Transform.LEVELS,        # or DIFFERENCE, LOG, WITHIN
))
result = engine.run(sl, RunContext(seed=0))

# 3. read it in prose
best = max(result.evidence, key=lambda e: e.detail["r2_in_sample"])
print(engine.explain(best))

# 4. falsify it
cand = CandidateRelationship(best.claim, best.subject, (best,), best.scope,
                             result.searched_alternatives)
record = run_gauntlet(cand, sl, permutations=200)
print(record.summary())

# 5. promote, or don't
hyp = promote(cand, record, refutation_for(best))
```

### What that actually produces

The example finds CO₂ per capita ≈ √(energy per capita), R²=0.79, and then **refuses to promote it**:

```
GAUNTLET: 4 passed, 1 failed, 7 attempted
  permutation      passed  0.7914  vs search-adjusted null -0.631 (144 searched)
  out_of_country   passed  0.6674  worst held-out block across 4 blocks
  out_of_time      passed  0.7856  R2 on 2020+ (vs 0.794 before)
  benchmark        FAILED  0.7914  vs best baseline random_walk=0.992
  bootstrap        passed  0.7260  5th-percentile over 50 entity resamples

NOT PROMOTED: does not beat the best simple baseline (0.992 vs 0.791)
```

**This is the system working, not failing.** The relationship is real and survives permutation, both holdouts, and bootstrap — but CO₂ per capita barely changes year to year, so last year's value explains 99.2%. A relationship that adds nothing over a random walk hasn't earned attention.

Expect most candidates to die here. That is the design.

### Reading a gauntlet record

There is deliberately **no aggregate score** — one number would be gamed by the cheapest test to pass and would hide the failure *pattern*, which is the informative part:

| Pattern | Diagnosis |
| --- | --- |
| Fails permutation | **Fatal.** Indistinguishable from noise given the search size |
| Fails both holdouts | **Fatal.** Describes its sample, not economies |
| Loses to a baseline | **Fatal.** Hasn't earned attention |
| Fails out-of-time only | Likely a structural break — a lead, not a refutation |
| Fails out-of-country only | Conditional on something country-specific; that condition may be the finding |

`record.diagnosis()` says which.

## Things that will bite you

**Only curated indicators enter search.** 1,065 of 29,577. An indicator without a verified unit cannot be dimensionally checked, and admitting it would disable the filter exactly where it's trusted. `build_slice(..., curated_only=False)` overrides this — know why before you do.

**`min_coverage` silently shapes your result.** Requiring complete data selects rich, well-measured countries. `slice_.dropped` records what went; `slice_.caveats()` propagates it into evidence.

**In-sample R² is a screening statistic.** It never appears as a headline. Evidence comes from the gauntlet.

**The exhaustive backend is a toy.** It enumerates single variables, ratios, products and one unary layer — 51 candidates on the quickstart slice. It cannot find anything it was not told to look for.

Three backends, in order of search quality:

| Backend | Install | Notes |
| --- | --- | --- |
| `exhaustive` | none | Enumeration. Fast, deterministic, and the tests' reference |
| `gplearn` | `pip install -e ".[gplearn]"` | Genetic programming, pure Python. ~945 candidates on the same slice |
| `pysr` | `pip install -e ".[pysr]"` | Best search; pulls in a Julia toolchain |

`backend="auto"` picks the best installed. Search size is not cosmetic — it propagates into `searched_alternatives` and raises the permutation-test bar, because a relationship chosen from a thousand candidates is a different epistemic object from one chosen from fifty.

One caveat specific to gplearn: its division is *protected*, returning 1.0 where the denominator is near zero rather than NaN. A candidate dividing by something vanishing therefore scores as though it did not, which makes the dimensional filter and the gauntlet matter more for this backend than for the exhaustive one.

**Levels vs differences changes the claim.** Most macro series trend, and two trending series correlate regardless of any relationship. A result on levels and the same result on growth rates are different statements; the transform is recorded in the evidence.

## Rebuilding the data

On a fresh clone `data/` is empty. Full rebuild, in order:

```powershell
macrodiscovery curate                      # indicator registry from the WDI catalog
macrodiscovery ingest --via-csv --resume   # World Bank (~1,000 indicators; hours, throttled)
macrodiscovery ingest-bulk                 # OWID, Ember, Penn World Table (minutes)
macrodiscovery ingest-fred                 # FRED with vintages (needs a key)
macrodiscovery ingest-trade --start 2015 --end 2022 --resume   # Comtrade (hours)
macrodiscovery network --start 2015 --end 2022 --write
macrodiscovery validate --write
```

Every long step is resumable and cache-backed, so an interruption costs nothing and a re-run costs nothing for work already done.

## Where to look in the code

| Path | What lives there |
| --- | --- |
| `types.py` | `Observation`, `Relation`, `Indicator`, `Provenance` — the vocabulary |
| `graph/store.py` | Observation storage, panels, point-in-time queries |
| `graph/relations.py` | Edges, adjacency matrices, reporting discrepancies |
| `graph/slice.py` | Store → `GraphSlice`, the boundary modules see |
| `modules/base.py` | The `AnalyticalModule` contract every analysis implements |
| `modules/symbolic/` | Hypothesis engine: expression trees, backends, filters |
| `modules/network/` | Network metrics and the derived-indicator write-back |
| `validation/gauntlet.py` | The seven falsification tests |
| `registry/` | Indicator and entity registries, curation, validation |

Specs in [`docs/specs/`](specs/) explain *why* each is shaped the way it is; [`docs/adr/`](adr/) records what was chosen and what was rejected.

## Not built yet

Causal discovery, Bayesian modelling, agent-based simulation, time-series and structural breaks, literature retrieval, and orchestration. The module contract was designed against all of them, and network analysis was its second implementation — it read the relation store rather than a panel and wrote graph content back, without reshaping the interface.

Two gaps you'll notice while using it:

- **`alternative_source` and `expert_review` are always `SKIPPED`.** The first needs the concept layer (linking WDI/OWID/Ember CO₂ as one concept); the second needs a researcher. They're recorded rather than omitted, so an absent test never reads as a passed one.
- **Structural-break detection doesn't exist**, so a candidate failing out-of-time can only be flagged, not diagnosed.
