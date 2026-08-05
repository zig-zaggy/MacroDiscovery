# User manual

How to actually use what's built. This grows as analytical modules land — right now it covers the data layer, the hypothesis engine, the validation gauntlet, network analysis, structural breaks, per-bloc fits, and the bilateral graph (trade, migration, remittances, gravity, memberships).

Everything here is tested against the real store. Where a command's output is shown, that is what it printed.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell; .venv/bin/activate on Unix
pip install -e ".[dev]"
pytest                            # 256 tests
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
| Observations | 6.2M across 1,076 indicators, 219 entities, 1750–2026 |
| Relations | 667,643 edges across 8 kinds: 399K trade flows (both reporting sides, 2015–2022), 197K migrant stocks (1990–2024), remittances, distance/contiguity/language/colonial ties, memberships |
| Searchable | 1,067 indicators that are curated, have data, **and** carry a verified unit |
| Sources | World Bank, FRED, OWID (energy + CO₂), Penn World Table, Ember, Comtrade, UN DESA, KNOMAD, CEPII Gravity |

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

Bilateral trade is asymmetric — A's reported exports to B rarely match B's reported imports. Both sides are stored with `reported_by`, and the gap is itself informative (it tracks smuggling, transfer pricing, statistical capacity). With both directions ingested (`ingest-trade --both-directions`), `rel.reporting_discrepancy("trades_with", 2022)` ranks the pairs whose two accounts disagree most.

## The rest of the graph

Trade is one of eight edge kinds. The others:

```python
rel.read(["migrates_to"])      # UN DESA migrant stocks by origin->destination, 1990-2024
rel.read(["remits_to"])        # KNOMAD bilateral remittances, USD millions
rel.read(["distance"])         # CEPII great-circle km (stored once, at year 2020)
rel.read(["adjacent_to"])      # shared borders
rel.read(["shares_language"])  # common official language
rel.read(["colonial_tie"])     # past colonial relationship
rel.read(["member_of"])        # EU / euro area / OPEC / OECD (curated) + WTO (from CEPII)
```

Direction conventions that matter: `migrates_to` points from country of birth to country of residence and holds **stocks**, not flows; `remits_to` points from the sending country to the receiving one; membership rows exist per member-year, so `members_of(rel, "EUU", 2015)` returns the 28-member EU and the same call for 2021 returns 27.

```python
from macrodiscovery.registry.memberships import members_of
members_of(rel, "WTO", 2001)   # pre-China accession
```

Gravity edges are the controls a bilateral analysis needs — without distance and contiguity in the model, a trade-network finding is usually geography wearing a disguise.

## Spatial lags: your partners' economies as your variable

```powershell
macrodiscovery spatial --write
```

This derives `NET.TRADE.PARTNER_GROWTH` (export-weighted average of partner countries' GDP growth — demand conditions in the markets you sell into) and `NET.TRADE.PARTNER_GDPPC` (partner income level). They behave like any other indicator, and they earn their keep: partner growth alone explains ~25% of cross-country GDP-growth variance 2015–2022, and Australia's China-heavy export basket visibly cushions its 2020 dip.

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

- **A metric that cannot be computed is NaN, never zero.** With both trade directions ingested, all 209 countries now sit in the strongly-connected component and eigenvector centrality covers everyone — but on a partial graph (or a future edge kind) the rule stands: NaN is honest; zero would rank an unmeasured country alongside a genuinely peripheral one.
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

### Per-variable transforms and lags

The transform doesn't have to be all-or-nothing, and the search can include a series' own history:

```python
engine = HypothesisEngine(EngineConfig(
    target=IndicatorId("NY.GDP.MKTP.KD.ZG"),
    candidates=(IndicatorId("NET.TRADE.PARTNER_GROWTH"), IndicatorId("FP.CPI.TOTL.ZG")),
    variable_transforms={"FP.CPI.TOTL.ZG": Transform.DIFFERENCE},  # this one only
    lags={"NY.GDP.MKTP.KD.ZG": (1,)},   # target lag = an honest AR term
))
```

Lag columns appear as `<indicator>.L1` in expressions and are labelled "(lag 1)" in `explain()`. Lagging the target is the honest way to ask *"does X add anything beyond the series' own history?"* — and the gauntlet reconstructs exactly this frame from the recorded evidence, so a candidate fitted on growth rates is never scored against levels.

### The alternative-source test

If the concept registry knows a second, independent measurement of a variable (WB ↔ OWID CO₂, WB ↔ PWT GDP), the gauntlet can swap it in and demand the fit survive:

```python
from macrodiscovery.registry.concepts import swap_map

swaps = swap_map((TARGET, *CANDIDATES))          # variable -> alternative indicator
sl = build_slice(store, registry, [TARGET, *CANDIDATES, *swaps.values()],
                 start=2015, end=2022, min_coverage=0.5)
record = run_gauntlet(cand, sl, alternatives=swaps)
```

A relationship that only holds in one source's measurement is a data-collection artefact, not an economic fact. The bar is relative as well as absolute: a fit that halves when the measurement changes fails even if what remains is positive.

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
| Fails out-of-time only | Likely a structural break — run `macrodiscovery breaks <indicator>` |
| Fails out-of-country only | Conditional on something country-specific — chase it with per-bloc fits |
| Fails alternative_source | A measurement artefact, not an economic relationship |

`record.diagnosis()` says which.

## Structural breaks

```powershell
macrodiscovery breaks NE.TRD.GNFS.ZS NY.GDP.MKTP.KD.ZG --start 1970
```

PELT mean-shift detection per country series, plus a synchrony check across countries. Two evidence kinds come back: `structural_break` (which countries shift, when, by how many sigma) and `common_shock` (years where breaks cluster — those mark world events, not country noise). On real data the largest shifts it finds are recognisably history: Iraq 1997, El Salvador 1979, Georgia and Bosnia 1995, Venezuela 2021.

The caveats are structural: a break *describes* the series, it never explains it; annual data cannot place a break more precisely than the year; and breaks within 4 years of either end of a series are undetectable by construction — an absent break is not evidence of stability.

## Per-bloc fits

When out-of-country says "conditional on something country-specific", this finds the condition:

```python
from macrodiscovery.modules.symbolic.blocs import (
    blocs_from_memberships, blocs_from_registry, fit_per_bloc, heterogeneity_evidence,
)

blocs = blocs_from_registry(entities, "income_group")          # or "region"
blocs = blocs_from_memberships(rel, ["EUU", "OED", "OPC"], 2019)  # graph-defined, time-scoped

fits = fit_per_bloc(tree, sl.panel, target, blocs)
```

The form is held fixed; only the affine coefficients refit per bloc, so the question stays "does ONE relationship hold at different strengths?" rather than mutating mid-answer. First real finding: the CO₂-per-energy slope inside OPEC is 3.5× the OECD's — the fuel-mix difference, made visible.

## Things that will bite you

**Only curated indicators enter search.** 1,065 of 29,577. An indicator without a verified unit cannot be dimensionally checked, and admitting it would disable the filter exactly where it's trusted. `build_slice(..., curated_only=False)` overrides this — know why before you do.

**`min_coverage` silently shapes your result.** Requiring complete data selects rich, well-measured countries. `slice_.dropped` records what went; `slice_.caveats()` propagates it into evidence.

**In-sample R² is a screening statistic.** It never appears as a headline. Evidence comes from the gauntlet.

**The exhaustive backend is a toy.** It enumerates single variables, ratios, products and one unary layer — 51 candidates on the quickstart slice. It cannot find anything it was not told to look for.

Three backends, in order of search quality:

| Backend | Install | Notes |
| --- | --- | --- |
| `exhaustive` | none | Enumeration. Fast, deterministic, and the tests' reference |
| `gplearn` | `pip install -e ".[gplearn]"` | Genetic programming, pure Python. ~1,000 candidates on the quickstart slice |
| `pysr` | `pip install -e ".[pysr]"` | Best search by a wide margin: ~600,000 candidates on the same slice, and it found R²=0.34 where the others plateaued at 0.24. First import downloads and precompiles a Julia toolchain (several minutes, once); after that a search runs in seconds |

On Windows, the Julia bridge needs its DLL directory registered before loading — Python ignores PATH for dependent DLLs — and the backend does this automatically. If `import pysr` ever aborts with `could not load library "libpcre2-8"`, that registration failed; the fix lives in `_register_julia_dlls` in `backends.py`.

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
macrodiscovery ingest-trade --start 2015 --end 2022 --both-directions --resume   # Comtrade (hours)
macrodiscovery memberships                 # curated EU/EMU/OPEC/OECD member-years (seconds)
macrodiscovery ingest-gravity              # CEPII distance/contiguity/language/colony + WTO (206 MB, once)
macrodiscovery ingest-bilateral            # KNOMAD remittances + UN DESA migrant stocks (minutes)
macrodiscovery network --start 2015 --end 2022 --write
macrodiscovery spatial --write             # trade-weighted partner indicators
macrodiscovery validate --write
```

Every long step is resumable and cache-backed, so an interruption costs nothing and a re-run costs nothing for work already done.

## Figures

Seven publication-grade figures, each a standalone script in [`examples/figures/`](../examples/figures/), each with a dark mode:

| Script | Shows |
| --- | --- |
| `pareto_front.py` | The accuracy/complexity front of a search — the simplest adequate form, not the best-fitting one |
| `gauntlet_card.py` | One candidate's validation record as a small multiple |
| `vintage_fan.py` | The same GDP quarter published again and again (revisions, rebasings truncated) |
| `coverage_heatmap.py` | Yearly country coverage per indicator — the coverage collapse made visible |
| `survivor_curve.py` | Attrition through the gauntlet's three fatal tests, from real searches |
| `trade_network.py` | The world trade network: three communities, top flows |
| `residual_scatter.py` | Predicted vs actual CO₂ — the residual structure is where the next variable hides |

```powershell
.venv\Scripts\python.exe examples\figures\build_all.py    # every figure, both modes
.venv\Scripts\python.exe examples\figures\trade_network.py --mode dark   # just one
```

Output lands in `figures/` as SVG (editable — text stays text) and PNG. Edit a script to change one figure; edit `src/macrodiscovery/viz/theme.py` to restyle all of them. The palette is CVD-validated — if you change a categorical colour, re-run `scripts/validate_palette.py` rather than trusting your eye.

## Where to look in the code

| Path | What lives there |
| --- | --- |
| `types.py` | `Observation`, `Relation`, `Indicator`, `Provenance` — the vocabulary |
| `graph/store.py` | Observation storage, panels, point-in-time queries |
| `graph/relations.py` | Edges, adjacency matrices, reporting discrepancies |
| `graph/slice.py` | Store → `GraphSlice`, the boundary modules see |
| `modules/base.py` | The `AnalyticalModule` contract every analysis implements |
| `modules/symbolic/` | Hypothesis engine: expression trees, backends, filters, per-bloc fits |
| `modules/network/` | Network metrics, spatial lags, and the derived-indicator write-back |
| `modules/breaks/` | Structural-break detection (PELT) |
| `validation/gauntlet.py` | The seven falsification tests |
| `registry/` | Indicator, entity, concept, and membership registries; curation; validation |
| `harmonize/` | Source records → canonical observations and relations |

Specs in [`docs/specs/`](specs/) explain *why* each is shaped the way it is; [`docs/adr/`](adr/) records what was chosen and what was rejected.

## Not built yet

Causal discovery, Bayesian modelling, agent-based simulation, literature retrieval, and orchestration. The module contract was designed against all of them; network analysis and structural breaks were its second and third implementations, and neither reshaped the interface.

One gap you'll notice while using it: **`expert_review` is always `SKIPPED`.** It needs a researcher, and it's recorded rather than omitted so an absent test never reads as a passed one. (`alternative_source` runs whenever you pass `alternatives=` built from the concept registry — see above.)
