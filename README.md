# MacroDiscovery

An open research framework for computational macroeconomics. Its goal is to augment economic theory with modern computational tools.

Many macroeconomic models are constrained by mathematical tractability and data availability. Global datasets, symbolic regression, and network science make it possible to explore new hypotheses systematically while remaining grounded in scientific validation.

MacroDiscovery generates **candidate relationships worthy of theoretical and empirical investigation**. It does not claim to discover immutable economic laws.

## Two modes

**Exploratory** - no question needed. `macrodiscovery discover` selects targets from the data itself by coverage, assembles a cross-layer candidate pool for each, searches functional forms, and puts every candidate through the validation framework - reporting survivors, near misses, and refutations with full provenance and search-size context. Runs unattended. Its first result was instructive: on annual levels, nothing beats persistence plus one linear variable by a meaningful margin, and the framework says so rather than promoting fourth-decimal improvements.

**Question-driven** - the longer-term goal. A researcher asks *"Why has productivity growth slowed since 2005?"*, and the platform tests the premise (was there a 2005 break, and where?), builds the country/sector network, runs symbolic regression and causal discovery, finds structural breaks, searches the literature, then generates **competing hypotheses** and ranks them on predictive ability, robustness, theoretical plausibility, and novelty.

The second is the first with a scope filter, a premise test, and a synthesis stage on top - not a rewrite. The output in both cases is ranked candidates for a researcher to judge, never an answer. See [`docs/specs/research-orchestration.md`](docs/specs/research-orchestration.md).

## Build order: computation first, language last

Phase 1 is **all the data** - a wide sweep across all ten domain layers from free sources, including bilateral trade and financial flows so the graph has real edges from the start. Then the hypothesis engine and validation framework, network analysis, the remaining modules, and orchestration.

An LLM layer comes **last, and is optional** ([ADR-0007](docs/adr/0007-computation-before-language.md)). Every number, ranking, and validation result is computed without one. The language layer makes output readable and questions easier to pose; it produces no finding. Removing it must leave a fully functional platform - that is the test of whether the ordering held. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Research philosophy

- Interpretability over black-box prediction.
- Mechanistic hypotheses over curve fitting.
- Reproducibility and complete data provenance.
- Falsifiability and robustness.
- Human-in-the-loop scientific reasoning.

These are not slogans; each has a concrete enforcement point in the design. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for where each principle is enforced in code.

## Status

**Phases 1–4 working.** Data acquisition, the hypothesis engine, the validation framework, network analysis, structural breaks, and unattended exploratory sweeps.

**6.2 million observations** across 1,076 indicators and 219 countries (1750–2026), plus **667,643 relations across eight edge kinds**: bilateral trade with both reporting sides (399,442 edges, 2015–2022), migrant stocks by origin and destination (1990–2024), remittance corridors, geographic and institutional ties (distance, contiguity, common language, colonial history), and dated memberships (EU, euro area, OPEC, OECD, WTO). See [`dataset/CONTENTS.md`](dataset/CONTENTS.md). The data files are not committed (large, and the redistribution decision is open); the commands below reproduce them.

Three of eight analytical modules are built: **symbolic regression** (exhaustive, gplearn, and PySR backends; dimensional and identity filtering; per-variable transforms and lags), **network analysis** (trade-network position and trade-weighted partner conditions, written back as ordinary indicators), and **structural breaks** (change-point detection with cross-country synchrony). Cross-source concept links let the validation framework swap in an independent measurement of the same quantity and demand the relationship survive. Every candidate faces the falsification framework before it can be called a hypothesis, and the benchmark test requires a margin - a candidate must explain meaningfully more than persistence and simple baselines already do. 279 tests.

Still specified but not built: causal discovery, Bayesian modelling, agent-based simulation ([spec drafted](docs/specs/agent-based-modeling.md) - mechanism evidence on the observed graph, never forecasts), literature retrieval, and question-driven orchestration.

### Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell; use .venv/bin/activate on Unix
pip install -e ".[dev]"
pytest                            # 279 tests
```

VS Code picks up `.venv` from the committed `.vscode/settings.json`, and activates it in new terminals. Reload the window after a fresh clone. See [`docs/MANUAL.md`](docs/MANUAL.md#vs-code) if a terminal comes up unactivated.

### Use

```powershell
macrodiscovery curate                    # build the indicator registry
macrodiscovery ingest --via-csv --resume # World Bank, resumable
macrodiscovery ingest-bulk               # OWID, Ember, Penn World Table
macrodiscovery ingest-fred               # FRED, with real vintages (needs a key)
macrodiscovery ingest-trade --start 2015 --end 2022 --both-directions --resume  # Comtrade edges
macrodiscovery memberships               # curated EU/euro-area/OPEC/OECD member-years
macrodiscovery ingest-gravity            # CEPII distance, contiguity, language, WTO
macrodiscovery ingest-bilateral          # remittances and migrant stocks
macrodiscovery network --start 2015 --end 2022 --write        # network position
macrodiscovery spatial --write           # trade-weighted partner indicators
macrodiscovery validate --write          # check metadata against the data
macrodiscovery discover --write-report   # unattended exploratory sweep
macrodiscovery status                    # what is stored
macrodiscovery export                    # write redistributable products
```

Then [`examples/quickstart.py`](examples/quickstart.py) runs discovery through validation end to end.

FRED needs a free key from [fredaccount.stlouisfed.org/apikeys](https://fredaccount.stlouisfed.org/apikeys). Put it in `data/.env` as `FRED_API_KEY=...` - that path is gitignored, and the key is stripped from cache metadata so it never lands on disk.

| Document | Purpose |
| --- | --- |
| [`docs/MANUAL.md`](docs/MANUAL.md) | **Start here to use it** - commands, recipes, and what will bite you |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System shape, layers, data flow, package layout |
| [`docs/specs/data-model.md`](docs/specs/data-model.md) | Observation records, provenance, indicator registry, panel schema |
| [`docs/specs/knowledge-graph.md`](docs/specs/knowledge-graph.md) | Temporal knowledge graph: node/edge types, storage, queries |
| [`docs/specs/module-contract.md`](docs/specs/module-contract.md) | The `AnalyticalModule` interface every analysis plugs into |
| [`docs/specs/hypothesis-engine.md`](docs/specs/hypothesis-engine.md) | Symbolic regression: the first module, and its pluggable backends |
| [`docs/specs/validation.md`](docs/specs/validation.md) | The falsification framework every hypothesis must survive |
| [`docs/specs/data-sources.md`](docs/specs/data-sources.md) | World Bank WDI, FRED, and OWID connectors |
| [`docs/specs/research-orchestration.md`](docs/specs/research-orchestration.md) | Exploratory sweeps, and the question-driven "AI scientist" target |
| [`docs/specs/agent-based-modeling.md`](docs/specs/agent-based-modeling.md) | Draft: agent-based models as mechanism evidence on the observed graph |
| [`docs/specs/market-data.md`](docs/specs/market-data.md) | Daily OHLCVT: instruments as entities, frequency alignment |
| [`docs/specs/world-model.md`](docs/specs/world-model.md) | The long-horizon target: a temporal representation of the global economy |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phased plan from thin slice to full framework |
| [`docs/adr/`](docs/adr/) | Architecture decision records - what was chosen and why |

## Reading order

New to the project? Read in this order:

1. This README - what the project is for.
2. `docs/ARCHITECTURE.md` - how the pieces fit.
3. `docs/specs/module-contract.md` - the central abstraction; everything else is either a producer or a consumer of it.
4. Whichever spec covers the part you're working on.

## Scope discipline

Two major types of failures would make this project worthless, and the design guards against both:

**Producing confident nonsense.** With thousands of indicators and a search over functional forms, spurious relationships are not a risk - they are a certainty. Every candidate relationship passes through the validation framework in `docs/specs/validation.md` before it is ever called a hypothesis, and results carry the multiple-comparisons context needed to interpret them.

**Producing unfalsifiable claims.** A hypothesis that cannot fail a test is not a scientific output. Every hypothesis records, at the moment it is proposed, what evidence would refute it.

## Licence

**Code: [MIT](LICENSE).** Use it, modify it, sell it, embed it in closed-source work - just keep the copyright notice.

**Data: CC BY 4.0, and not ours to relicense.** Everything under [`dataset/`](dataset/CONTENTS.md) is derived from third-party sources, so attribution is owed to *them*, not to this project. Each source and its required attribution is recorded in `dataset/datapackage.json`.

The two are separate on purpose. A licence gate in `macrodiscovery.sources.licenses` records the review status of every source and refuses to export anything not reviewed as redistributable - so FRED, UN Comtrade, and IHME can be fetched and analysed locally but never reach `dataset/`. See [ADR-0008](docs/adr/0008-publishing-data-products.md).
