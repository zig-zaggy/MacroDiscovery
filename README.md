# MacroDiscovery

An open research framework for computational macroeconomics. Its goal is not to replace economic theory, but to augment it with modern computational tools.

Many macroeconomic models are constrained by mathematical tractability and data availability. Global datasets, symbolic regression, network science, and AI orchestration make it possible to explore new hypotheses systematically while remaining grounded in scientific validation.

MacroDiscovery generates **candidate relationships worthy of theoretical and empirical investigation**. It does not claim to discover immutable economic laws.

## Two modes

**Exploratory** — no question needed. Sweep a scoped slice of the graph, search for relationships, put every candidate through the validation gauntlet, and report what survives with its full provenance and search-size context. Runs unattended, and is useful on its own.

**Question-driven** — the longer-term goal. A researcher asks *"Why has productivity growth slowed since 2005?"*, and the platform tests the premise (was there a 2005 break, and where?), builds the country/sector network, runs symbolic regression and causal discovery, finds structural breaks, searches the literature, then generates **competing hypotheses** and ranks them on predictive ability, robustness, theoretical plausibility, and novelty.

The second is the first with a scope filter, a premise test, and a synthesis stage on top — not a rewrite. The output in both cases is ranked candidates for a researcher to judge, never an answer. See [`docs/specs/research-orchestration.md`](docs/specs/research-orchestration.md).

## Build order: computation first, language last

Phase 1 is **all the data** — a wide sweep across all ten domain layers from free sources, including bilateral trade and financial flows so the graph has real edges from the start. Then the hypothesis engine and validation gauntlet, network analysis, the remaining modules, and orchestration.

An LLM layer comes **last, and is optional** ([ADR-0007](docs/adr/0007-computation-before-language.md)). Every number, ranking, and validation result is computed without one. The language layer makes output readable and questions easier to pose; it produces no finding. Removing it must leave a fully functional platform — that is the test of whether the ordering held. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Research philosophy

- Interpretability over black-box prediction.
- Mechanistic hypotheses over curve fitting.
- Reproducibility and complete data provenance.
- Falsifiability and robustness.
- Human-in-the-loop scientific reasoning.

These are not slogans; each has a concrete enforcement point in the design. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for where each principle is enforced in code.

## Status

**Phases 1–3 working.** Data acquisition, the hypothesis engine, the validation gauntlet, and network analysis.

**6.2 million observations** across 1,074 indicators and 219 countries (1750–2026), plus **181,649 bilateral trade relations** across 209 countries (2015–2022), from seven free sources — see [`dataset/CONTENTS.md`](dataset/CONTENTS.md). The data files are not committed (large, and the redistribution decision is open); the commands below reproduce them.

Two of eight analytical modules are built: **symbolic regression** (pluggable backends, dimensional and identity filtering) and **network analysis** (ten trade-network metrics written back as ordinary indicators). Every candidate faces the falsification gauntlet before it can be called a hypothesis. 221 tests.

Still specified but not built: causal discovery, Bayesian modelling, agent-based simulation, time-series and structural breaks, literature retrieval, and orchestration.

### Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell; use .venv/bin/activate on Unix
pip install -e ".[dev]"
pytest                            # 221 tests
```

VS Code picks up `.venv` from the committed `.vscode/settings.json`, and activates it in new terminals. Reload the window after a fresh clone. See [`docs/MANUAL.md`](docs/MANUAL.md#vs-code) if a terminal comes up unactivated.

### Use

```powershell
macrodiscovery curate                    # build the indicator registry
macrodiscovery ingest --via-csv --resume # World Bank, resumable
macrodiscovery ingest-bulk               # OWID, Ember, Penn World Table
macrodiscovery ingest-fred               # FRED, with real vintages (needs a key)
macrodiscovery ingest-trade --start 2015 --end 2022 --resume  # Comtrade edges
macrodiscovery network --start 2015 --end 2022 --write        # network position
macrodiscovery status                    # what is stored
macrodiscovery eda --severity high       # data-quality problems
macrodiscovery export                    # write redistributable products
```

Then [`examples/quickstart.py`](examples/quickstart.py) runs discovery through validation end to end.

FRED needs a free key from [fredaccount.stlouisfed.org/apikeys](https://fredaccount.stlouisfed.org/apikeys). Put it in `data/.env` as `FRED_API_KEY=...` — that path is gitignored, and the key is stripped from cache metadata so it never lands on disk.

| Document | Purpose |
| --- | --- |
| [`docs/MANUAL.md`](docs/MANUAL.md) | **Start here to use it** — commands, recipes, and what will bite you |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System shape, layers, data flow, package layout |
| [`docs/specs/data-model.md`](docs/specs/data-model.md) | Observation records, provenance, indicator registry, panel schema |
| [`docs/specs/knowledge-graph.md`](docs/specs/knowledge-graph.md) | Temporal knowledge graph: node/edge types, storage, queries |
| [`docs/specs/module-contract.md`](docs/specs/module-contract.md) | The `AnalyticalModule` interface every analysis plugs into |
| [`docs/specs/hypothesis-engine.md`](docs/specs/hypothesis-engine.md) | Symbolic regression: the first module, and its pluggable backends |
| [`docs/specs/validation.md`](docs/specs/validation.md) | The falsification gauntlet every hypothesis must survive |
| [`docs/specs/data-sources.md`](docs/specs/data-sources.md) | World Bank WDI, FRED, and OWID connectors |
| [`docs/specs/research-orchestration.md`](docs/specs/research-orchestration.md) | Exploratory sweeps, and the question-driven "AI scientist" target |
| [`docs/specs/market-data.md`](docs/specs/market-data.md) | Daily OHLCVT: instruments as entities, frequency alignment |
| [`docs/specs/world-model.md`](docs/specs/world-model.md) | The long-horizon target: a temporal representation of the global economy |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phased plan from thin slice to full framework |
| [`docs/adr/`](docs/adr/) | Architecture decision records — what was chosen and why |

## Reading order

New to the project? Read in this order:

1. This README — what the project is for.
2. `docs/ARCHITECTURE.md` — how the pieces fit.
3. `docs/specs/module-contract.md` — the central abstraction; everything else is either a producer or a consumer of it.
4. Whichever spec covers the part you're working on.

## Scope discipline

Two failure modes would make this project worthless, and the design guards against both:

**Producing confident nonsense.** With thousands of indicators and a search over functional forms, spurious relationships are not a risk — they are a certainty. Every candidate relationship passes through the validation gauntlet in `docs/specs/validation.md` before it is ever called a hypothesis, and results carry the multiple-comparisons context needed to interpret them.

**Producing unfalsifiable claims.** A hypothesis that cannot fail a test is not a scientific output. Every hypothesis records, at the moment it is proposed, what evidence would refute it.

## Licence

**Code: [MIT](LICENSE).** Use it, modify it, sell it, embed it in closed-source work — just keep the copyright notice.

**Data: CC BY 4.0, and not ours to relicense.** Everything under [`dataset/`](dataset/CONTENTS.md) is derived from third-party sources, so attribution is owed to *them*, not to this project. Each source and its required attribution is recorded in `dataset/datapackage.json`.

The two are separate on purpose. A licence gate in `macrodiscovery.sources.licenses` records the review status of every source and refuses to export anything not reviewed as redistributable — so FRED, UN Comtrade, and IHME can be fetched and analysed locally but never reach `dataset/`. See [ADR-0008](docs/adr/0008-publishing-data-products.md).
