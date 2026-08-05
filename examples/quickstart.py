"""A worked example: from the store to a validated candidate.

Run it with:

    .venv/Scripts/python.exe examples/quickstart.py

Everything here is the same machinery the CLI uses, just spelled out so you can
change one step at a time.
"""

from __future__ import annotations

import warnings

warnings.simplefilter("ignore")

from macrodiscovery.graph.slice import build_slice
from macrodiscovery.graph.store import ObservationStore
from macrodiscovery.modules.base import CandidateRelationship, RunContext, Transform
from macrodiscovery.modules.symbolic import EngineConfig, HypothesisEngine
from macrodiscovery.registry.indicators import IndicatorRegistry
from macrodiscovery.types import IndicatorId
from macrodiscovery.validation.gauntlet import promote, refutation_for, run_gauntlet

# --- 1. open the store -------------------------------------------------
store = ObservationStore("data/store")
registry = IndicatorRegistry.load("data/registry/indicators.json")
print(f"store: {len(store.indicators())} indicators, "
      f"{len(registry.searchable())} searchable")

# --- 2. cut a slice ----------------------------------------------------
# Only curated indicators are admitted: one without a verified unit cannot be
# dimensionally checked, and admitting it would disable the filter exactly
# where it is trusted.
TARGET = "EN.GHG.CO2.PC.CE.AR5"          # CO2 emissions per capita
CANDIDATES = [
    "EG.USE.PCAP.KG.OE",                  # Energy use per capita
    "NY.GDP.PCAP.CD",                     # GDP per capita
    "EG.FEC.RNEW.ZS",                     # Renewable share of energy
    "NET.TRADE.EIGENVECTOR",              # Trade-network centrality (derived)
]

slice_ = build_slice(
    store, registry, [TARGET, *CANDIDATES],
    start=2015, end=2022,
    min_coverage=0.7,   # drop entities missing more than 30% of these columns
)
print(f"\nslice: {slice_.n_entities} entities x {slice_.n_periods} years, "
      f"{len(slice_.panel)} rows")
for caveat in slice_.caveats():
    print(f"  caveat: {caveat}")

# --- 3. search for a functional form -----------------------------------
# Two filters run BEFORE fit is considered: dimensional coherence (a currency
# cannot be added to a percentage) and definitional identity (a variable
# cannot predict something it is computed from).
engine = HypothesisEngine(EngineConfig(
    target=IndicatorId(TARGET),
    candidates=tuple(IndicatorId(c) for c in CANDIDATES),
    backend="exhaustive",       # swap for "pysr" once installed
    transform=Transform.LEVELS,
))
result = engine.run(slice_, RunContext(seed=0))
print(f"\n{result.summary()}")
for note in result.notes:
    print(f"  note: {note}")

if not result.evidence:
    print("\nNo candidate survived the filters. That is a result, not a failure.")
    raise SystemExit(0)

for ev in result.evidence:
    print(f"  R2={ev.detail['r2_in_sample']:.3f} "
          f"complexity={ev.detail['complexity']}  {ev.detail['expression']}")

# --- 4. read the best candidate in prose -------------------------------
best = max(result.evidence, key=lambda e: e.detail["r2_in_sample"])
print("\n" + "=" * 70)
print(engine.explain(best))
print("=" * 70)

# --- 5. put it through the gauntlet ------------------------------------
# In-sample fit is a screening statistic. Evidence comes from surviving
# attempts at falsification.
candidate = CandidateRelationship(
    statement=best.claim,
    subject=best.subject,
    evidence=(best,),
    scope=best.scope,
    searched_alternatives=result.searched_alternatives,
)
record = run_gauntlet(candidate, slice_, permutations=200)

print(f"\nGAUNTLET: {record.summary()}")
for test in record.results.values():
    print(f"  {test}")

hypothesis = promote(candidate, record, refutation_for(best))
if hypothesis:
    print(f"\nPROMOTED. Refuted if: {hypothesis.refutation_condition[:120]}...")
else:
    print(f"\nNOT PROMOTED: {record.fatal_failure}")
    print("The gauntlet is not advisory. A candidate that fails it is not a finding.")
