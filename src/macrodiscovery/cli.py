"""Researcher-facing CLI.

Phase 1 commands: ingest from a source, and inspect what is stored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .graph.store import ObservationStore
from .harmonize.worldbank import WorldBankHarmonizer, entities_from_worldbank
from .registry.entities import EntityRegistry
from .registry.indicators import IndicatorRegistry
from .sources.cache import RawCache
from .sources.worldbank import WorldBankSource
from .types import Layer

DEFAULT_DATA = Path("data")


def _paths(root: Path) -> tuple[RawCache, ObservationStore, Path]:
    return RawCache(root / "cache"), ObservationStore(root / "store"), root / "registry"


def cmd_ingest(args: argparse.Namespace) -> int:
    root = Path(args.data)
    cache, store, reg_dir = _paths(root)
    source = WorldBankSource(cache, offline=args.offline)

    indicators = IndicatorRegistry.seeded()
    if args.indicators:
        wanted = args.indicators
    elif args.layer:
        layer = Layer[args.layer.upper()]
        wanted = [i.id for i in indicators.by_layer(layer, searchable_only=True)]
    else:
        wanted = [i.id for i in indicators.searchable()]

    print(f"Resolving entities from {source.id} ...")
    wb_entities = source.entities()
    entities = EntityRegistry.with_historical(entities_from_worldbank(wb_entities))
    reg_dir.mkdir(parents=True, exist_ok=True)
    entities.save(reg_dir / "entities.json")
    indicators.save(reg_dir / "indicators.json")
    n_agg = len(entities.aggregates())
    print(f"  {len(entities.countries())} countries, {n_agg} aggregates (excluded by default)")

    print(f"\nIngesting {len(wanted)} indicators ...")
    total = 0
    for n, ind in enumerate(wanted, 1):
        harmonizer = WorldBankHarmonizer(entities, indicators)
        obs = list(harmonizer.harmonize(source.series(ind, start=args.start, end=args.end)))
        if obs:
            store.write(obs)
        total += len(obs)
        print(f"  [{n}/{len(wanted)}] {ind}: {harmonizer.stats.summary()}")

    print(f"\n{total} observations stored. Dataset version: {store.dataset_version()}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    root = Path(args.data)
    cache, store, reg_dir = _paths(root)
    stats = store.stats()
    if not stats["observations"]:
        print(f"No observations in {root / 'store'}. Run `macrodiscovery ingest` first.")
        return 1

    print("Store")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\nRaw cache")
    for src, n in cache.stats().items():
        print(f"  {src}: {n} cached responses")

    reg_path = reg_dir / "indicators.json"
    if reg_path.exists():
        indicators = IndicatorRegistry.load(reg_path)
        print("\nIndicator curation coverage by layer")
        for layer, (curated, total) in indicators.coverage().items():
            if total:
                print(f"  {layer.name:<13} {curated}/{total} curated")
    return 0


def cmd_panel(args: argparse.Namespace) -> int:
    root = Path(args.data)
    _, store, _ = _paths(root)
    panel = store.panel(args.indicators, start=args.start, end=args.end)
    if panel.frame.empty:
        print("Empty panel -- are those indicators ingested?")
        return 1
    print(f"Panel: {panel.frame.shape[0]} rows x {panel.frame.shape[1]} indicators")
    print(f"Entities: {len(panel.entities)}   Dataset version: {panel.dataset_version}")
    print("\nMissingness by indicator:")
    for ind, frac in panel.missingness.items():
        print(f"  {ind:<24} {frac:6.1%} missing")
    balanced = panel.balanced()
    print(f"\nComplete-case entities: {len(balanced.entities)} of {len(panel.entities)}")
    print(panel.frame.head(10).to_string())
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="macrodiscovery", description=__doc__)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="data root (default: ./data)")
    sub = p.add_subparsers(dest="command", required=True)

    ing = sub.add_parser("ingest", help="fetch and harmonize source data")
    ing.add_argument("--indicators", nargs="*", help="specific indicator ids")
    ing.add_argument("--layer", help="ingest a whole domain layer, e.g. MONETARY")
    ing.add_argument("--start", type=int, default=1960)
    ing.add_argument("--end", type=int, default=None)
    ing.add_argument("--offline", action="store_true", help="cache only, no network")
    ing.set_defaults(func=cmd_ingest)

    st = sub.add_parser("status", help="what is stored")
    st.set_defaults(func=cmd_status)

    pan = sub.add_parser("panel", help="extract and describe a panel")
    pan.add_argument("indicators", nargs="+")
    pan.add_argument("--start", type=int, default=None)
    pan.add_argument("--end", type=int, default=None)
    pan.set_defaults(func=cmd_panel)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
