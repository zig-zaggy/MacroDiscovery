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

    # Prefer the curated registry on disk if `curate` has been run: it holds
    # far more than the hand-seed, and silently ingesting only the seed would
    # cap the sweep without saying so.
    reg_path = reg_dir / "indicators.json"
    if reg_path.exists() and not args.seed_only:
        indicators = IndicatorRegistry.load(reg_path)
    else:
        indicators = IndicatorRegistry.seeded()

    if args.indicators:
        wanted = args.indicators
    elif args.layer:
        layer = Layer[args.layer.upper()]
        wanted = [i.id for i in indicators.by_layer(layer, searchable_only=True)]
    else:
        wanted = [i.id for i in indicators.searchable()]

    ent_path = reg_dir / "entities.json"
    if ent_path.exists() and not args.refresh_entities:
        # Entities change on the scale of geopolitics, not of a sweep. Reusing
        # the saved registry also keeps a long run from depending on an
        # endpoint that may be down while the data endpoint is fine.
        entities = EntityRegistry.load(ent_path)
        print(f"Entities: {len(entities.countries())} countries from {ent_path}")
    else:
        print(f"Resolving entities from {source.id} ...")
        wb_entities = source.entities()
        entities = EntityRegistry.with_historical(entities_from_worldbank(wb_entities))
        reg_dir.mkdir(parents=True, exist_ok=True)
        entities.save(ent_path)
        n_agg = len(entities.aggregates())
        print(f"  {len(entities.countries())} countries, {n_agg} aggregates (excluded)")
    reg_dir.mkdir(parents=True, exist_ok=True)
    indicators.save(reg_dir / "indicators.json")

    if args.resume:
        done = set(store.indicators())
        skipped = [i for i in wanted if i in done]
        wanted = [i for i in wanted if i not in done]
        if skipped:
            print(f"  resuming: {len(skipped)} already stored, {len(wanted)} to go")
    if args.limit:
        wanted = wanted[: args.limit]

    print(f"\nIngesting {len(wanted)} indicators ...")
    total = 0
    failed: list[tuple[str, str]] = []
    for n, ind in enumerate(wanted, 1):
        harmonizer = WorldBankHarmonizer(entities, indicators)
        try:
            if args.via_csv:
                records = source.series_csv(ind)
            else:
                records = source.series(ind, start=args.start, end=args.end)
            obs = list(harmonizer.harmonize(records))
        except Exception as exc:  # noqa: BLE001 - one bad series must not end the sweep
            failed.append((ind, str(exc)[:100]))
            print(f"  [{n}/{len(wanted)}] {ind}: FAILED {str(exc)[:80]}")
            continue
        if obs:
            # The CSV download is the complete series, so merging with what is
            # already on disk is pure overhead -- it dominated the sweep.
            store.write(obs, overwrite=args.via_csv)
        total += len(obs)
        print(f"  [{n}/{len(wanted)}] {ind}: {len(obs)} obs", flush=True)

    print(f"\n{total} observations stored. Dataset version: {store.dataset_version()}")
    if failed:
        print(f"{len(failed)} indicators failed:")
        for ind, why in failed[:20]:
            print(f"  {ind}: {why}")
    return 0


def cmd_ingest_bulk(args: argparse.Namespace) -> int:
    """Ingest the open bulk-file sources: OWID, Ember, Penn World Table."""
    from .harmonize.bulkfile import (
        curated_indicators,
        harmonize_ember,
        harmonize_owid_co2,
        harmonize_owid_energy,
        harmonize_pwt,
    )
    from .sources.bulkfile import (
        EmberSource,
        OWIDCO2Source,
        OWIDEnergySource,
        PWTSource,
    )

    root = Path(args.data)
    cache, store, reg_dir = _paths(root)
    ent_path = reg_dir / "entities.json"
    if not ent_path.exists():
        print("No entity registry. Run `macrodiscovery ingest` first.")
        return 1
    entities = EntityRegistry.load(ent_path)

    jobs = [
        ("owid_energy", OWIDEnergySource, harmonize_owid_energy),
        ("owid_co2", OWIDCO2Source, harmonize_owid_co2),
        ("ember", EmberSource, harmonize_ember),
        ("pwt", PWTSource, harmonize_pwt),
    ]
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only]

    total = 0
    for name, cls, harmonizer in jobs:
        print(f"\n{name} ...", flush=True)
        src = cls(cache, offline=args.offline)
        try:
            obs, stats = harmonizer(src, entities)  # type: ignore[operator]
        except Exception as exc:  # noqa: BLE001 - one bad source must not end the run
            print(f"  FAILED {type(exc).__name__}: {str(exc)[:120]}")
            continue
        if obs:
            store.write(obs)
        total += len(obs)
        print(f"  {stats.summary()}")

    # Merge these hand-curated indicators into the registry so they are
    # searchable and so export carries their units.
    ind_path = reg_dir / "indicators.json"
    registry = (
        IndicatorRegistry.load(ind_path) if ind_path.exists() else IndicatorRegistry.seeded()
    )
    for ind in curated_indicators():
        registry.add(ind)
    registry.save(ind_path)

    print(f"\n{total} observations stored. Dataset version: {store.dataset_version()}")
    return 0


def cmd_ingest_fred(args: argparse.Namespace) -> int:
    """Ingest curated FRED series, with real ALFRED vintages."""
    from .harmonize.fred import FRED_SERIES, curated_indicators, harmonize_series
    from .sources.fred import FredSource, MissingAPIKey

    root = Path(args.data)
    cache, store, reg_dir = _paths(root)
    try:
        source = FredSource(cache, offline=args.offline)
    except MissingAPIKey as exc:
        print(exc)
        return 1

    specs = list(FRED_SERIES)
    if args.only:
        wanted = {x.upper() for x in args.only}
        specs = [s for s in specs if s.series_id.upper() in wanted]
    if args.limit:
        specs = specs[: args.limit]

    print(f"Ingesting {len(specs)} FRED series "
          f"({'all vintages' if not args.latest_only else 'latest only'}) ...")
    total = 0
    failed: list[tuple[str, str]] = []
    for n, spec in enumerate(specs, 1):
        try:
            obs, stats = harmonize_series(
                source, spec, all_vintages=not args.latest_only
            )
        except Exception as exc:  # noqa: BLE001 - one bad series must not end the run
            failed.append((spec.series_id, str(exc)[:90]))
            print(f"  [{n}/{len(specs)}] {spec.series_id}: FAILED {str(exc)[:70]}", flush=True)
            continue
        if obs:
            store.write(obs, overwrite=True)
        total += len(obs)
        print(f"  [{n}/{len(specs)}] {spec.series_id:<14} {stats.summary()}", flush=True)

    ind_path = reg_dir / "indicators.json"
    registry = (
        IndicatorRegistry.load(ind_path) if ind_path.exists() else IndicatorRegistry.seeded()
    )
    for ind in curated_indicators():
        registry.add(ind)
    registry.save(ind_path)

    print(f"\n{total} observations stored. Dataset version: {store.dataset_version()}")
    if failed:
        print(f"{len(failed)} series failed:")
        for sid, why in failed[:15]:
            print(f"  {sid}: {why}")
    return 0


def cmd_ingest_trade(args: argparse.Namespace) -> int:
    """Ingest bilateral trade flows from UN Comtrade."""
    from .graph.relations import RelationStore
    from .harmonize.comtrade import ComtradeHarmonizer
    from .sources.comtrade import ComtradeSource

    root = Path(args.data)
    cache, _, reg_dir = _paths(root)
    ent_path = reg_dir / "entities.json"
    if not ent_path.exists():
        print("No entity registry. Run `macrodiscovery ingest` first.")
        return 1

    entities = EntityRegistry.load(ent_path)
    source = ComtradeSource(cache, offline=args.offline)
    relations = RelationStore(root / "relations")

    print("Loading Comtrade reference tables ...", flush=True)
    code_map = source.code_to_iso3()
    # Not the inverse of code_map: several ISO-3 codes have multiple M49
    # codes, and inverting picks the wrong one (USA -> 840, a partner-only
    # code, instead of 842). See ComtradeSource.reporter_codes.
    iso_to_code = source.reporter_codes()
    print(f"  {len(code_map)} countries mapped from M49 codes")

    if args.reporters:
        wanted = [(iso, iso_to_code[iso]) for iso in args.reporters if iso in iso_to_code]
    else:
        wanted = sorted(
            (e.id, iso_to_code[e.id]) for e in entities.countries() if e.id in iso_to_code
        )
    if args.limit:
        wanted = wanted[: args.limit]

    years = list(range(args.start, args.end + 1))
    flows = ["X", "M"] if args.both_directions else ["X"]

    # Build the work list up front so resume can skip what is already stored.
    # A full sweep is hours of throttled requests; without this, any
    # interruption restarts from nothing.
    plan = [
        (iso, code, year, flow)
        for iso, code in wanted
        for year in years
        for flow in flows
    ]
    if args.resume:
        done = relations.ingested("trades_with")
        before = len(plan)
        plan = [
            (iso, code, year, flow)
            for iso, code, year, flow in plan
            if (iso, year, f"{flow}:TOTAL") not in done
        ]
        if before != len(plan):
            print(f"  resuming: {before - len(plan)} already stored, {len(plan)} to go")

    total, failed = 0, []
    jobs = len(plan)
    print(f"\nIngesting {jobs} reporter-year-flow requests ...")

    for n, (iso, code, year, flow) in enumerate(plan, 1):
        h = ComtradeHarmonizer(entities, code_map)
        try:
            rels = list(h.harmonize(source.flows(code, year, flow=flow)))
        except Exception as exc:  # noqa: BLE001 - one bad request must not end the sweep
            failed.append((f"{iso}/{year}/{flow}", str(exc)[:80]))
            print(f"  [{n}/{jobs}] {iso} {year} {flow}: FAILED {str(exc)[:60]}", flush=True)
            continue
        if rels:
            relations.write(rels)
        total += len(rels)
        print(f"  [{n}/{jobs}] {iso} {year} {flow}: {h.stats.summary()}", flush=True)

    print(f"\n{total:,} relations stored. Version: {relations.dataset_version()}")
    if failed:
        print(f"{len(failed)} requests failed:")
        for what, why in failed[:10]:
            print(f"  {what}: {why}")
    return 0


def cmd_network(args: argparse.Namespace) -> int:
    """Compute network position and write derived indicators back."""
    import pandas as pd

    from .graph.relations import RelationStore
    from .modules.base import GraphSlice, RunContext, Scope
    from .modules.network import NetworkAnalysis, NetworkConfig

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    relations = RelationStore(root / "relations")

    module = NetworkAnalysis(
        relations,
        NetworkConfig(start=args.start, end=args.end, reconcile=args.reconcile),
    )
    empty = GraphSlice(
        panel=pd.DataFrame(), indicators={}, dataset_version="",
        scope=Scope((), args.start or 0, args.end or 0),
    )
    print("Computing network metrics ...", flush=True)
    result = module.run(empty, RunContext(seed=args.seed))
    if result.failed:
        print(f"FAILED: {result.failed}")
        return 1

    print(result.summary())
    for note in result.notes:
        print(f"  {note}")
    for ev in result.evidence[: args.limit]:
        print(f"\n  {ev.claim}")

    if args.write and module.output:
        store.write(module.output.observations)
        ind_path = reg_dir / "indicators.json"
        registry = (
            IndicatorRegistry.load(ind_path) if ind_path.exists()
            else IndicatorRegistry.seeded()
        )
        for ind in module.output.indicators:
            registry.add(ind)
        registry.save(ind_path)
        print(
            f"\nWrote {len(module.output.observations):,} derived observations "
            f"and {len(module.output.indicators)} indicators"
        )
    elif module.output:
        print(
            f"\nDry run: {len(module.output.observations):,} observations ready. "
            f"Pass --write to store them."
        )
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    """Run an unattended exploratory sweep: search, validate, report."""
    from .orchestrate import SweepConfig, explore, render
    from .types import Layer

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    registry = IndicatorRegistry.load(reg_dir / "indicators.json")

    layers: tuple[Layer, ...] = ()
    if args.layers:
        try:
            layers = tuple(Layer[name.upper()] for name in args.layers)
        except KeyError as exc:
            print(f"Unknown layer {exc}; choose from "
                  f"{', '.join(l.name.lower() for l in Layer)}")
            return 1

    config = SweepConfig(
        layers=layers,
        mode=args.mode,
        start=args.start, end=args.end,
        max_targets=args.max_targets,
        max_candidates=args.max_candidates,
        backend=args.backend,
        permutations=args.permutations,
        seed=args.seed,
    )
    report = explore(store, registry, config,
                     progress=lambda msg: print(msg, flush=True))
    print()
    print(render(report))
    if args.write_report:
        path = report.save(root / "runs")
        print(f"\nFull report written to {path}")
    return 0


def cmd_ingest_bilateral(args: argparse.Namespace) -> int:
    """Ingest bilateral remittances (KNOMAD) and migrant stocks (UN DESA)."""
    from .graph.relations import RelationStore
    from .harmonize.bilateral import MigrantStockHarmonizer, RemittancesHarmonizer
    from .sources.bilateral import KnomadRemittancesSource, UNDESAMigrantStockSource
    from .sources.comtrade import ComtradeSource

    root = Path(args.data)
    cache, _, reg_dir = _paths(root)
    ent_path = reg_dir / "entities.json"
    if not ent_path.exists():
        print("No entity registry. Run `macrodiscovery ingest` first.")
        return 1
    entities = EntityRegistry.load(ent_path)
    relations = RelationStore(root / "relations")

    if args.what in ("remittances", "all"):
        print("Fetching KNOMAD bilateral remittances (Data360 API) ...", flush=True)
        src = KnomadRemittancesSource(cache, offline=args.offline)
        h = RemittancesHarmonizer(entities)
        rels = h.harmonize(src.rows())
        print(f"  {h.stats.summary()}")
        if rels:
            n = relations.write(rels, overwrite=True)
            print(f"  {n:,} remits_to relations stored")

    if args.what in ("migration", "all"):
        print("Fetching UN DESA migrant stocks (6 MB xlsx) ...", flush=True)
        src = UNDESAMigrantStockSource(cache, offline=args.offline)
        # UN location codes are M49 numerics -- the same system Comtrade
        # uses, so its cached reference tables provide the mapping.
        m49 = ComtradeSource(cache, offline=True).code_to_iso3()
        h = MigrantStockHarmonizer(entities, m49)
        rels = h.harmonize(src)
        print(f"  {h.stats.summary()}")
        if rels:
            n = relations.write(rels, overwrite=True)
            print(f"  {n:,} migrates_to relations stored")

    print(f"Relation store version: {relations.dataset_version()}")
    return 0


def cmd_ingest_gravity(args: argparse.Namespace) -> int:
    """Ingest CEPII Gravity: distance/contiguity/language/colony + WTO years."""
    from .graph.relations import RelationStore
    from .harmonize.cepii import CepiiHarmonizer
    from .sources.bulkfile import CEPIIGravitySource

    root = Path(args.data)
    cache, _, reg_dir = _paths(root)
    ent_path = reg_dir / "entities.json"
    if not ent_path.exists():
        print("No entity registry. Run `macrodiscovery ingest` first.")
        return 1
    entities = EntityRegistry.load(ent_path)
    if entities.get("WTO") is None:
        print("No WTO entity. Run `macrodiscovery memberships` first.")
        return 1

    source = CEPIIGravitySource(cache, offline=args.offline)
    print("Fetching CEPII Gravity (206 MB zip; cached after first run) ...",
          flush=True)
    h = CepiiHarmonizer(entities)
    rels = h.harmonize(source)
    print(f"  {h.stats.summary()}")

    relations = RelationStore(root / "relations")
    n = relations.write(rels, overwrite=True)
    print(f"{n:,} relations stored. Version: {relations.dataset_version()}")
    return 0


def cmd_breaks(args: argparse.Namespace) -> int:
    """Detect structural breaks in indicator series."""
    from .graph.slice import build_slice
    from .modules.base import RunContext
    from .modules.breaks import BreaksConfig, StructuralBreaks

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    registry = IndicatorRegistry.load(reg_dir / "indicators.json")

    sl = build_slice(
        store, registry, args.indicators,
        start=args.start, end=args.end, min_coverage=0.0,
    )
    module = StructuralBreaks(BreaksConfig(min_shift_sigma=args.min_shift))
    result = module.run(sl, RunContext(seed=args.seed))
    if result.failed:
        print(f"FAILED: {result.failed}")
        return 1
    print(result.summary())
    for note in result.notes:
        print(f"  {note}")
    for ev in result.evidence[: args.limit]:
        print()
        print(module.explain(ev))
    return 0


def cmd_spatial(args: argparse.Namespace) -> int:
    """Derive trade-weighted partner indicators (spatial lags)."""
    from .graph.relations import RelationStore
    from .modules.network.spatial import compute_spatial_lags

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    relations = RelationStore(root / "relations")

    print("Computing trade-weighted partner indicators ...", flush=True)
    observations, indicators = compute_spatial_lags(
        relations, store,
        reconcile=args.reconcile, start=args.start, end=args.end,
    )
    if not observations:
        print("Nothing derived: need trade relations and partner-side data.")
        return 1

    by_ind: dict[str, int] = {}
    for o in observations:
        by_ind[str(o.indicator)] = by_ind.get(str(o.indicator), 0) + 1
    for ident, n in sorted(by_ind.items()):
        print(f"  {ident:32} {n:,} observations")

    if args.write:
        store.write(observations)
        ind_path = reg_dir / "indicators.json"
        registry = IndicatorRegistry.load(ind_path)
        for ind in indicators:
            registry.add(ind)
        registry.save(ind_path)
        print(f"\nWrote {len(observations):,} observations and "
              f"{len(indicators)} indicators")
    else:
        print(f"\nDry run: {len(observations):,} observations ready. "
              f"Pass --write to store them.")
    return 0


def cmd_memberships(args: argparse.Namespace) -> int:
    """Write curated institutional-membership relations (EU, EMU, OPEC, OECD)."""
    from .graph.relations import RelationStore
    from .registry.memberships import ORGANIZATIONS, membership_relations

    root = Path(args.data)
    _, _, reg_dir = _paths(root)
    ent_path = reg_dir / "entities.json"
    if not ent_path.exists():
        print("No entity registry. Run `macrodiscovery ingest` first.")
        return 1

    entities = EntityRegistry.load(ent_path)
    added = 0
    for org in ORGANIZATIONS:
        if entities.get(org.id) is None:
            entities.add(org)
            added += 1
    if added:
        entities.save(ent_path)
        print(f"Added {added} organisation entities to the registry")

    rels = list(membership_relations())
    unknown = sorted({
        r.source for r in rels if entities.get(r.source) is None
    } | {r.target for r in rels if entities.get(r.target) is None})
    if unknown:
        # A typo in curated data must fail loudly, not store a phantom entity.
        print(f"FAILED: curated members reference unknown entities: {unknown}")
        return 1

    relations = RelationStore(root / "relations")
    n = relations.write(rels, overwrite=True)
    orgs = sorted({str(r.target) for r in rels})
    print(f"{n:,} member-year relations stored for {', '.join(orgs)}")
    return 0


def cmd_curate(args: argparse.Namespace) -> int:
    """Build the indicator registry from a source catalog."""
    from .registry.promote import build_registry, review_queue

    root = Path(args.data)
    cache, _, reg_dir = _paths(root)
    source = WorldBankSource(cache, offline=args.offline)

    print(f"Fetching {source.id} catalog ...")
    descs = list(source.catalog())
    print(f"  {len(descs)} indicators\n")

    registry, report = build_registry(descs, auto_promote=not args.no_auto_promote)
    print(report.summary())
    if report.by_layer:
        print("\nAuto-promoted by layer:")
        for layer, n in sorted(report.by_layer.items(), key=lambda kv: -kv[1]):
            print(f"  {layer:<13} {n}")

    reg_dir.mkdir(parents=True, exist_ok=True)
    out = reg_dir / "indicators.json"
    registry.save(out)
    print(f"\nRegistry written to {out}")

    if args.show_review_queue:
        queue = review_queue(descs, limit=args.show_review_queue)
        print(f"\nTop {len(queue)} candidates for human review:")
        for p in queue:
            print(f"  {p.indicator_id:<28} {p.unit.unit}  agg={p.aggregation.value}")
            print(f"      {p.label[:72]}")
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    """Profile the store for data-quality problems."""
    from .eda import load, profile

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    reg_path = reg_dir / "indicators.json"
    registry = IndicatorRegistry.load(reg_path) if reg_path.exists() else None

    print("Loading store ...", flush=True)
    df = load(store)
    p = profile(store, registry, df=df)

    print(f"\n{p.summary()}\n")
    print("By source:")
    for src, n in p.by_source.items():
        print(f"  {src:<14} {n:>10,}")
    print("\nBy frequency:")
    for f, n in p.by_frequency.items():
        print(f"  {f:<14} {n:>10,}")

    print(f"\n{len(p.findings)} findings "
          f"(high {len(p.by_severity('high'))}, "
          f"medium {len(p.by_severity('medium'))}, "
          f"low {len(p.by_severity('low'))})")
    for severity in ("high", "medium", "low"):
        items = p.by_severity(severity)
        if not items or (args.severity and severity != args.severity):
            continue
        print(f"\n=== {severity.upper()} ===")
        for f in items[: args.limit]:
            print(f"  {f}")
        if len(items) > args.limit:
            print(f"  ... and {len(items) - args.limit} more")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Check curation metadata against the stored values."""
    from .eda import load
    from .registry.validate import validate_registry

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    reg_path = reg_dir / "indicators.json"
    if not reg_path.exists():
        print("No indicator registry. Run `macrodiscovery curate` first.")
        return 1

    registry = IndicatorRegistry.load(reg_path)
    print(f"Loading store to check {len(registry):,} indicators ...", flush=True)
    updated, report, records = validate_registry(registry, load(store))
    print(report.summary())

    failures = [(k, v) for k, v in records.items() if v.checks_failed]
    if failures:
        print(f"\n{len(failures)} indicators failed a check:")
        for ident, rec in failures[: args.limit]:
            print(f"  {ident:28} {','.join(rec.checks_failed):16} {rec.note[:60]}")
        if len(failures) > args.limit:
            print(f"  ... and {len(failures) - args.limit} more")

    if args.write:
        updated.save(reg_path)
        print(f"\nRegistry updated: {len(updated.searchable()):,} searchable")
    else:
        print(
            f"\nDry run. Would leave {len(updated.searchable()):,} searchable. "
            f"Pass --write to apply."
        )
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


def cmd_export(args: argparse.Namespace) -> int:
    """Write a redistributable dataset."""
    from .graph.export import export_dataset
    from .sources.licenses import RedistributionBlocked

    root = Path(args.data)
    _, store, reg_dir = _paths(root)
    ind_path = reg_dir / "indicators.json"
    if not ind_path.exists():
        print("No indicator registry. Run `macrodiscovery curate` first.")
        return 1

    indicators = IndicatorRegistry.load(ind_path)
    entities = EntityRegistry.load(reg_dir / "entities.json")
    try:
        report = export_dataset(
            store, indicators, entities, args.out,
            curated_only=not args.include_uncurated,
        )
    except RedistributionBlocked as exc:
        print(f"Export blocked by licensing:\n{exc}")
        return 1
    print(report.summary())
    for f in report.files:
        print(f"  {f}")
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
    ing.add_argument("--seed-only", action="store_true",
                     help="ingest only the hand-curated seed, not the full curated registry")
    ing.add_argument("--limit", type=int, default=None,
                     help="stop after N indicators (for a bounded first pass)")
    ing.add_argument("--refresh-entities", action="store_true",
                     help="re-fetch the entity list instead of reusing the saved registry")
    ing.add_argument("--via-csv", action="store_true",
                     help="use the bulk CSV endpoint (1 request per indicator, no release date)")
    ing.add_argument("--resume", action="store_true",
                     help="skip indicators already present in the store")
    ing.set_defaults(func=cmd_ingest)

    blk = sub.add_parser("ingest-bulk", help="ingest OWID, Ember, and Penn World Table")
    blk.add_argument("--only", nargs="*", help="restrict to named sources")
    blk.add_argument("--offline", action="store_true", help="cache only, no network")
    blk.set_defaults(func=cmd_ingest_bulk)

    frd = sub.add_parser("ingest-fred", help="ingest curated FRED series with vintages")
    frd.add_argument("--only", nargs="*", help="restrict to named FRED series ids")
    frd.add_argument("--limit", type=int, default=None)
    frd.add_argument("--latest-only", action="store_true",
                     help="skip revision history; store only the current value")
    frd.add_argument("--offline", action="store_true", help="cache only, no network")
    frd.set_defaults(func=cmd_ingest_fred)

    trd = sub.add_parser("ingest-trade", help="ingest bilateral trade from UN Comtrade")
    trd.add_argument("--reporters", nargs="*", help="ISO-3 codes; default all countries")
    trd.add_argument("--start", type=int, default=2022)
    trd.add_argument("--end", type=int, default=2022)
    trd.add_argument("--both-directions", action="store_true",
                     help="ingest imports as well as exports (doubles requests)")
    trd.add_argument("--limit", type=int, default=None)
    trd.add_argument("--resume", action="store_true",
                     help="skip reporter-years already stored")
    trd.add_argument("--offline", action="store_true")
    trd.set_defaults(func=cmd_ingest_trade)

    net = sub.add_parser("network", help="compute trade-network position")
    net.add_argument("--start", type=int, default=None)
    net.add_argument("--end", type=int, default=None)
    net.add_argument("--reconcile", default="reporter", choices=["reporter", "max", "mean"])
    net.add_argument("--seed", type=int, default=0)
    net.add_argument("--limit", type=int, default=6)
    net.add_argument("--write", action="store_true", help="store derived indicators")
    net.set_defaults(func=cmd_network)

    dsc = sub.add_parser(
        "discover",
        help="unattended exploratory sweep: pick targets by coverage, "
             "search, validate, report survivors",
    )
    dsc.add_argument("--layers", nargs="*", default=None,
                     help="restrict targets to these domain layers")
    dsc.add_argument("--mode", choices=["levels", "growth"], default="levels",
                     help="growth transforms each variable by its metadata: "
                          "trending magnitudes become growth rates")
    dsc.add_argument("--start", type=int, default=2000)
    dsc.add_argument("--end", type=int, default=2022)
    dsc.add_argument("--max-targets", type=int, default=8)
    dsc.add_argument("--max-candidates", type=int, default=6)
    dsc.add_argument("--backend", default="auto")
    dsc.add_argument("--permutations", type=int, default=200)
    dsc.add_argument("--seed", type=int, default=0)
    dsc.add_argument("--write-report", action="store_true",
                     help="write the full JSON report to data/runs/")
    dsc.set_defaults(func=cmd_discover)

    bil = sub.add_parser(
        "ingest-bilateral",
        help="ingest bilateral remittances (KNOMAD) and migrant stocks (UN DESA)",
    )
    bil.add_argument("--what", choices=["remittances", "migration", "all"],
                     default="all")
    bil.add_argument("--offline", action="store_true", help="cache only, no network")
    bil.set_defaults(func=cmd_ingest_bilateral)

    grv = sub.add_parser(
        "ingest-gravity",
        help="ingest CEPII Gravity: distance, contiguity, language, colony, WTO",
    )
    grv.add_argument("--offline", action="store_true", help="cache only, no network")
    grv.set_defaults(func=cmd_ingest_gravity)

    brk = sub.add_parser("breaks", help="detect structural breaks in indicator series")
    brk.add_argument("indicators", nargs="+", help="indicator ids to scan")
    brk.add_argument("--start", type=int, default=1970)
    brk.add_argument("--end", type=int, default=None)
    brk.add_argument("--min-shift", type=float, default=0.8,
                     help="smallest reportable mean shift, in sigma")
    brk.add_argument("--seed", type=int, default=0)
    brk.add_argument("--limit", type=int, default=6)
    brk.set_defaults(func=cmd_breaks)

    spa = sub.add_parser(
        "spatial",
        help="derive trade-weighted partner indicators (spatial lags)",
    )
    spa.add_argument("--start", type=int, default=None)
    spa.add_argument("--end", type=int, default=None)
    spa.add_argument("--reconcile", default="reporter", choices=["reporter", "max", "mean"])
    spa.add_argument("--write", action="store_true", help="store derived observations")
    spa.set_defaults(func=cmd_spatial)

    mem = sub.add_parser(
        "memberships",
        help="write curated institutional-membership relations (EU, EMU, OPEC, OECD)",
    )
    mem.set_defaults(func=cmd_memberships)

    cur = sub.add_parser("curate", help="build the indicator registry from a source catalog")
    cur.add_argument("--offline", action="store_true", help="cache only, no network")
    cur.add_argument("--no-auto-promote", action="store_true",
                     help="mark everything uncurated, even high-confidence proposals")
    cur.add_argument("--show-review-queue", type=int, metavar="N", default=0,
                     help="list N near-miss indicators worth curating by hand")
    cur.set_defaults(func=cmd_curate)

    eda = sub.add_parser("eda", help="profile the store for data-quality problems")
    eda.add_argument("--severity", choices=["high", "medium", "low"],
                     help="show only findings at this severity")
    eda.add_argument("--limit", type=int, default=25, help="findings shown per severity")
    eda.set_defaults(func=cmd_eda)

    val = sub.add_parser("validate", help="check curation metadata against the data")
    val.add_argument("--write", action="store_true", help="apply changes to the registry")
    val.add_argument("--limit", type=int, default=25)
    val.set_defaults(func=cmd_validate)

    st = sub.add_parser("status", help="what is stored")
    st.set_defaults(func=cmd_status)

    exp = sub.add_parser("export", help="write a redistributable dataset")
    exp.add_argument("--out", default="dataset", help="output directory (default: ./dataset)")
    exp.add_argument("--include-uncurated", action="store_true",
                     help="also export indicators whose metadata is unverified")
    exp.set_defaults(func=cmd_export)

    pan = sub.add_parser("panel", help="extract and describe a panel")
    pan.add_argument("indicators", nargs="+")
    pan.add_argument("--start", type=int, default=None)
    pan.add_argument("--end", type=int, default=None)
    pan.set_defaults(func=cmd_panel)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
