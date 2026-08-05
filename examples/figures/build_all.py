"""Rebuild every figure in both modes.

    python examples/figures/build_all.py

One command so the suite stays in sync with the data: several figures read
the live store, and a figure rendered against last month's store quietly
disagrees with one rendered today.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "pareto_front.py",
    "gauntlet_card.py",
    "vintage_fan.py",
    "coverage_heatmap.py",
    "survivor_curve.py",
    "trade_network.py",
    "residual_scatter.py",
]


def main() -> int:
    here = Path(__file__).parent
    failures = []
    for script in SCRIPTS:
        for mode in ("light", "dark"):
            cmd = [sys.executable, str(here / script), "--mode", mode]
            print(f">> {script} --mode {mode}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                failures.append((script, mode, proc.stderr.strip()[-300:]))
                print(f"   FAILED: {proc.stderr.strip()[-120:]}")
            else:
                print(f"   {proc.stdout.strip()}")
    if failures:
        print(f"\n{len(failures)} renders failed:")
        for script, mode, err in failures:
            print(f"  {script} ({mode}): {err}")
        return 1
    print(f"\nAll {len(SCRIPTS) * 2} renders written to figures/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
