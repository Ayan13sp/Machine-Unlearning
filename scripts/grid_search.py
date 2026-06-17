#!/usr/bin/env python3
"""
grid_search.py — 2D Grid Search for Random Teacher Hyperparameter Tuning
==========================================================================

Sweeps over all combinations of lambda_forget × teacher_temperature
by launching `run_random_teacher_sequential.py` as a subprocess for each
configuration.  Runs are executed **synchronously** (one at a time) to
avoid overloading local memory.

Each run's outputs (dashboard, frames, logs) are saved to a unique
subdirectory:  outputs/<run_name>/

Usage:
    python scripts/grid_search.py

Search Space:
    lambda_forget        = [2.0, 3.0, 5.0]
    teacher_temperature  = [0.3, 0.4, 0.5]
    → 9 total runs

After completion, compare results across:
    outputs/grid_L2.0_T0.3/
    outputs/grid_L2.0_T0.4/
    ...
    outputs/grid_L5.0_T0.5/
"""

import itertools
import subprocess
import sys
import time
from pathlib import Path

# ── Search space ─────────────────────────────────────────────────────
LAMBDA_FORGET = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
TEACHER_TEMPERATURE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 2, 3, 4]

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_SCRIPT = PROJECT_ROOT / "scripts" / "run_random_teacher_sequential.py"
PYTHON = sys.executable  # Use the same Python interpreter as this script


def main():
    grid = list(itertools.product(LAMBDA_FORGET, TEACHER_TEMPERATURE))
    total_runs = len(grid)

    print("=" * 70)
    print("  2D GRID SEARCH — Random Teacher Hyperparameter Tuning")
    print("=" * 70)
    print(f"  λ_forget values:        {LAMBDA_FORGET}")
    print(f"  τ_teacher values:       {TEACHER_TEMPERATURE}")
    print(f"  Total combinations:     {total_runs}")
    print(f"  Target script:          {TARGET_SCRIPT.name}")
    print(f"  Python interpreter:     {PYTHON}")
    print("=" * 70)
    print()

    results = []       # Collect (run_name, return_code, elapsed) for summary
    failed_runs = []   # Track any failures

    for run_idx, (lam, temp) in enumerate(grid, start=1):
        run_name = f"grid_L{lam}_T{temp}"

        # ── Progress banner ──────────────────────────────────────────
        print(f"\n{'─' * 70}")
        print(f"  Starting run {run_idx}/{total_runs}: "
              f"Lambda={lam}, Temp={temp}")
        print(f"  Run name: {run_name}")
        print(f"  Output dir: outputs/{run_name}/")
        print(f"{'─' * 70}\n")

        # ── Build command ────────────────────────────────────────────
        cmd = [
            PYTHON,
            str(TARGET_SCRIPT),
            "--lambda_forget", str(lam),
            "--teacher_temperature", str(temp),
            "--run_name", run_name,
        ]

        # ── Execute synchronously ────────────────────────────────────
        t_start = time.time()
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            # Stream stdout/stderr to console in real time
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        elapsed = time.time() - t_start

        # ── Record result ────────────────────────────────────────────
        status = "✓ OK" if result.returncode == 0 else f"✗ FAILED (code {result.returncode})"
        results.append((run_name, result.returncode, elapsed))

        if result.returncode != 0:
            failed_runs.append(run_name)

        print(f"\n  [{status}]  {run_name}  ({elapsed:.1f}s)")

    # ═════════════════════════════════════════════════════════════════
    #  FINAL SUMMARY
    # ═════════════════════════════════════════════════════════════════
    total_time = sum(r[2] for r in results)

    print(f"\n\n{'═' * 70}")
    print("  GRID SEARCH COMPLETE")
    print(f"{'═' * 70}")
    print(f"\n  {'Run':<20} │ {'Status':^10} │ {'Time':>8}")
    print(f"  {'─' * 20}─┼─{'─' * 10}─┼─{'─' * 8}")
    for run_name, retcode, elapsed in results:
        status = "✓ OK" if retcode == 0 else "✗ FAIL"
        print(f"  {run_name:<20} │ {status:^10} │ {elapsed:>7.1f}s")
    print(f"  {'─' * 20}─┼─{'─' * 10}─┼─{'─' * 8}")
    print(f"  {'TOTAL':<20} │ {'':<10} │ {total_time:>7.1f}s")
    print()

    if failed_runs:
        print(f"  ⚠  {len(failed_runs)} run(s) failed: {', '.join(failed_runs)}")
    else:
        print(f"  All {total_runs} runs completed successfully.")

    print(f"\n  Results saved to:")
    for run_name, retcode, _ in results:
        if retcode == 0:
            print(f"    outputs/{run_name}/random_teacher_sequential_dashboard.png")

    print(f"\n{'═' * 70}")


if __name__ == "__main__":
    main()
