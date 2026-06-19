#!/usr/bin/env python3
"""
grid_search_layer_selective.py — 3D Grid Search: Layer-Selective Unlearning
============================================================================

Sweeps over all combinations of:
    unlearn_last_n_layers × lambda_forget × teacher_temperature

by launching `run_random_teacher_sequential.py` as a subprocess for each
configuration.  Runs are executed **synchronously** (one at a time).

Each run's outputs are saved to:
    outputs/grid_layers{N}_L{λ}_T{τ}/

Usage:
    python scripts/grid_search_layer_selective.py
"""

import itertools
import subprocess
import sys
import time
from pathlib import Path

# ── Search space ─────────────────────────────────────────────────────
# Layer-selective: how many Linear layers (from the output) to unlearn
UNLEARN_LAST_N_LAYERS = [1, 2, 3]

# Focused subset of lambda_forget and teacher_temperature
# (adjust these based on insights from previous grid search)
LAMBDA_FORGET = [3.0, 5.0, 7.0]
TEACHER_TEMPERATURE = [0.3, 0.5, 1.0]

# ── Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_SCRIPT = PROJECT_ROOT / "scripts" / "run_random_teacher_sequential.py"
PYTHON = sys.executable


def main():
    grid = list(itertools.product(
        UNLEARN_LAST_N_LAYERS, LAMBDA_FORGET, TEACHER_TEMPERATURE
    ))
    total_runs = len(grid)

    print("=" * 70)
    print("  3D GRID SEARCH — Layer-Selective Unlearning")
    print("=" * 70)
    print(f"  unlearn_last_n_layers:  {UNLEARN_LAST_N_LAYERS}")
    print(f"  λ_forget values:        {LAMBDA_FORGET}")
    print(f"  τ_teacher values:       {TEACHER_TEMPERATURE}")
    print(f"  Total combinations:     {total_runs}")
    print(f"  Target script:          {TARGET_SCRIPT.name}")
    print(f"  Python interpreter:     {PYTHON}")
    print("=" * 70)
    print()

    results = []       # Collect (run_name, return_code, elapsed) for summary
    failed_runs = []   # Track any failures

    for run_idx, (n_layers, lam, temp) in enumerate(grid, start=1):
        run_name = f"grid_layers{n_layers}_L{lam}_T{temp}"

        # ── Progress banner ──────────────────────────────────────────
        print(f"\n{'─' * 70}")
        print(f"  Starting run {run_idx}/{total_runs}: "
              f"Layers={n_layers}, Lambda={lam}, Temp={temp}")
        print(f"  Run name: {run_name}")
        print(f"  Output dir: outputs/{run_name}/")
        print(f"{'─' * 70}\n")

        # ── Build command ────────────────────────────────────────────
        cmd = [
            PYTHON,
            str(TARGET_SCRIPT),
            "--lambda_forget", str(lam),
            "--teacher_temperature", str(temp),
            "--unlearn_last_n_layers", str(n_layers),
            "--run_name", run_name,
        ]

        # ── Execute synchronously ────────────────────────────────────
        t_start = time.time()
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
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
    print("  GRID SEARCH COMPLETE — Layer-Selective Unlearning")
    print(f"{'═' * 70}")
    print(f"\n  {'Run':<30} │ {'Status':^10} │ {'Time':>8}")
    print(f"  {'─' * 30}─┼─{'─' * 10}─┼─{'─' * 8}")
    for run_name, retcode, elapsed in results:
        status = "✓ OK" if retcode == 0 else "✗ FAIL"
        print(f"  {run_name:<30} │ {status:^10} │ {elapsed:>7.1f}s")
    print(f"  {'─' * 30}─┼─{'─' * 10}─┼─{'─' * 8}")
    print(f"  {'TOTAL':<30} │ {'':>10} │ {total_time:>7.1f}s")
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
