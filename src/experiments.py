from __future__ import annotations

import argparse
import importlib
import json
import os

import pandas as pd

from demo_solvers import demo_solver
from instances import instance_seed, make_instance, optimal_value
from metrics import paired_tests, run_one, summarise, to_df
from plots import plot_convergence, plot_gap_boxplots, plot_runtime, plot_sweeps

SOLVER_SOURCES = {
    "GA": ("ga_all_in_one", "solve"),
    "MA": ("memetic_algorithm", "solve"),
}

GA_SETTINGS = {
    "population_size": 100,
    "max_generations": 200,
    "crossover_rate": 0.8,
    "mutation_rate": None,       
    "tournament_size": 3,
    "elitism_count": 2,
    "stagnation_limit": None,    
}
MA_EXTRA = {"local_search": True, "local_search_rate": 0.2, "local_search_steps": 20}

SWEEPS = {
    "population_size": [20, 50, 100, 200],
    "crossover_rate": [0.5, 0.7, 0.9],
    "mutation_rate": [0.005, 0.01, 0.05, 0.1],
    "tournament_size": [2, 3, 5, 7],
    "local_search_rate": [0.05, 0.1, 0.2, 0.5, 1.0],
    "local_search_steps": [5, 20, 50],
}
MA_ONLY = {"local_search_rate", "local_search_steps"}




def run_batch(label, solvers, variants, sizes, settings_by_algo, n_instances, n_runs,
              base_seed, kind, ratio, algos=None, extra=None):
    """Every algorithm sees the same instances and the same seeds (paired design)."""
    algos = algos or list(solvers)
    records = []
    for variant in variants:
        for n in sizes:
            for inst in range(n_instances):
                iseed = instance_seed(base_seed, inst, n, variant)
                items, cap = make_instance(n, variant, iseed, kind, ratio)
                opt = optimal_value(items, cap, variant)
                for run in range(n_runs):
                    seed = base_seed + 1000 * inst + run
                    for algo in algos:
                        rec = run_one(algo, solvers[algo], items, cap, variant,
                                      settings_by_algo[algo], seed, opt)
                        rec.update(experiment=label, instance=inst, **(extra or {}))
                        records.append(rec)
            print(f"  [{label}] variant={variant} n={n} done")
    return records


def load_solvers(use_demo):
    solvers = {}
    for name, (module, func) in SOLVER_SOURCES.items():
        if use_demo:
            solvers[name] = demo_solver(name == "MA")
            continue
        try:
            mod = importlib.import_module(module)
        except ImportError as exc:
            raise SystemExit(f"Cannot import {name} module '{module}': {exc}\n"
                             f"Fix SOLVER_SOURCES at the top of this file, or use --demo.")
        # Try the shared name first, then the per-algorithm name (solve_ga / solve_ma).
        for candidate in (func, f"solve_{name.lower()}"):
            if hasattr(mod, candidate):
                solvers[name] = getattr(mod, candidate)
                break
        else:
            raise SystemExit(f"Module '{module}' has no function '{func}' "
                             f"or 'solve_{name.lower()}'. Fix SOLVER_SOURCES.")
    return solvers


def main():
    ap = argparse.ArgumentParser(description="GA vs MA knapsack experiments")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100, 200])
    ap.add_argument("--variants", nargs="+", default=["01", "unbounded"])
    ap.add_argument("--instances", type=int, default=3, help="random instances per size")
    ap.add_argument("--runs", type=int, default=10, help="seeds per instance (total = instances*runs)")
    ap.add_argument("--kind", default="strongly_correlated",
                    choices=["uncorrelated", "weakly_correlated", "strongly_correlated"])
    ap.add_argument("--capacity-ratio", type=float, default=0.5)
    ap.add_argument("--sweep-size", type=int, default=100)
    ap.add_argument("--sweep-runs", type=int, default=10)
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    ap.add_argument("--demo", action="store_true", help="use built-in demo solvers")
    ap.add_argument("--quick", action="store_true", help="tiny run for testing")
    args = ap.parse_args()

    ga_settings = dict(GA_SETTINGS)
    sweeps = {k: list(v) for k, v in SWEEPS.items()}
    if args.quick:
        args.sizes, args.instances, args.runs = [20, 50], 1, 3
        args.sweep_size, args.sweep_runs = 30, 2
        ga_settings.update(population_size=30, max_generations=30)
        sweeps = {k: v[:2] for k, v in sweeps.items()}
        sweeps.pop("population_size", None)

    os.makedirs(args.out, exist_ok=True)
    solvers = load_solvers(args.demo)
    base = {"GA": ga_settings, "MA": {**ga_settings, **MA_EXTRA}}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"args": vars(args), "settings": base}, f, indent=2)

    # ---- main comparison ---------------------------------------------------
    print("Main experiment")
    records = run_batch("main", solvers, args.variants, args.sizes, base, args.instances,
                        args.runs, args.seed, args.kind, args.capacity_ratio)
    df = to_df(records)
    summary = summarise(df)
    tests = paired_tests(df)
    df.to_csv(os.path.join(args.out, "main_results.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "main_summary.csv"), index=False)
    tests.to_csv(os.path.join(args.out, "main_paired_tests.csv"), index=False)
    plot_convergence(records, args.out)
    plot_gap_boxplots(df, args.out)
    plot_runtime(summary, args.out)

    bad = df[~df["valid"]]
    if len(bad):
        print(f"\nWARNING: {len(bad)} invalid solutions (see 'problems' column in main_results.csv)")
    if df["report_mismatch"].any():
        print("WARNING: some solvers reported total_weight/total_value that do not match quantities")

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== Summary (gap = % below the exact DP optimum) ===")
    print(summary.to_string(index=False))
    print("\n=== Paired GA vs MA tests ===")
    print(tests.to_string(index=False))

    # ---- parameter sweeps --------------------------------------------------
    if not args.skip_sweeps:
        print("\nParameter sweeps")
        sweep_records = []
        for param, values in sweeps.items():
            algos = ["MA"] if param in MA_ONLY else list(solvers)
            for val in values:
                settings = {a: {**base[a], param: val} for a in algos}
                sweep_records += run_batch(f"sweep_{param}", solvers, args.variants,
                                           [args.sweep_size], settings, 1, args.sweep_runs,
                                           args.seed, args.kind, args.capacity_ratio,
                                           algos=algos, extra={"sweep_param": param,
                                                               "sweep_value": val})
        sdf = to_df(sweep_records)
        sdf.to_csv(os.path.join(args.out, "sweep_results.csv"), index=False)
        ssum = summarise(sdf, by=("sweep_param", "sweep_value", "variant", "algo"))
        ssum.to_csv(os.path.join(args.out, "sweep_summary.csv"), index=False)
        plot_sweeps(ssum, args.out)

    print(f"\nDone. Files written to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
