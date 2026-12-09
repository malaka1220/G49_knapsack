import time
import tracemalloc

import pandas as pd

from instances import get_field


class ProgressRecorder:
    """Passed as on_progress; stores the best feasible value after each report.
    Accepts on_progress(generation, best), on_progress({"generation":..,"best_value":..})
    or keyword arguments."""

    def __init__(self):
        self.best_values = []

    def __call__(self, *args, **kwargs):
        try:
            if len(args) >= 2:
                best = args[1]
            elif len(args) == 1 and isinstance(args[0], dict):
                d = args[0]
                best = d.get("best_value", d.get("best", d.get("best_feasible_value")))
            else:
                best = kwargs.get("best_value", kwargs.get("best", kwargs.get("best_feasible_value")))
            self.best_values.append(None if best is None else float(best))
        except Exception:
            pass  # never let metrics code break a solver


def evaluate_solution(result, items, capacity, variant):
    """Independently re-checks a solver's answer (never trust reported totals)."""
    problems = []
    if result is None:
        return {"valid": False, "weight": 0, "value": 0, "report_mismatch": False,
                "problems": "no result returned"}
    try:
        q = list(get_field(result, "quantities"))
    except TypeError:
        return {"valid": False, "weight": 0, "value": 0, "report_mismatch": False,
                "problems": "quantities missing"}
    if len(q) != len(items):
        return {"valid": False, "weight": 0, "value": 0, "report_mismatch": False,
                "problems": f"quantities has length {len(q)}, expected {len(items)}"}
    if any(float(x) != int(x) for x in q):
        problems.append("non-integer quantity")
    q = [int(x) for x in q]
    if any(x < 0 for x in q):
        problems.append("negative quantity")
    if variant == "01" and any(x > 1 for x in q):
        problems.append("quantity > 1 in 0-1 variant")
    weight = sum(x * get_field(it, "weight") for x, it in zip(q, items))
    value = sum(x * get_field(it, "value") for x, it in zip(q, items))
    if weight > capacity:
        problems.append(f"overweight ({weight} > {capacity})")
    mismatch = (get_field(result, "total_weight") != weight) or (get_field(result, "total_value") != value)
    return {"valid": not problems, "weight": weight, "value": value,
            "report_mismatch": bool(mismatch), "problems": "; ".join(problems)}


def measure_peak_memory_mb(solver, items, capacity, variant, settings, seed):
    """Peak memory allocated by one extra, separate run (tracemalloc slows code down, so the
    timed run is never measured this way). Items/instance allocated before the call are excluded."""
    tracemalloc.start()
    try:
        solver(items=items, capacity=capacity, variant=variant,
               settings=dict(settings), seed=seed, on_progress=None)
        return tracemalloc.get_traced_memory()[1] / 1e6
    except Exception:
        return None
    finally:
        tracemalloc.stop()


def run_one(algo, solver, items, capacity, variant, settings, seed, optimum,
            measure_memory=False):
    recorder = ProgressRecorder()
    result, error = None, ""
    t0 = time.perf_counter()
    try:
        result = solver(items=items, capacity=capacity, variant=variant,
                        settings=dict(settings), seed=seed, on_progress=recorder)
    except Exception as exc:  # record crashes instead of stopping the experiment
        error = f"{type(exc).__name__}: {exc}"
    runtime = time.perf_counter() - t0

    chk = evaluate_solution(result, items, capacity, variant) if not error else {
        "valid": False, "weight": 0, "value": 0, "report_mismatch": False, "problems": error}
    value = chk["value"] if chk["valid"] else 0
    peak_mem = (measure_peak_memory_mb(solver, items, capacity, variant, settings, seed)
                if measure_memory and not error else None)

    def gap(val):
        if optimum <= 0:
            return 0.0
        return 100.0 * (optimum - val) / optimum

    curve = [100.0 if b is None else gap(b) for b in recorder.best_values]
    first_best = next((i + 1 for i, b in enumerate(recorder.best_values)
                       if b is not None and b >= value), None) if chk["valid"] else None
    return {
        "algo": algo, "variant": variant, "n_items": len(items), "capacity": capacity,
        "seed": seed, "optimum": optimum, "value": value, "weight": chk["weight"],
        "valid": chk["valid"], "problems": chk["problems"],
        "report_mismatch": chk["report_mismatch"],
        "gap_pct": gap(value) if chk["valid"] else 100.0,
        "is_optimal": bool(chk["valid"] and value == optimum),
        "capacity_used_pct": 100.0 * chk["weight"] / capacity if capacity else 0.0,
        "generations_run": get_field(result, "generations_run") if result is not None else None,
        "gen_of_best": first_best, "runtime_s": runtime, "peak_mem_mb": peak_mem,
        "_curve": curve,
    }


def to_df(records):
    return pd.DataFrame([{k: v for k, v in r.items() if k != "_curve"} for r in records])


def summarise(df, by=("variant", "n_items", "algo")):
    s = df.groupby(list(by)).agg(
        runs=("gap_pct", "size"),
        gap_mean=("gap_pct", "mean"), gap_std=("gap_pct", "std"),
        gap_median=("gap_pct", "median"), gap_best=("gap_pct", "min"),
        gap_worst=("gap_pct", "max"), optimal_rate=("is_optimal", "mean"),
        value_mean=("value", "mean"), value_std=("value", "std"),
        time_mean_s=("runtime_s", "mean"), mem_mean_mb=("peak_mem_mb", "mean"), gens_mean=("generations_run", "mean"),
        valid_rate=("valid", "mean"),
    ).reset_index()
    return s.round(4)


def paired_tests(df):
    """GA vs MA on identical instance+seed pairs (positive diff = MA better)."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
        print("WARNING: scipy is not installed -> wilcoxon_p will be NaN (pip install scipy)")
    rows = []
    for (variant, n), sub in df.groupby(["variant", "n_items"]):
        p = sub.pivot_table(index=["instance", "seed"], columns="algo", values="gap_pct")
        if not {"GA", "MA"} <= set(p.columns):
            continue
        p = p.dropna(subset=["GA", "MA"])
        d = p["GA"] - p["MA"]
        pval = float("nan")
        if wilcoxon is not None and (d != 0).any():
            try:
                pval = float(wilcoxon(p["GA"], p["MA"]).pvalue)
            except ValueError:
                pass
        rows.append({"variant": variant, "n_items": n, "pairs": len(d),
                     "MA_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                     "GA_wins": int((d < 0).sum()), "mean_gap_diff": round(d.mean(), 4),
                     "wilcoxon_p": pval})
    return pd.DataFrame(rows)
