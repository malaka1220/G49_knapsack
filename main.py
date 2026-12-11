import random
import time
import tkinter as tk

from gui import KnapsackGUI, GA_NAME, MA_NAME
from ga_all_in_one import solve_ga
from memetic_algorithm import solve_ma


SOLVERS = {
    GA_NAME: solve_ga,
    MA_NAME: solve_ma,
}

# Settings keys used by both algorithms
COMMON_KEYS = (
    "population_size",
    "max_generations",
    "crossover_rate",
    "mutation_rate",
    "tournament_size",
    "elitism_count",
    "stagnation_limit",
)

# Extra settings keys used only by the memetic algorithm
MA_ONLY_KEYS = (
    "local_search",
    "local_search_rate",
    "local_search_steps",
)


def settings_for(name, settings):
    """Keep only the keys that belong to this algorithm."""
    if not settings:
        return None

    allowed = COMMON_KEYS + MA_ONLY_KEYS if name == MA_NAME else COMMON_KEYS
    return {key: value for key, value in settings.items() if key in allowed}


def tag_progress(callback, name):
    """Wrap on_progress so every message says which algorithm sent it.

    The GUI uses the name to keep one curve per algorithm, so curves can't
    merge even if an algorithm runs only one generation.
    """
    if callback is None:
        return None

    def wrapper(generation, best_value, *args, **kwargs):
        return callback(generation, best_value, *args,
                        algorithm=name, **kwargs)

    return wrapper


def run_solver(name, data, seed):
    """Run one solver, time it, and return a copy of its result."""
    solver = SOLVERS[name]

    start = time.perf_counter()
    solver_result = solver(
        items=data["items"],
        capacity=data["capacity"],
        variant=data["variant"],
        on_progress=tag_progress(data.get("on_progress"), name),
        settings=settings_for(name, data.get("settings")),
        seed=seed,
    )
    elapsed = time.perf_counter() - start

    # Copy so the solver's own dict is not modified
    result = dict(solver_result)
    result["execution_time"] = elapsed
    return result


def solve_selected_algorithm(data):
    algorithm = data["algorithm"]

    if algorithm not in SOLVERS:
        raise ValueError("Invalid algorithm selected.")

    return run_solver(algorithm, data, data.get("seed"))


def compare_algorithms(data):
    # Same seed for both algorithms, so the difference comes from the
    # algorithm and not from luck.
    seed = data.get("seed")
    if seed is None:
        seed = random.randrange(2**32)

    # Run one after the other so the chart curves don't mix.
    ga_result = run_solver(GA_NAME, data, seed)
    ma_result = run_solver(MA_NAME, data, seed)

    return {
        GA_NAME: ga_result,
        MA_NAME: ma_result,
    }


def main():
    root = tk.Tk()

    KnapsackGUI(
        root,
        on_solve=solve_selected_algorithm,
        on_compare=compare_algorithms,
    )

    root.mainloop()


if __name__ == "__main__":
    main()
