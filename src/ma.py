"""Memetic Algorithm (MA) for the 0/1 and Unbounded Knapsack Problems.

A chromosome is a list of quantities, one per item, in the same order as the
input list. Fitness = total value. The MA is a GA plus two extra things:
a greedy repair (keeps every chromosome feasible) and a short local search
applied to some of the children. With local_search=False it is a plain GA.
"""
import random

DEFAULT_SETTINGS = {
    "population_size": 100,
    "max_generations": 200,
    "crossover_rate": 0.8,
    "mutation_rate": None,        # per gene; None means 1 / number of items
    "tournament_size": 3,
    "elitism_count": 2,
    "stagnation_limit": None,     # stop after this many generations without improvement
    "local_search": True,         # False = plain GA
    "local_search_rate": 0.2,     # share of children that get local search
    "local_search_steps": 20,     # max improving swaps per local search
    "adaptive_rates": True,       # adaptive crossover and mutation rates (False = fixed rates)
}


def check_input(items, capacity, variant, settings):
    """Raise ValueError (with a readable message) if the instance or settings are invalid."""
    if not isinstance(items, (list, tuple)) or len(items) == 0:
        raise ValueError("Please enter at least one item.")
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not {"name", "weight", "value"} <= item.keys():
            raise ValueError(f"Item {number} must have a name, a weight and a value.")
        if not str(item["name"]).strip():
            raise ValueError(f"Item {number} has an empty name.")
        if type(item["weight"]) is not int or item["weight"] <= 0:
            raise ValueError(f"Item {number}: weight must be a positive integer.")
        if type(item["value"]) is not int or item["value"] < 0:
            raise ValueError(f"Item {number}: value must be a non-negative integer.")
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("Capacity must be a positive integer.")
    if variant not in ("01", "unbounded"):
        raise ValueError('Variant must be "01" or "unbounded".')
    check_settings(settings)


def check_settings(settings):
    """Raise ValueError if a setting has the wrong type (checked first) or is out of range."""
    for key in ("population_size", "max_generations", "elitism_count",
                "tournament_size", "local_search_steps"):
        if type(settings[key]) is not int:
            raise ValueError(key + " must be an integer.")
    for key in ("crossover_rate", "local_search_rate"):
        if type(settings[key]) not in (int, float):
            raise ValueError(key + " must be a number.")
    if settings["mutation_rate"] is not None and type(settings["mutation_rate"]) not in (int, float):
        raise ValueError("mutation_rate must be a number or None.")
    if settings["stagnation_limit"] is not None and type(settings["stagnation_limit"]) is not int:
        raise ValueError("stagnation_limit must be an integer or None.")
    for key in ("local_search", "adaptive_rates"):
        if type(settings[key]) is not bool:
            raise ValueError(key + " must be True or False.")

    # Types are fine, so comparing values is now safe.
    if settings["population_size"] < 2 or settings["max_generations"] < 1:
        raise ValueError("population_size must be >= 2 and max_generations >= 1.")
    if not 0 <= settings["elitism_count"] < settings["population_size"]:
        raise ValueError("elitism_count must be between 0 and population_size - 1.")
    if not 1 <= settings["tournament_size"] <= settings["population_size"]:
        raise ValueError("tournament_size must be between 1 and population_size.")
    if settings["local_search_steps"] < 0:
        raise ValueError("local_search_steps must be 0 or more.")
    for key in ("crossover_rate", "local_search_rate"):
        if not 0 <= settings[key] <= 1:
            raise ValueError(key + " must be between 0 and 1.")
    if settings["mutation_rate"] is not None and not 0 <= settings["mutation_rate"] <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")
    if settings["stagnation_limit"] is not None and settings["stagnation_limit"] < 1:
        raise ValueError("stagnation_limit must be 1 or more.")


def evaluate(chromosome, items):
    """Return (total_weight, total_value) of a list of quantities."""
    weight = sum(q * item["weight"] for q, item in zip(chromosome, items))
    value = sum(q * item["value"] for q, item in zip(chromosome, items))
    return weight, value


def repair(chromosome, items, capacity, limits, order):
    """Greedy repair (in place). `order` = item indices, best value/weight ratio first.

    DROP: while too heavy, remove copies of the worst-ratio items.
    ADD:  then fill the spare room with copies of the best-ratio items.
    """
    weight = evaluate(chromosome, items)[0]
    for i in reversed(order):                                  # DROP (worst ratio first)
        if weight <= capacity:
            break
        copies = min(chromosome[i], -(-(weight - capacity) // items[i]["weight"]))
        chromosome[i] -= copies
        weight -= copies * items[i]["weight"]
    for i in order:                                            # ADD (best ratio first)
        if items[i]["value"] > 0:
            copies = min(limits[i] - chromosome[i], (capacity - weight) // items[i]["weight"])
            chromosome[i] += copies
            weight += copies * items[i]["weight"]
    return chromosome


def new_individual(items, capacity, limits, order, rng):
    """Random chromosome, repaired so that it is feasible."""
    chromosome = [rng.randint(0, limit) for limit in limits]
    return repair(chromosome, items, capacity, limits, order)


def select(population, scores, size, rng):
    """Tournament selection: copy of the best of `size` random chromosomes."""
    contenders = rng.sample(range(len(population)), size)
    return population[max(contenders, key=lambda k: scores[k])][:]


def crossover(parent1, parent2, rng):
    """One-point crossover: the children swap their tails after a random cut point."""
    if len(parent1) < 2:
        return parent1[:], parent2[:]
    cut = rng.randint(1, len(parent1) - 1)
    return parent1[:cut] + parent2[cut:], parent2[:cut] + parent1[cut:]


def adaptive_crossover_rate(parent_value, average, best, max_rate):
    """Crossover probability for one pair of parents (adaptive).

    Parents worse than the population average are always crossed (full rate).
    Better parents are crossed less and less as they get close to the best value,
    so good solutions are protected (never below 10% of the maximum rate).
    """
    if parent_value < average or best <= average:
        return max_rate
    return max(0.1 * max_rate, max_rate * (best - parent_value) / (best - average))


def mutate(chromosome, limits, variant, rate, rng):
    """Mutate each gene with probability `rate` (0/1: flip the bit; unbounded: +1 or -1 copy)."""
    for i in range(len(chromosome)):
        if limits[i] > 0 and rng.random() < rate:
            if variant == "01":
                chromosome[i] = 1 - chromosome[i]
            else:
                chromosome[i] = min(limits[i], max(0, chromosome[i] + rng.choice((-1, 1))))
    return chromosome


def local_search(chromosome, items, capacity, limits, order, steps, rng):
    """Hill climbing (in place): swap one copy of item j for one copy of item i when this
    raises the value and still fits. Stops when no swap is found or after `steps` swaps."""
    n = len(items)
    weight = evaluate(chromosome, items)[0]
    for _ in range(steps):
        improved = False
        for _ in range(30):                                    # try 30 random swaps per step
            i, j = rng.randrange(n), rng.randrange(n)
            new_weight = weight - items[j]["weight"] + items[i]["weight"]
            if (i != j and chromosome[j] > 0 and chromosome[i] < limits[i]
                    and items[i]["value"] > items[j]["value"] and new_weight <= capacity):
                chromosome[j] -= 1
                chromosome[i] += 1
                weight = new_weight
                improved = True
                break
        if not improved:
            break
    return repair(chromosome, items, capacity, limits, order)  # fill room freed by the swaps


def solve_ma(items, capacity, variant="01", settings=None, seed=None, on_progress=None):
    """Solve a knapsack instance with the Memetic Algorithm.

    items: list of {"name", "weight" (int > 0), "value" (int >= 0)}; capacity: int > 0;
    variant: "01" or "unbounded"; settings: dict overriding DEFAULT_SETTINGS;
    seed: optional int (same seed = same run); on_progress(generation, best_value): optional.
    Returns {"quantities", "total_weight", "total_value", "generations_run"}.
    """
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("settings must be a dictionary.")
    s = dict(DEFAULT_SETTINGS)
    s.update(settings or {})
    check_input(items, capacity, variant, s)

    rng = random.Random(seed)
    n = len(items)
    pop_size = s["population_size"]
    base_rate = s["mutation_rate"] if s["mutation_rate"] is not None else 1 / n
    if variant == "01":
        limits = [1 if item["weight"] <= capacity else 0 for item in items]
    else:
        limits = [capacity // item["weight"] for item in items]
    order = sorted(range(n), key=lambda i: items[i]["value"] / items[i]["weight"], reverse=True)

    population = [new_individual(items, capacity, limits, order, rng) for _ in range(pop_size)]  # INITIALISE
    scores = [evaluate(c, items)[1] for c in population]                                         # EVALUATE
    best = max(range(pop_size), key=lambda k: scores[k])
    best_chromosome, best_value = population[best][:], scores[best]
    generations, stall = 0, 0

    while generations < s["max_generations"]:                                                    # REPEAT UNTIL
        if s["stagnation_limit"] is not None and stall >= s["stagnation_limit"]:
            break
        rate = base_rate
        if s["adaptive_rates"]:
            rate = min(1.0, base_rate * (1 + min(stall, 4)))  # adaptive: more mutation while stuck
        average, top = sum(scores) / pop_size, max(scores)
        ranked = sorted(range(pop_size), key=lambda k: scores[k], reverse=True)
        new_population = [population[k][:] for k in ranked[:s["elitism_count"]]]                 # elitism
        new_scores = [scores[k] for k in ranked[:s["elitism_count"]]]
        while len(new_population) < pop_size:
            p1 = select(population, scores, s["tournament_size"], rng)                           # 1 SELECT
            p2 = select(population, scores, s["tournament_size"], rng)
            cross_rate = s["crossover_rate"]
            if s["adaptive_rates"]:         # better parents are crossed less (protects good solutions)
                better = max(evaluate(p1, items)[1], evaluate(p2, items)[1])
                cross_rate = adaptive_crossover_rate(better, average, top, cross_rate)
            if rng.random() < cross_rate:                                                        # 2 RECOMBINE
                children = crossover(p1, p2, rng)
            else:
                children = (p1, p2)
            for child in children:
                child = mutate(child, limits, variant, rate, rng)                                # 3 MUTATE
                child = repair(child, items, capacity, limits, order)                            # 4 REPAIR
                if s["local_search"] and rng.random() < s["local_search_rate"]:                  # 5 LOCAL SEARCH
                    child = local_search(child, items, capacity, limits, order,
                                         s["local_search_steps"], rng)
                if len(new_population) < pop_size:                                               # 6 EVALUATE
                    new_population.append(child)
                    new_scores.append(evaluate(child, items)[1])
        population, scores = new_population, new_scores                                          # 7 SURVIVORS
        generations += 1
        best = max(range(pop_size), key=lambda k: scores[k])
        if scores[best] > best_value:
            best_chromosome, best_value, stall = population[best][:], scores[best], 0
        else:
            stall += 1
        if on_progress is not None:
            on_progress(generations, best_value)

    weight, value = evaluate(best_chromosome, items)
    return {"quantities": best_chromosome, "total_weight": weight,
            "total_value": value, "generations_run": generations}


def dp_optimum(items, capacity, variant):
    """Exact optimum by dynamic programming (used only to check the MA)."""
    best = [0] * (capacity + 1)
    for item in items:
        w, v = item["weight"], item["value"]
        cells = range(capacity, w - 1, -1) if variant == "01" else range(w, capacity + 1)
        for c in cells:
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]


def run_checks():
    """Compare the MA (and plain-GA mode) with DP, then check seed, progress and bad input."""
    for variant in ("01", "unbounded"):
        for n in (10, 30, 100):
            r = random.Random(n)
            items = [{"name": f"item{i}", "weight": r.randint(5, 40), "value": r.randint(10, 100)}
                     for i in range(n)]
            cap = sum(i["weight"] for i in items) // 2
            opt = dp_optimum(items, cap, variant)
            line = f"{variant:9s} n={n:3d} DP={opt}"
            for label, local in (("MA", True), ("GA mode", False)):
                res = solve_ma(items, cap, variant, {"local_search": local}, seed=1)
                assert res["total_weight"] <= cap
                assert res["total_weight"] == evaluate(res["quantities"], items)[0]
                assert res["total_value"] == evaluate(res["quantities"], items)[1]
                if variant == "01":
                    assert all(q in (0, 1) for q in res["quantities"])
                line += f" | {label}: {res['total_value']} (gap {100 * (opt - res['total_value']) / opt:.2f}%)"
            print(line)
    assert solve_ma(items, cap, "01", seed=5) == solve_ma(items, cap, "01", seed=5)
    calls = []
    solve_ma(items, cap, "01", {"max_generations": 5}, seed=1, on_progress=lambda g, v: calls.append(g))
    assert calls == [1, 2, 3, 4, 5]
    assert solve_ma(items, cap, "01", {"stagnation_limit": 10}, seed=1)["generations_run"] < 200
    for bad in ([], [{"name": "a", "weight": -1, "value": 1}], [{"name": "a", "weight": 1}]):
        try:
            solve_ma(bad, 10, "01")
            raise AssertionError("invalid items accepted")
        except ValueError as error:
            print("rejected:", error)
    one = [{"name": "a", "weight": 1, "value": 1}]
    for bad_settings in ({"population_size": "ten"}, {"crossover_rate": "high"},
                         {"local_search_steps": -1}, {"stagnation_limit": 0}, "fast"):
        try:
            solve_ma(one, 10, "01", bad_settings)
            raise AssertionError("invalid settings accepted")
        except ValueError as error:
            print("rejected:", error)
    assert solve_ma(tuple(items), cap, "01", seed=1)["total_weight"] <= cap   # tuples are accepted
    print("All checks passed.")


if __name__ == "__main__":
    run_checks()
