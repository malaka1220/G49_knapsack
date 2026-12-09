"""

Inputs  : items, capacity, variant ("01" or "unbounded"), settings, seed, on_progress
Outputs : quantities, total_weight, total_value, generations_run

How to run:
    python ga.py          run the correctness checks (GA vs exact DP)
    python ga.py time     measure run times for several instance sizes

How to use from another file (put this file next to it):
    from ga import solve_ga

Sections of this file, in order:
1. Shared definitions      constants, type checks, KnapsackProblem record
2. Input validation        readable error messages for the GUI
3. GA settings             settings record and its validation
4. Genetic operators       initialisation, selection, crossover, mutation, repair
5. The solver              the evolution loop: solve_ga(...)
6. Correctness checks      comparison with exact dynamic programming
7. Run-time check          timing for the "under 5 minutes" rule
"""

import random
import sys
import time
from dataclasses import dataclass, fields
from typing import Callable, Dict, List, Optional, Tuple



# 1. SHARED DEFINITIONS

VARIANT_01 = "01"
VARIANT_UNBOUNDED = "unbounded"
VALID_VARIANTS = (VARIANT_01, VARIANT_UNBOUNDED)


def is_int(x) -> bool:
    """Return True for real integers (bool is rejected, since True == 1)."""
    return isinstance(x, int) and not isinstance(x, bool)


def is_number(x) -> bool:
    """Return True for int or float values (bool is rejected)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


@dataclass(frozen=True)
class KnapsackProblem:
    """A validated knapsack instance in the form the algorithms work with.
    """

    weights: List[int]
    values: List[int]
    capacity: int
    variant: str
    max_copies: List[int]

    @classmethod
    def from_items(cls, items: List[Dict], capacity: int, variant: str) -> "KnapsackProblem":
        """
        Args:
            items: ordered list of dicts with keys "name", "weight", "value".
            capacity: knapsack capacity.
            variant: "01" or "unbounded".

        Returns:
            A KnapsackProblem.
        """
        weights = [item["weight"] for item in items]
        values = [item["value"] for item in items]
        if variant == VARIANT_01:
            max_copies = [1 if w <= capacity else 0 for w in weights]
        else:
            max_copies = [capacity // w for w in weights]
        return cls(weights, values, capacity, variant, max_copies)

    @property
    def item_count(self) -> int:
        """Number of item types in the instance."""
        return len(self.weights)

    def evaluate(self, chromosome: List[int]) -> Tuple[int, int]:
        """Compute (total_weight, total_value) of a list of quantities.

        Args:
            chromosome: quantity of each item, in input order.

        Returns:
            Tuple (total_weight, total_value).
        """
        total_weight = sum(q * w for q, w in zip(chromosome, self.weights))
        total_value = sum(q * v for q, v in zip(chromosome, self.values))
        return total_weight, total_value



# 2. INPUT VALIDATION


def validate_items(items: List[Dict]) -> None:
    """Check the item list against the agreed input format.

    Each item needs a non-empty name, a positive integer weight and a
    non-negative integer value.

    Args:
        items: ordered list of dicts with keys "name", "weight", "value".

    Raises:
        ValueError: describing the first problem found (with the item number).
    """
    if not isinstance(items, (list, tuple)) or len(items) == 0:
        raise ValueError("Please enter at least one item.")

    for position, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not {"name", "weight", "value"} <= item.keys():
            raise ValueError(f"Item {position} must have a name, a weight and a value.")
        if not str(item["name"]).strip():
            raise ValueError(f"Item {position} has an empty name.")
        if not is_int(item["weight"]) or item["weight"] <= 0:
            raise ValueError(f"Item {position}: weight must be a positive integer.")
        if not is_int(item["value"]) or item["value"] < 0:
            raise ValueError(f"Item {position}: value must be a non-negative integer.")


def validate_inputs(items: List[Dict], capacity: int, variant: str) -> None:
    """Validate a whole problem instance (items, capacity and variant).

    Args:
        items: ordered list of dicts with keys "name", "weight", "value".
        capacity: maximum total weight.
        variant: "01" or "unbounded".

    Raises:
        ValueError: with a readable message if anything is invalid.
    """
    validate_items(items)
    if not is_int(capacity) or capacity <= 0:
        raise ValueError("Capacity must be a positive integer.")
    if variant not in VALID_VARIANTS:
        raise ValueError('Variant must be "01" or "unbounded".')



# 3. GA SETTINGS


@dataclass
class GASettings:
    """Tunable parameters of one GA run.

    Attributes:
        population_size: number of chromosomes per generation (>= 2).
        max_generations: maximum number of generations to run (>= 1).
        crossover_rate: probability that two selected parents are crossed.
        mutation_rate: probability that a single gene is mutated. If None,
            1 / number_of_items is used (about one mutation per child).
        tournament_size: how many random chromosomes compete in one selection.
        elitism_count: number of best chromosomes copied unchanged each
            generation. Must be smaller than population_size.
        stagnation_limit: stop early after this many generations without any
            improvement of the best value. None means never stop early.
    """

    population_size: int = 100
    max_generations: int = 200
    crossover_rate: float = 0.8
    mutation_rate: Optional[float] = None
    tournament_size: int = 3
    elitism_count: int = 2
    stagnation_limit: Optional[int] = None

    @classmethod
    def from_dict(cls, settings: Optional[Dict]) -> "GASettings":
        """Build validated settings from the `settings` record of the interface.

        Unknown keys are ignored on purpose: the shared settings record may also
        hold MA-only keys (for example local-search settings).

        Args:
            settings: dictionary of settings, or None to use all defaults.

        Returns:
            A validated GASettings object.

        Raises:
            ValueError: if a value is out of range or has the wrong type.
        """
        if settings is None:
            settings = {}
        if not isinstance(settings, dict):
            raise ValueError("settings must be a dictionary.")

        known = {f.name for f in fields(cls)}
        config = cls(**{k: v for k, v in settings.items() if k in known})
        config.validate()
        return config

    def validate(self) -> None:
        """Check every setting and raise a clear error message if one is bad."""
        if not is_int(self.population_size) or self.population_size < 2:
            raise ValueError("population_size must be an integer >= 2.")
        if not is_int(self.max_generations) or self.max_generations < 1:
            raise ValueError("max_generations must be an integer >= 1.")
        if not is_number(self.crossover_rate) or not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must be a number between 0 and 1.")
        if self.mutation_rate is not None and (
            not is_number(self.mutation_rate) or not 0 <= self.mutation_rate <= 1
        ):
            raise ValueError("mutation_rate must be a number between 0 and 1.")
        if not is_int(self.tournament_size) or not (
            1 <= self.tournament_size <= self.population_size
        ):
            raise ValueError("tournament_size must be an integer between 1 and population_size.")
        if not is_int(self.elitism_count) or not (
            0 <= self.elitism_count < self.population_size
        ):
            raise ValueError("elitism_count must be an integer between 0 and population_size - 1.")
        if self.stagnation_limit is not None and (
            not is_int(self.stagnation_limit) or self.stagnation_limit < 1
        ):
            raise ValueError("stagnation_limit must be None or an integer >= 1.")



# 4. GENETIC OPERATORS


def random_individual(problem: KnapsackProblem, rng: random.Random) -> List[int]:
    """Create one random FEASIBLE chromosome.

    Items are visited in random order. Each one gets a random quantity between
    0 and the most that still fits, so no repair is needed at the start.

    Args:
        problem: the knapsack instance.
        rng: the run's random number generator.

    Returns:
        A feasible chromosome (list of quantities).
    """
    chromosome = [0] * problem.item_count
    remaining = problem.capacity
    order = list(range(problem.item_count))
    rng.shuffle(order)
    for i in order:
        limit = min(problem.max_copies[i], remaining // problem.weights[i])
        if limit > 0:
            quantity = rng.randint(0, limit)
            chromosome[i] = quantity
            remaining -= quantity * problem.weights[i]
    return chromosome


def tournament_select(
    population: List[List[int]], fitness: List[int], size: int, rng: random.Random
) -> List[int]:
    """Pick one parent: sample `size` random chromosomes and return the fittest.

    A bigger tournament means stronger selection pressure (faster convergence,
    less diversity).

    Args:
        population: current chromosomes.
        fitness: fitness of each chromosome (same order).
        size: number of competitors.
        rng: the run's random number generator.

    Returns:
        A copy of the winning chromosome.
    """
    competitors = rng.sample(range(len(population)), size)
    winner = max(competitors, key=lambda k: fitness[k])
    return population[winner][:]


def one_point_crossover(
    parent1: List[int], parent2: List[int], crossover_rate: float, rng: random.Random
) -> Tuple[List[int], List[int]]:
    """Cross two parents at one random cut point.

    With probability `crossover_rate` the children swap their tails after the
    cut point; otherwise they are plain copies of the parents.

    Args:
        parent1: first parent.
        parent2: second parent.
        crossover_rate: probability of performing the crossover.
        rng: the run's random number generator.

    Returns:
        Tuple (child1, child2) of new lists.
    """
    child1, child2 = parent1[:], parent2[:]
    if len(parent1) >= 2 and rng.random() < crossover_rate:
        cut = rng.randint(1, len(parent1) - 1)
        child1 = parent1[:cut] + parent2[cut:]
        child2 = parent2[:cut] + parent1[cut:]
    return child1, child2


def mutate(
    chromosome: List[int], problem: KnapsackProblem, mutation_rate: float, rng: random.Random
) -> None:
    """Mutate genes of a chromosome in place.

    Each gene mutates with probability `mutation_rate`:
- 0-1 variant: the bit is flipped (0 -> 1, 1 -> 0).
- Unbounded: half of the time the quantity moves by +1 or -1 (a small
      step that refines a solution), half of the time it jumps to a random
      value in its allowed range (which helps escape local optima).

    Args:
        chromosome: quantities, modified in place.
        problem: the knapsack instance (gives the gene upper bounds).
        mutation_rate: per-gene mutation probability.
        rng: the run's random number generator.
    """
    for i in range(len(chromosome)):
        upper = problem.max_copies[i]
        if upper == 0 or rng.random() >= mutation_rate:
            continue
        if problem.variant == VARIANT_01:
            chromosome[i] = 1 - chromosome[i]
        elif rng.random() < 0.5:
            chromosome[i] = min(upper, max(0, chromosome[i] + rng.choice((-1, 1))))
        else:
            chromosome[i] = rng.randint(0, upper)


def repair(chromosome: List[int], problem: KnapsackProblem, rng: random.Random) -> int:
    """Make a chromosome feasible by randomly removing items (in place).

    Idea: if the knapsack is too heavy, visit the chosen items in random order
    and take copies out until the weight fits. For each item only as many copies
    as are needed to cover the excess (rounded up) are removed, so this stays
    fast even when unbounded quantities are large. In the worst case everything
    is removed, so the result is always feasible.

    Args:
        chromosome: quantities, modified in place.
        problem: the knapsack instance.
        rng: the run's random number generator.

    Returns:
        The total weight after repair (always <= capacity).
    """
    total_weight = sum(q * w for q, w in zip(chromosome, problem.weights))
    if total_weight <= problem.capacity:
        return total_weight

    chosen = [i for i, q in enumerate(chromosome) if q > 0]
    rng.shuffle(chosen)
    for i in chosen:
        if total_weight <= problem.capacity:
            break
        excess = total_weight - problem.capacity
        copies_needed = -(-excess // problem.weights[i])  # ceiling division
        removed = min(chromosome[i], copies_needed)
        chromosome[i] -= removed
        total_weight -= removed * problem.weights[i]
    return total_weight



# 5. THE SOLVER


def create_initial_population(
    problem: KnapsackProblem, size: int, rng: random.Random
) -> Tuple[List[List[int]], List[int]]:
    
    """Create the first generation and its fitness values.

    Args:
        problem: the knapsack instance.
        size: population size.
        rng: the run's random number generator.

    Returns:
        Tuple (population, fitness), both lists of length `size`.
    """
    population = [random_individual(problem, rng) for _ in range(size)]
    fitness = [problem.evaluate(chromosome)[1] for chromosome in population]
    return population, fitness


def build_next_generation(
    population: List[List[int]],
    fitness: List[int],
    problem: KnapsackProblem,
    config: GASettings,
    mutation_rate: float,
    rng: random.Random,
) -> Tuple[List[List[int]], List[int]]:
    
    """Produce the next generation from the current one.

    Steps: (1) copy the elite chromosomes unchanged; (2) fill the rest with
    children made by tournament selection, one-point crossover, mutation and
    repair.

    Args:
        population: current chromosomes.
        fitness: fitness of each chromosome.
        problem: the knapsack instance.
        config: GA settings.
        mutation_rate: per-gene mutation probability actually used.
        rng: the run's random number generator.

    Returns:
        Tuple (next_population, next_fitness).
    """
    ranked = sorted(range(len(population)), key=lambda k: fitness[k], reverse=True)
    elite = ranked[: config.elitism_count]
    next_population = [population[k][:] for k in elite]
    next_fitness = [fitness[k] for k in elite]

    while len(next_population) < config.population_size:
        parent1 = tournament_select(population, fitness, config.tournament_size, rng)
        parent2 = tournament_select(population, fitness, config.tournament_size, rng)
        children = one_point_crossover(parent1, parent2, config.crossover_rate, rng)

        for child in children:
            if len(next_population) >= config.population_size:
                break
            mutate(child, problem, mutation_rate, rng)
            repair(child, problem, rng)  # keeps the child feasible
            next_population.append(child)
            next_fitness.append(problem.evaluate(child)[1])

    return next_population, next_fitness


def solve_ga(
    items: List[Dict],
    capacity: int,
    variant: str = VARIANT_01,
    settings: Optional[Dict] = None,
    seed: Optional[int] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    
    """Solve a knapsack instance with the genetic algorithm.

    Args:
        items: ordered list of dicts {"name": str, "weight": int, "value": int}.
        capacity: positive integer, maximum total weight.
        variant: "01" for 0-1 knapsack, "unbounded" for unbounded knapsack.
        settings: dict of GA settings (see GASettings). Missing keys use defaults.
        seed: optional integer so a randomised run can be repeated exactly.
        on_progress: optional function called once per generation as
            on_progress(generation, best_feasible_value_so_far).

    Returns:
        Dictionary with the agreed output fields:
            quantities      - one quantity per item, in input order
            total_weight    - combined weight (<= capacity)
            total_value     - combined value
            generations_run - number of generations actually completed

    Raises:
        ValueError: if the instance or the settings are invalid.
    """
    # Validate first so the GUI can show a clear message instead of crashing.
    validate_inputs(items, capacity, variant)
    config = GASettings.from_dict(settings)

    problem = KnapsackProblem.from_items(items, capacity, variant)
    mutation_rate = (
        config.mutation_rate if config.mutation_rate is not None else 1.0 / problem.item_count
    )

    # Private generator: same seed -> same run, global random state untouched.
    rng = random.Random(seed)

    population, fitness = create_initial_population(problem, config.population_size, rng)
    best_index = max(range(len(population)), key=lambda k: fitness[k])
    best_chromosome = population[best_index][:]
    best_value = fitness[best_index]

    generations_run = 0
    stagnant_generations = 0

    for generation in range(1, config.max_generations + 1):
        population, fitness = build_next_generation(
            population, fitness, problem, config, mutation_rate, rng
        )
        generations_run = generation

        # Track the best feasible solution found so far.
        generation_best = max(range(len(population)), key=lambda k: fitness[k])
        if fitness[generation_best] > best_value:
            best_value = fitness[generation_best]
            best_chromosome = population[generation_best][:]
            stagnant_generations = 0
        else:
            stagnant_generations += 1

        if on_progress is not None:
            on_progress(generation, best_value)

        # Optional early stop when nothing improves for a while.
        if config.stagnation_limit is not None and stagnant_generations >= config.stagnation_limit:
            break

    total_weight, total_value = problem.evaluate(best_chromosome)
    return {
        "quantities": best_chromosome,
        "total_weight": total_weight,
        "total_value": total_value,
        "generations_run": generations_run,
    }



# 6. CORRECTNESS CHECKS (GA vs exact dynamic programming)


def dp_optimum(items, capacity, variant):
    """Exact optimum value by dynamic programming (checker only).

    Args:
        items: list of item dicts.
        capacity: knapsack capacity.
        variant: "01" or "unbounded".

    Returns:
        The optimal total value.
    """
    best = [0] * (capacity + 1)
    for item in items:
        w, v = item["weight"], item["value"]
        # 0-1: go downwards so an item is used once. Unbounded: go upwards.
        rng = range(capacity, w - 1, -1) if variant == "01" else range(w, capacity + 1)
        for c in rng:
            best[c] = max(best[c], best[c - w] + v)
    return best[capacity]


def make_test_instance(n, seed):
    """Create a random instance with n items and capacity of half the weight sum."""
    r = random.Random(seed)
    items = [
        {"name": f"item{i}", "weight": r.randint(5, 40), "value": r.randint(10, 100)}
        for i in range(n)
    ]
    return items, sum(i["weight"] for i in items) // 2


def check_result(result, items, capacity, variant):
    """Assert that a result is consistent with the instance and the variant."""
    q = result["quantities"]
    assert len(q) == len(items), "one quantity per item, same order"
    assert all(isinstance(x, int) and x >= 0 for x in q)
    if variant == "01":
        assert all(x in (0, 1) for x in q)
    weight = sum(x * i["weight"] for x, i in zip(q, items))
    value = sum(x * i["value"] for x, i in zip(q, items))
    assert weight == result["total_weight"] <= capacity
    assert value == result["total_value"]


def run_correctness_checks():
    """Run feasibility, optimality-gap, reproducibility and validation checks."""
    for variant in ("01", "unbounded"):
        for n in (10, 30, 100):
            items, cap = make_test_instance(n, seed=n)
            result = solve_ga(
                items, cap, variant,
                settings={"population_size": 100, "max_generations": 300},
                seed=1,
            )
            check_result(result, items, cap, variant)
            opt = dp_optimum(items, cap, variant)
            gap = 100 * (opt - result["total_value"]) / opt
            print(f"{variant:9s} n={n:3d}  GA={result['total_value']:5d}  "
                  f"DP={opt:5d}  gap={gap:5.2f}%  gens={result['generations_run']}")

    # Same seed -> same result.
    items, cap = make_test_instance(30, 7)
    a = solve_ga(items, cap, "01", seed=42)
    b = solve_ga(items, cap, "01", seed=42)
    assert a == b, "seeded runs must repeat exactly"

    # Progress callback is called once per generation.
    calls = []
    solve_ga(items, cap, "01", {"max_generations": 5}, seed=1,
             on_progress=lambda g, v: calls.append((g, v)))
    assert [g for g, _ in calls] == [1, 2, 3, 4, 5]

    # Early stop reports the generations actually completed.
    r = solve_ga(items, cap, "01", {"max_generations": 500, "stagnation_limit": 10}, seed=1)
    assert r["generations_run"] < 500

    # Invalid input must raise a clear ValueError.
    bad_cases = [
        ([], 10, "01"),
        ([{"name": "a", "weight": -1, "value": 1}], 10, "01"),
        ([{"name": "a", "weight": 1, "value": 1}], 0, "01"),
        ([{"name": "a", "weight": 1, "value": 1}], 10, "bounded"),
        ([{"name": "a", "weight": 1}], 10, "01"),
    ]
    for bad_items, bad_cap, bad_variant in bad_cases:
        try:
            solve_ga(bad_items, bad_cap, bad_variant)
        except ValueError as error:
            print("OK  rejected:", error)
        else:
            raise AssertionError("invalid input was accepted")

    print("All checks passed.")



# 7. RUN-TIME CHECK


TIME_LIMIT_SECONDS = 300
SIZES = (10, 100, 500, 1000, 2000, 5000)
SETTINGS = {"population_size": 100, "max_generations": 200}


def make_timing_instance(item_count: int, seed: int):
    """Create a random instance whose capacity is half of the total weight.

    Args:
        item_count: number of item types.
        seed: seed so the same instance is produced every time.

    Returns:
        Tuple (items, capacity).
    """
    rng = random.Random(seed)
    items = [
        {"name": f"item{i}", "weight": rng.randint(5, 40), "value": rng.randint(10, 100)}
        for i in range(item_count)
    ]
    return items, sum(item["weight"] for item in items) // 2


def time_one_run(item_count: int, variant: str) -> float:
    """Time a single GA run.

    Args:
        item_count: number of item types.
        variant: "01" or "unbounded".

    Returns:
        Elapsed wall-clock time in seconds.
    """
    items, capacity = make_timing_instance(item_count, seed=item_count)
    start = time.perf_counter()
    solve_ga(items, capacity, variant, SETTINGS, seed=1)
    return time.perf_counter() - start


def run_time_check() -> None:
    """Print run times for every size and variant, flagging runs over the limit."""
    print(f"Settings: {SETTINGS}   limit: {TIME_LIMIT_SECONDS} s per run")
    print(f"{'variant':10s}{'items':>8s}{'time (s)':>12s}  status")
    for variant in ("01", "unbounded"):
        for size in SIZES:
            seconds = time_one_run(size, variant)
            status = "OK" if seconds < TIME_LIMIT_SECONDS else "OVER LIMIT"
            print(f"{variant:10s}{size:8d}{seconds:12.2f}  {status}")
            if seconds >= TIME_LIMIT_SECONDS:
                break  # larger sizes will only be slower



# Entry point

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "time":
        run_time_check()
    else:
        run_correctness_checks()