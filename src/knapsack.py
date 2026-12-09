"""Shared helpers for the 0/1 and unbounded knapsack solvers."""

VARIANT_01 = "01"
VARIANT_UNBOUNDED = "unbounded"
VALID_VARIANTS = (VARIANT_01, VARIANT_UNBOUNDED)


def validate_inputs(items, capacity, variant):
    """Raise ValueError if the items, capacity, or variant are invalid."""
    if not isinstance(items, (list, tuple)) or not items:
        raise ValueError("Please enter at least one item.")

    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not {"name", "weight", "value"} <= item.keys():
            raise ValueError(f"Item {number} must have a name, a weight and a value.")

        name = item["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Item {number}: name must be non-empty text.")
        if type(item["weight"]) is not int or item["weight"] <= 0:
            raise ValueError(f"Item {number}: weight must be a positive integer.")
        if type(item["value"]) is not int or item["value"] < 0:
            raise ValueError(f"Item {number}: value must be a non-negative integer.")

    if type(capacity) is not int or capacity <= 0:
        raise ValueError("Capacity must be a positive integer.")
    if variant not in VALID_VARIANTS:
        raise ValueError('Variant must be "01" or "unbounded".')


def quantity_limits(weights, capacity, variant):
    """Return the maximum number of copies allowed for each item."""
    if variant == VARIANT_01:
        return [int(weight <= capacity) for weight in weights]
    if variant == VARIANT_UNBOUNDED:
        return [capacity // weight for weight in weights]
    raise ValueError('Variant must be "01" or "unbounded".')


def evaluate(quantities, weights, values):
    """Return total weight and value for quantities in the original item order."""
    if len(quantities) != len(weights) or len(quantities) != len(values):
        raise ValueError("Provide one quantity, weight, and value per item.")

    total_weight = 0
    total_value = 0
    for quantity, weight, value in zip(quantities, weights, values):
        total_weight += quantity * weight
        total_value += quantity * value

    return total_weight, total_value