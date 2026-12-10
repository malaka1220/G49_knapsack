# G49 Project 14 - Knapsack Problem (GA & Memetic Algorithm)

Group 49 implementation for Project 14, solving the Knapsack Problem using a Genetic Algorithm (GA) and a Memetic Algorithm (MA), along with evaluation metrics, benchmark experiments, and a graphical user interface.

## Project Structure

- `src/knapsack.py` - Knapsack problem definition, item/capacity handling, and evaluation helpers
- `src/ga.py` - Genetic Algorithm implementation
- `src/ma.py` - Memetic Algorithm implementation (GA with greedy repair, local search, and optional adaptive rates)
- `src/metrics.py` - Evaluation metrics and statistical/summary helpers
- `src/experiments.py` - Experiment and benchmark runner
- `src/gui.py` - Graphical user interface
- `src/main.py` - Main entry point
- `data/` - Dataset files
- `requirements.txt` - Python dependencies
- `UserManual.pdf` - User manual and usage instructions

## Setup

1. Ensure Python 3.10+ is installed.
2. Install dependencies: `pip install -r requirements.txt`

## How to Run

Run from the `G49_knapsack` directory:

- Main entry point: `python src/main.py`
- GUI: `python src/gui.py`
- Experiments: `python src/experiments.py`
