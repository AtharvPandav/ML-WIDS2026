# WiDS 6.0 — Week 1 code

**Roll number configured:** `25B0904` 

This project contains NumPy implementations and a reproducible experiment runner for Assignment 1 Parts A, C and D. It does not include the required report PDF. The Part B prediction must be written and committed by you before you run the experiments; a pre-created ZIP cannot honestly manufacture that chronological Git evidence.

## Setup

Python 3.9+ is recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_assignment.py
```

The runner uses your roll-number-seeded data from `wids_data.py` and writes `results.json`. It prints the Part A/C/D measurements.

## Notebook

Open `notebooks/week1_validation.ipynb` and run all cells from the project root. It contains the core derivations, experiments, and plots.

## Files

- `wids_data.py`: supplied deterministic data generator.
- `mylib/utils.py`: stable sigmoid, central finite-difference gradient check, bias helper.
- `mylib/linear.py`: least-squares, ridge, mean half-MSE, gradient descent.
- `mylib/logistic.py`: binary logistic regression with stable loss and optional L2.
- `run_assignment.py`: reproducible assignment experiment runner.
- `AI_LOG.md`: transparent record of AI assistance; edit it to reflect what you actually reviewed and understood.
