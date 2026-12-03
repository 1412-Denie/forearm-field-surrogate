# Field simulation for sensory nerve stimulation at the forearm using neural networks

Code for the paper "Field Simulation for Sensory Nerve Stimulation at the Forearm Using Neural Networks" (Denishkumar Maniya, Trier University of Applied Sciences).

A principal component basis of 64 field shapes and a small neural network predict the electric potential of a layered forearm model from nine tissue parameters and the electrode position. The training data come from COMSOL Multiphysics (Electric Currents, 2 kHz). The network replaces the solver for new tissue parameters inside the sampled ranges.

## Contents

| Folder | What it holds |
|---|---|
| `FieldSurrogate/` | Julia package with the training, prediction and test code (PCA basis, network, cross-validation, nerve-line read-out) and the Optuna search driver. Start here. |
| `hpo_comparison/` | Scripts and trial logs of the hyperparameter-search comparison: surrogate search (TPE), random search and a 5 x 5 grid (25 trainings each). |
| `figures/` | Scripts that draw the four figures of the paper, with the small data files they need. |
| `data/` | Tissue parameters of all 95 groups, with block, use and sampling method. |
| `comsol/` | Global parameters of the original COMSOL model (ranges, geometry, applied current of 1 mA). |

## Quick start

Julia 1.10 or newer (the paper results used 1.10.5 on a cluster and 1.12 on a laptop).

```bash
cd FieldSurrogate
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
```

The tests need no data. They check that the PCA basis is orthonormal, that the input scaling lies in [-1, 1], that the network has 42,688 parameters and that the nerve-line sampling is correct.

Training, cross-validation and prediction are described in `FieldSurrogate/README.md`.

## Hyperparameter search

`FieldSurrogate/scripts/hpo_search.py` runs the surrogate search with Optuna (TPE, ten start trials: the reference setting as trial 0 and nine random draws, then model-guided trials). `hpo_comparison/hpo_compare.py` runs the random search and the grid with the same budget of 25 trainings (usage: `python hpo_compare.py random|grid 25 CACHE.jld2`); the grid covers learning rate and weight decay only and does not contain the reference setting. The logs of the runs in the paper are in `hpo_comparison/` (`trials_tpe.csv`, `trials_random.csv`, `trials_grid.csv`).

## Figures

`figures/fig1_framework.py` to `fig4_data_cost.py` draw the paper figures. They expect the folder layout of the project and the result files listed in `figures/README.md`, which are not part of this repository.

## Not included

COMSOL models and exports, the data caches (about 112,000 grid nodes per configuration) and the trained networks are not part of this repository because of their size.
