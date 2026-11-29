# FieldSurrogate

Julia package with the code of the thesis surrogate: a PCA basis (64 field shapes) fitted on the training groups, and a small network (3 hidden layers of 128 neurons, GELU) that predicts the 64 coefficients from the nine tissue parameters and the electrode position. The voltage field is rebuilt as mean field plus basis times coefficients, and nerve lines are read from it.

`src/core.jl` is the training script `experiments/nn_fulldom_final_act.jl` (an identical copy). Data caches and trained models are not part of the package.

## Install
Julia 1.10 or newer (written with 1.12.7; the RPTU runs used 1.10.5). In this folder:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Test (about one minute)
```bash
julia --project=. test/runtests.jl
```
The tests check: the PCA basis is orthonormal and reproduces rank-K data, the input scaling lies in [-1, 1], the network has 42,688 trainable parameters (weights and biases), and the nerve-line sampling is exact for a linear field.

## Data format
A JLD2 cache with `X` (10 × n: Ts, Tf, Tm, sigma_skin, sigma_fat, sigma_muscle_par, sigma_muscle_perp, eps_fat, eps_skin, ex), `Y` (224,576 × n: real part over imaginary part at 112,288 grid nodes), `groups` (group number per configuration, 31 configurations per group) and `grid` (3 × 112,288).

## Train and test
```bash
julia --project=. --threads=4 scripts/train.jl --cache CACHE.jld2 --out-dir RESULTS --test-groups 125,130,135,140,145 --curve 0
```
Hold out every group once (15 rounds): add `--cv-folds 15 --seeds 2` instead of `--test-groups`. Train on all groups: `--test-groups none`. Final settings of the thesis: `--width 128 --depth 3 --k 64 --act gelu --lr 0.0031 --wd 0.10 --batch 64 --epochs 2500`.

## Predict
```julia
using FieldSurrogate
V = predict_fields("RESULTS/final_model.jld2", params9, ex)    # params9: 9 × n, ex: length n; returns 224,576 × n
```

## Optimiser (Python)
`scripts/hpo_search.py` drives the Julia training with Optuna (TPE): `python scripts/hpo_search.py N_TRIALS CACHE.jld2`. It needs Python with `optuna` and `pandas`. Python is only the search loop; every trial is a Julia run.

## Notes
- The group partition of a cross-validation depends on the Julia version (the random shuffle differs); use `--folds-file` to reuse a stored partition.
- Runs are reproducible when the seeds are fixed (a repeated trial gave the identical error).
- Versions: the thesis results were produced with Julia 1.10.5 (cluster) and 1.12 (laptop) using Lux 1.31.4, Zygote 0.7.12 and Optimisers 0.4.8. `Manifest.toml` of this package was resolved with Julia 1.12.7 and may contain newer package versions, so numbers can differ slightly in the last digits. The tests (`julia --project=. test/runtests.jl`) check the PCA, the input features, the network size and the nerve-line sampling.
