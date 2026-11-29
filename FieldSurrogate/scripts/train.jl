# Command-line entry of the package. Example:
#   julia --project=. --threads=4 scripts/train.jl --cache CACHE.jld2 --out-dir RESULTS --test-groups 125,130,135,140,145 --curve 0
# Options: see the header of src/core.jl (for example --cv-folds 15 --seeds 2 --act gelu --width 128 --depth 3 --k 64 --lr 0.0031 --wd 0.10).
using FieldSurrogate
FieldSurrogate.main(ARGS)
