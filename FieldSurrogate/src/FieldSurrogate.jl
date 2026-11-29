# FieldSurrogate: PCA basis + coefficient network for the voltage field of the forearm model (thesis code, packaged 2026-11-01).
# The code in core.jl is the training script `experiments/nn_fulldom_final_act.jl` (identical copy; the script's own command-line entry is not run when loaded as a module).
module FieldSurrogate
include("core.jl")
export fit_pca, project, features, build_mlp, train_mlp, predict_fields, nerve_operator, nerve_voltage, run_split, field_metrics, main
end
