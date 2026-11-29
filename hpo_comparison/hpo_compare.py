# Comparison of search methods against the Optuna TPE search in ../FieldSurrogate/scripts/hpo_search.py (same data, same 10 validation groups,
# 2,500 epochs, ONE network per trial, same training script and same Julia environment as hpo_search.py). Groups 101-120 are never touched here.
# usage: python hpo_compare.py METHOD N_TRIALS CACHE.jld2     METHOD = random | grid     (resumable: state in <method>.db, every trial logged to trials_<method>.csv)
#   random: trial 0 = the reference settings (as in the TPE search), then random trials from the same search space, sampler seed 123
#   grid:   5 learning rates x 5 weight decays (25 trials, visited in random order), all other settings fixed at the reference
#           (width 128, 3 layers, 64 PCA shapes, GELU, batch 64); the reference itself is not a grid point
import optuna, subprocess, sys, os, time, csv, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = sys.argv[3]; VAL = "17,19,45,136,137,35,46,128,133,145"
PKG = os.path.abspath(os.path.join(HERE, "..", "FieldSurrogate"))
SCRIPT = os.path.join(PKG, "scripts", "train.jl")
BASE = dict(width=128, depth=3, k=64, act="gelu", lr=3e-3, wd=0.3, batch=64)
GRID = dict(width=[128], depth=[3], k=[64], act=["gelu"], batch=[64], lr=[1e-3, 10**-2.75, 10**-2.5, 10**-2.25, 1e-2], wd=[0.05, 0.05 * 20**0.25, 0.05 * 20**0.5, 0.05 * 20**0.75, 1.0])
METHOD = sys.argv[1]
def run_trial(trial_no, p):
    out = os.path.join(HERE, "runs_" + METHOD, f"trial_{trial_no:03d}"); t0 = time.time()
    cmd = ["julia", "--project=" + PKG, "--threads=4", SCRIPT, "--cache", CACHE, "--out-dir", out, "--test-groups", VAL, "--seeds", "1", "--curve", "0", "--epochs", "2500",
           "--width", str(p["width"]), "--depth", str(p["depth"]), "--k", str(p["k"]), "--act", p["act"], "--lr", repr(float(p["lr"])), "--wd", repr(float(p["wd"])), "--batch", str(p["batch"])]
    r = subprocess.run(cmd, capture_output=True, text=True); secs = time.time() - t0
    try:
        m = pd.read_csv(os.path.join(out, "test_metrics.csv")); e = m[m.model.str.startswith("ensemble")].iloc[0]
        val = float(e.rel_l2_mean); worst = float(e.rel_l2_max)
    except Exception:
        open(os.path.join(HERE, "runs_" + METHOD, f"trial_{trial_no:03d}.err.txt"), "w").write(r.stdout[-3000:] + "\n" + r.stderr[-3000:]); val, worst = float("nan"), float("nan")
    with open(os.path.join(HERE, f"trials_{METHOD}.csv"), "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0: w.writerow(["trial", *p.keys(), "val_mean_rel_l2", "val_max_rel_l2", "seconds"])
        w.writerow([trial_no, *p.values(), val, worst, round(secs)])
    print(f"trial {trial_no}: {p} -> {100*val:.3f} % ({secs:.0f} s)", flush=True); return val
def objective_random(trial):
    p = dict(width=trial.suggest_categorical("width", [64, 128, 256]), depth=trial.suggest_int("depth", 2, 4), k=trial.suggest_categorical("k", [32, 64, 96, 128]),
             act=trial.suggest_categorical("act", ["gelu", "tanh"]), lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True), wd=trial.suggest_float("wd", 0.05, 1.0, log=True),
             batch=trial.suggest_categorical("batch", [32, 64, 128]))
    v = run_trial(trial.number, p)
    if v != v: raise optuna.TrialPruned()
    return v
def objective_grid(trial):
    p = {k: trial.suggest_categorical(k, v) for k, v in GRID.items()}
    v = run_trial(trial.number, p)
    if v != v: raise optuna.TrialPruned()
    return v
if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "runs_" + METHOD), exist_ok=True); n = int(sys.argv[2]); optuna.logging.set_verbosity(optuna.logging.WARNING)
    if METHOD == "random": sampler, obj = optuna.samplers.RandomSampler(seed=123), objective_random
    elif METHOD == "grid": sampler, obj = optuna.samplers.GridSampler(GRID, seed=123), objective_grid
    else: raise SystemExit("METHOD must be random or grid")
    st = optuna.create_study(study_name="cmp_" + METHOD, storage=f"sqlite:///{os.path.join(HERE, METHOD + '.db')}", load_if_exists=True, direction="minimize", sampler=sampler)
    if METHOD == "random" and len(st.trials) == 0: st.enqueue_trial(BASE)   # trial 0 = reference, same as in the TPE search
    st.optimize(obj, n_trials=n)
    print("best", st.best_value, st.best_params)
