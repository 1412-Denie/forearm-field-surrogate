# Surrogate-based hyperparameter search (Optuna TPE) around the final script. One trial = train ONE network on the 65 training groups and score it
# on 10 fixed validation groups (cv15 folds 1 and 2: 17,19,45,136,137 and 35,46,128,133,145). Groups 101-120 are never touched here.
# usage: python hpo_search.py N_TRIALS CACHE.jld2      (resumable: state in hpo.db; every trial is also logged to trials.csv)
import optuna, subprocess, sys, os, time, csv, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); 
CACHE = sys.argv[2]; VAL = "17,19,45,136,137,35,46,128,133,145"
PKG = os.path.abspath(os.path.join(HERE, ".."))
SCRIPT = os.path.join(PKG, "scripts", "train.jl")
BASE = dict(width=128, depth=3, k=64, act="gelu", lr=3e-3, wd=0.3, batch=64)
def run_trial(trial_no, p):
    out = os.path.join(HERE, "runs", f"trial_{trial_no:03d}"); t0 = time.time()
    cmd = ["julia", "--project=" + PKG, "--threads=4", SCRIPT, "--cache", CACHE, "--out-dir", out, "--test-groups", VAL, "--seeds", "1", "--curve", "0", "--epochs", "2500",
           "--width", str(p["width"]), "--depth", str(p["depth"]), "--k", str(p["k"]), "--act", p["act"], "--lr", repr(p["lr"]), "--wd", repr(p["wd"]), "--batch", str(p["batch"])]
    r = subprocess.run(cmd, capture_output=True, text=True); secs = time.time() - t0
    try:
        m = pd.read_csv(os.path.join(out, "test_metrics.csv")); e = m[m.model.str.startswith("ensemble")].iloc[0]
        val = float(e.rel_l2_mean); worst = float(e.rel_l2_max)
    except Exception:
        open(os.path.join(HERE, "runs", f"trial_{trial_no:03d}.err.txt"), "w").write(r.stdout[-3000:] + "\n" + r.stderr[-3000:]); val, worst = float("nan"), float("nan")
    with open(os.path.join(HERE, "trials.csv"), "a", newline="") as f:
        w = csv.writer(f); 
        if f.tell() == 0: w.writerow(["trial", *p.keys(), "val_mean_rel_l2", "val_max_rel_l2", "seconds"])
        w.writerow([trial_no, *p.values(), val, worst, round(secs)])
    print(f"trial {trial_no}: {p} -> {100*val:.3f} % ({secs:.0f} s)", flush=True); return val
def objective(trial):
    p = dict(width=trial.suggest_categorical("width", [64, 128, 256]), depth=trial.suggest_int("depth", 2, 4), k=trial.suggest_categorical("k", [32, 64, 96, 128]),
             act=trial.suggest_categorical("act", ["gelu", "tanh"]), lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True), wd=trial.suggest_float("wd", 0.05, 1.0, log=True),
             batch=trial.suggest_categorical("batch", [32, 64, 128]))
    v = run_trial(trial.number, p); 
    if v != v: raise optuna.TrialPruned()
    return v
if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True); n = int(sys.argv[1]); optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name="nn_hpo", storage=f"sqlite:///{os.path.join(HERE, 'hpo.db')}", load_if_exists=True, direction="minimize", sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10))
    if len(st.trials) == 0: st.enqueue_trial(BASE)       # trial 0 = the current settings, scored with the same protocol (reference)
    st.optimize(objective, n_trials=n)
    print("best", st.best_value, st.best_params)
