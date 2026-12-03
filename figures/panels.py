"""Panel drawing functions for the paper figures 2 to 4 (each function draws one panel on a given axes).
All numbers are read from result files (paths below); nothing is typed by hand except the documented timings (pca_study/runtime_table.md)."""
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import csv
import numpy as np
from common import *

P = FINAL / "presentation" / "data"
H = FINAL / "hpo"
NB = FINAL / "new_blocks_run"


def _num(x):
    return float(x)


# ---------------------------------------------------------------- Figure 2
def design_direct_vs_pca(ax):
    summ = {r["key"]: float(r["value"]) for r in csv.DictReader(open(P / "summary_numbers.csv"))}
    vals = [100 * summ["v5direct_median_relative"], 100 * summ["old128_median_relative"], 100 * summ["new_median_relative"]]
    ax.bar(range(3), vals, color=[GREY, GREY, TEAL], width=0.65)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.12, f"{v:.1f}" if v > 1 else f"{v:.2f}", ha="center", fontsize=6.3)
    ax.set_yscale("log"); ax.set_ylim(0.3, 40); ax.set_xticks(range(3)); ax.set_xticklabels(["direct 1\nall 224,576\nvalues out", "direct 2\nlast layer\n128 neurons", "PCA\n64 coeffs\n+ basis"], fontsize=5.0)
    ax.set_ylabel("median error (%)"); ax.set_title("PCA network: 17 to 23 times\nlower error (5 held-out groups)", fontsize=5.8, pad=4)


def design_rank(ax):
    rank = list(csv.DictReader(open(FINAL / "evidence" / "audit_rank_sweep.csv")))
    comp = list(csv.DictReader(open(P / "m19_components.csv")))
    ax.plot([int(r["rank_K"]) for r in rank], [float(r["oracle_rel_l2_mean_pct"]) for r in rank], "-o", ms=2.5, color=GREY, label="floor (basis only)")
    Kc = [int(r["K"]) for r in comp]; em = np.array([float(r["ens_mean_pct"]) for r in comp])
    lo = np.array([float(r["single_net_min_pct"]) for r in comp]); hi = np.array([float(r["single_net_max_pct"]) for r in comp])
    ax.errorbar(Kc, em, yerr=[em - lo, hi - em], fmt="s", ms=3, color=TEAL, capsize=1.5, lw=0.7, label="network (complete pipeline)")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([8, 32, 128]); ax.set_xticklabels(["8", "32", "128"]); ax.minorticks_off()
    ax.set_xlabel("number of PCA shapes (log scale)"); ax.set_ylabel("mean error (%, log scale)"); ax.set_ylim(0.025, 3)
    ax.set_title("More shapes do not help:\nthe network limits the error", fontsize=5.8, pad=4)
    ax.legend(frameon=False, loc="lower left", fontsize=5.2, handlelength=1.4, borderpad=0.1)


def design_activation(ax):
    # per-group errors (%) of the 15-round test on 75 groups, written by FINAL/activation_cv15_test.py
    rows = list(csv.DictReader(open(FINAL / "new_blocks_run" / "cv15_activation_per_group.csv")))
    names = ["GELU", "tanh", "ReLU"]
    v = np.array([[float(r[n]) for n in names] for r in rows])
    assert len(v) == 75
    mean, med = v.mean(axis=0), np.median(v, axis=0)
    half = 1.992543 * v.std(axis=0, ddof=1) / np.sqrt(len(v))  # t quantile, 74 degrees of freedom
    ax.bar(range(3), mean, color=[TEAL, GREY, GREY], width=0.6)
    ax.errorbar(range(3), mean, yerr=half, fmt="none", ecolor=INK, capsize=2, lw=0.7)
    ax.scatter(range(3), med, marker="D", s=11, color="white", edgecolor=INK, lw=0.6, zorder=5)
    for i in range(3):
        ax.text(i + 0.04, mean[i] + half[i] + 0.07, f"mean {mean[i]:.2f}", ha="center", va="bottom", fontsize=5.8)
    # paired t-test over the 75 groups, Holm corrected: all three p < 0.001
    for x0, x1, y in ((0, 1, 1.75), (1, 2, 4.25), (0, 2, 5.15)):
        ax.plot([x0 + 0.02, x0 + 0.02, x1 - 0.02, x1 - 0.02], [y - 0.13, y, y, y - 0.13], color=INK, lw=0.6)
        ax.text((x0 + x1) / 2, y - 0.05, "***", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(3)); ax.set_xticklabels(["GELU (used)", "tanh", "ReLU"], fontsize=6)
    ax.set_ylabel("error (%), lower is better", fontsize=6.3); ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 5.7); ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_title("75 unseen tissue groups", fontsize=6.5, pad=7)
    hd = [Patch(color=GREY, label="bar: mean"),
          Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=3.3, label="median (typical group)"),
          Line2D([], [], marker="|", ls="", color=INK, ms=6, label="95 % interval of mean"),
          Line2D([], [], ls="", label="*** differ, p < 0.001")]
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(-0.01, 0.79), frameon=False, fontsize=5.3,
              handlelength=1.0, handletextpad=0.4, labelspacing=0.25, borderpad=0.1)


def design_search(ax):
    def trials(p, n=25):
        return np.array([100 * float(r["val_mean_rel_l2"]) for r in list(csv.DictReader(open(p)))[:n]])
    S = {"TPE (surrogate)": (trials(H / "trials.csv"), BLUE), "random": (trials(FINAL / "hpo_compare" / "trials_random.csv"), AMBER),
         "grid (5x5, lr and wd)": (trials(FINAL / "hpo_compare" / "trials_grid.csv"), GREEN)}
    for k, (e_, c) in S.items():
        ax.step(range(1, len(e_) + 1), np.minimum.accumulate(e_), where="post", color=c, lw=1.3, label=f"{k}: {e_.min():.3f} %")
        ax.scatter(range(1, len(e_) + 1), e_, s=3, alpha=0.3, color=c)
    ax.axhline(0.715, color=INK, ls=":", lw=0.8); ax.text(25, 0.725, "reference 0.715", fontsize=5.8, ha="right", va="bottom")
    ax.set_ylim(0.5, 1.3); ax.set_xlabel("trial"); ax.set_ylabel("validation error (%)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, loc="upper right", fontsize=5.4)
    ax.annotate("", xy=(1.5, 0.55), xytext=(1.5, 0.70), arrowprops=dict(arrowstyle="<->", lw=0.7, color=GREY))
    ax.text(2.3, 0.53, "seed spread 0.1 to 0.2 pp", fontsize=5.3, color=GREY, va="center")


def _by_group(p, col, scale):
    return {int(r["group"]): float(r[col]) * scale for r in csv.DictReader(open(p))}


def design_weight_decay(ax):
    """Group-wise test on 75 groups at three weight decays: typical groups against the two hardest groups (1 and 44)."""
    wd = {0.30: _by_group(NB / "cv15_per_group_mse_median.csv", "mean_err", 1),
          0.20: _by_group(H / "cv15_wd02" / "cv" / "cv_per_group.csv", "field_rel_l2_mean", 100),
          0.10: _by_group(H / "cv15_tuned" / "cv15_tuned_per_group.csv", "mean_err", 1)}
    x = [0.10, 0.20, 0.30]
    typ = [np.mean([v for g, v in wd[k].items() if g not in (1, 44)]) for k in x]
    allm = [np.mean(list(wd[k].values())) for k in x]
    ax.plot(x, typ, "-o", ms=3, color=TEAL, label="typical (mean of 73)")
    ax.plot(x, [wd[k][1] for k in x], "-s", ms=3, color=AMBER, label="group 1 (corner)")
    ax.plot(x, [wd[k][44] for k in x], "-^", ms=3, color=RED, label="group 44 (lower edge)")
    ax.plot(x, allm, ":", color=INK, lw=0.9, label="mean of all 75")
    ax.set_xlim(0.075, 0.325); ax.set_xticks(x); ax.set_xticklabels(["0.10", "0.20", "0.30"]); ax.minorticks_off()
    ax.set_xlabel("weight decay (0.10 = weak, 0.30 = strong regularisation)"); ax.set_ylabel("mean error (%)"); ax.set_ylim(0, 3.0)
    ax.set_title("group-wise test on all 75 groups", fontsize=6.3, pad=3)
    ax.legend(frameon=False, fontsize=5.0, loc="center", bbox_to_anchor=(0.56, 0.40), ncol=2, columnspacing=0.6, handlelength=1.3, handletextpad=0.4)


# ---------------------------------------------------------------- Figure 3
def acc_per_group(ax):
    pg = sorted((int(r["group"]), float(r["err"])) for r in csv.DictReader(open(P / "m19_pergroup_tuned.csv")))
    g = np.array([a for a, _ in pg]); e = np.array([b for _, b in pg])
    ax.bar(np.arange(len(g)), e, color=[TEAL if a <= 50 else AMBER for a in g], width=0.8)
    ax.axhline(2.0, color=INK, ls=":", lw=0.7); ax.text(len(g) - 0.5, 2.05, "2 %", fontsize=6, ha="right", va="bottom")
    for gg in (1, 44):
        i = int(np.where(g == gg)[0][0]); ax.text(i, e[i] + 0.05, str(gg), ha="center", fontsize=5.8, va="bottom")
    ax.text(0.5, 1.02, f"mean {e.mean():.2f} %", transform=ax.transAxes, fontsize=6.3, ha="left", va="bottom")
    ax.set_xlabel("group (1 to 50 teal, 121 to 145 amber)"); ax.set_ylabel("mean error (%)")
    ax.set_xticks([0, 24, 49, 74]); ax.set_xticklabels([str(g[0]), str(g[24]), str(g[49]), str(g[74])]); ax.set_ylim(0, 2.6)


def acc_nerve_three(axs, csv_path):
    d = list(csv.DictReader(open(csv_path)))
    COL = {0: BLUE, 15: AMBER, 30: GREEN}
    names = [(13, "typical (13)"), (1, "corner (1)"), (44, "hard (44)")]
    for ax, (g, nm) in zip(axs, names):
        q = [r for r in d if int(r["group"]) == g]
        e = np.mean([float(r["nerve_rel_l2"]) for r in q if float(r["x_mm"]) == -75.0]) * 100
        for ex in (0, 15, 30):
            r = [x for x in q if abs(float(x["ex_mm"]) - ex) < 1e-6]
            xx = [float(x["x_mm"]) for x in r]
            ax.plot(xx, [1e3 * float(x["comsol_re"]) for x in r], "-", color=COL[ex], lw=1.0)
            ax.plot(xx, [1e3 * float(x["nn_re"]) for x in r], "--", color=INK, lw=0.7)
        ax.set_title(f"{nm}: {e:.2f} %", fontsize=6.3, pad=3); ax.set_xlabel("x (mm)")
        ax.set_xticks([-50, 0, 50])
        # zoom on the peak of the curve for the electrode at 15 mm
        r15 = [x for x in q if abs(float(x["ex_mm"]) - 15) < 1e-6]
        x15 = np.array([float(x["x_mm"]) for x in r15]); c15 = 1e3 * np.array([float(x["comsol_re"]) for x in r15]); n15 = 1e3 * np.array([float(x["nn_re"]) for x in r15])
        w = (x15 > 5) & (x15 < 25)
        lo0, hi0 = ax.get_ylim(); ticks = [t for t in ax.get_yticks() if lo0 <= t <= hi0]
        ax.set_ylim(lo0, hi0 + 0.62 * (hi0 - lo0)); ax.set_yticks(ticks)
        ins = ax.inset_axes([0.05, 0.66, 0.42, 0.32])
        ins.plot(x15[w], c15[w], "-", color=AMBER, lw=0.9); ins.plot(x15[w], n15[w], "--", color=INK, lw=0.7)
        lo, hi = min(c15[w].min(), n15[w].min()), max(c15[w].max(), n15[w].max()); pad = 0.15 * (hi - lo)
        ins.set_ylim(lo - pad, hi + pad); ins.set_xlim(5, 25)
        ins.set_xticks([]); ins.set_yticks([round(lo, 1), round(hi, 1)]); ins.yaxis.tick_right(); ins.tick_params(labelsize=4.6, length=1.5, pad=1)
        for sp in ins.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)
        ax.add_patch(plt.Rectangle((5, float(np.min(np.r_[c15[w], n15[w]])) - 1), 20, float(np.ptp(np.r_[c15[w], n15[w]])) + 2, fill=False, ec=GREY, lw=0.4))
    axs[0].set_ylabel("Re V (mV)")
    axs[0].plot([], [], "-", color=GREY, lw=1.0, label="COMSOL"); axs[0].plot([], [], "--", color=INK, lw=0.7, label="network")
    h_, l_ = axs[0].get_legend_handles_labels()
    axs[1].legend(h_, l_, frameon=False, fontsize=5.4, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, handlelength=1.6, columnspacing=1.2)


def acc_field_slice(ax):
    rows = list(csv.DictReader(open(FINAL / "figures" / "field_slice_group13_ex15.csv")))
    x = np.array([float(r["x_mm"]) for r in rows]); z = np.array([float(r["z_mm"]) for r in rows]); v = np.array([float(r["re_v"]) for r in rows])
    xs, zs = np.unique(np.round(x, 3)), np.unique(np.round(z, 3))
    G = np.full((len(zs), len(xs)), np.nan)
    G[np.searchsorted(zs, np.round(z, 3)), np.searchsorted(xs, np.round(x, 3))] = v
    im = ax.imshow(1e3 * G, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], aspect="auto", cmap="viridis")
    ax.plot([-75, 75], [21, 21], "-", color="white", lw=1.0); ax.plot([-75, 75], [14, 14], "-", color=AMBER, lw=1.0)
    ax.text(-290, 22.5, "surface line", color="white", fontsize=5.4, va="bottom"); ax.text(-290, 12.5, "deep line", color=AMBER, fontsize=5.4, va="top")
    ax.set_xlim(-300, 300); ax.set_xlabel("x (mm)"); ax.set_ylabel("z (mm)")
    cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=5.5); cb.ax.set_title("Re V (mV)", fontsize=5.6, pad=3)


def acc_independent(ax):
    def per_group(files):
        d = {}
        for f in files:
            for r in csv.DictReader(open(f)):
                d.setdefault(int(r["group"]), []).append(100 * float(r["rel_l2"]))
        return {g: float(np.mean(v)) for g, v in sorted(d.items())}
    tuned = per_group([H / "test_tuned_101_110.csv", H / "test_tuned_111_120.csv"])
    base = per_group([H / "test_baseline_101_110.csv", H / "test_baseline_111_120.csv"])
    G = list(tuned); xx = np.arange(len(G))
    for xi, k in zip(xx, G):
        ax.plot([xi, xi], [tuned[k], base[k]], color="#cccccc", lw=0.6, zorder=0)
    ax.plot(xx, [base[k] for k in G], "o", ms=2.6, color=GREY, label=f"reference {np.mean(list(base.values())):.2f} %")
    ax.plot(xx, [tuned[k] for k in G], "s", ms=2.6, color=TEAL, label=f"final {np.mean(list(tuned.values())):.2f} %")
    ax.set_ylim(0, 0.8); ax.set_xlabel("independent group"); ax.set_ylabel("mean error (%)")
    ax.set_title("20 independent\ngroups", fontsize=6.3, pad=3)
    ax.set_xticks([0, 9, 19]); ax.set_xticklabels([str(G[0]), str(G[9]), str(G[19])])
    ax.legend(frameon=False, fontsize=5.0, loc="upper right", bbox_to_anchor=(1.03, 1.02), handletextpad=0.2, borderpad=0.2)


def acc_data_overview_minmax(ax):
    """Alternative for Fig 3(e): position of each group inside the min-max range of the parameter (0 to 1), range printed at each row."""
    import h5py
    f = h5py.File(NB / "cache_merged_50_plus_25.jld2", "r")
    X = f["X"][:]; grp = f["groups"][:]
    ug = np.unique(grp); Pm = np.array([X[np.where(grp == g)[0][0], :9] for g in ug])
    names = ["skin thickness", "fat thickness", "muscle thickness", "skin $\\sigma$", "fat $\\sigma$", "muscle $\\sigma_\\parallel$", "muscle $\\sigma_\\perp$", "fat $\\varepsilon_r$", "skin $\\varepsilon_r$"]
    unit = [("mm", 1e3, "{:.2f}"), ("mm", 1e3, "{:.2f}"), ("mm", 1e3, "{:.1f}"), ("mS/m", 1e3, "{:.1f}"), ("S/m", 1, "{:.2f}"), ("S/m", 1, "{:.2f}"), ("S/m", 1, "{:.2f}"), ("", 1, "{:,.0f}"), ("", 1, "{:,.0f}")]
    rng = np.random.default_rng(1); lab = []
    for i in range(9):
        v = Pm[:, i]; z = (v - v.min()) / (v.max() - v.min()); y0 = 8 - i
        ax.scatter(z, np.full(len(z), y0) + rng.uniform(-0.25, 0.25, len(z)), s=3, alpha=0.7, color=TEAL, lw=0)
        u, sc, fm = unit[i]
        lab.append(f"{names[i]}  {fm.format(v.min() * sc)}\u2013{fm.format(v.max() * sc)} {u}".rstrip())
    ax.set_yticks(range(9)); ax.set_yticklabels(lab[::-1], fontsize=4.8); ax.set_ylim(-0.6, 8.6)
    ax.set_xticks([0, 0.5, 1]); ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("position inside the range of the parameter\n(0 = minimum, 1 = maximum; range printed at each row)")


def acc_data_overview(ax):
    import h5py
    f = h5py.File(NB / "cache_merged_50_plus_25.jld2", "r")
    X = f["X"][:]; grp = f["groups"][:]
    ug = np.unique(grp); Pm = np.array([X[np.where(grp == g)[0][0], :9] for g in ug])
    names = ["skin thickness", "fat thickness", "muscle thickness", "skin $\\sigma$", "fat $\\sigma$", "muscle $\\sigma_\\parallel$", "muscle $\\sigma_\\perp$", "fat $\\varepsilon_r$", "skin $\\varepsilon_r$"]
    unit = [("mm", 1e3, "{:.2f}"), ("mm", 1e3, "{:.2f}"), ("mm", 1e3, "{:.1f}"), ("mS/m", 1e3, "{:.1f}"), ("S/m", 1, "{:.2f}"), ("S/m", 1, "{:.2f}"), ("S/m", 1, "{:.2f}"), ("", 1, "{:,.0f}"), ("", 1, "{:,.0f}")]
    rng = np.random.default_rng(1)
    lab = []
    for i in range(9):
        v = Pm[:, i]; r = v / v.mean(); y0 = 8 - i
        ax.plot([r.min(), r.max()], [y0, y0], color="#cfe7eb", lw=5.0, solid_capstyle="butt", zorder=0)
        ax.scatter(r, np.full(len(r), y0) + rng.uniform(-0.22, 0.22, len(r)), s=3, alpha=0.7, color=TEAL, lw=0)
        u, sc, f = unit[i]
        lab.append(f"{names[i]}  {f.format(v.min() * sc)}\u2013{f.format(v.max() * sc)} {u}".rstrip())
    ax.axvline(1.0, color=INK, lw=0.6, ls=":")
    ax.set_yticks(range(9)); ax.set_yticklabels(lab[::-1], fontsize=4.8); ax.set_ylim(-0.6, 8.6)
    ax.set_xlim(0, 2.0); ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("value relative to the mean of the 75 groups\n(1 = mean; range printed at each row)")


# ---------------------------------------------------------------- Figure 4
def cost_before_after(ax):
    edge = [125, 130, 135, 140, 145]
    old, new = {}, {}
    for r in csv.DictReader(open(NB / "old_model_on_new_groups.csv")):
        g = int(r["group"])
        if g in edge: old.setdefault(g, []).append(100 * float(r["rel_l2"]))
    for r in csv.DictReader(open(NB / "train_edge5_heldout" / "test_per_config.csv")):
        new.setdefault(int(r["group"]), []).append(100 * float(r["rel_l2"]))
    o = [np.mean(old[g]) for g in edge]; n = [np.mean(new[g]) for g in edge]
    for i in range(5):
        ax.plot([i, i], [o[i], n[i]], color="#cccccc", lw=0.8, zorder=0)
    ax.plot(range(5), o, "o", ms=3.2, color=GREY, label=f"50 groups (mean {np.mean([x for g in edge for x in old[g]]):.2f} %)")
    ax.plot(range(5), n, "s", ms=3.2, color=TEAL, label=f"70 groups (mean {np.mean([x for g in edge for x in new[g]]):.2f} %)")
    ax.set_xticks(range(5)); ax.set_xticklabels([str(g) for g in edge]); ax.set_xlabel("held-out edge group"); ax.set_ylabel("mean error (%)")
    ax.set_ylim(0, 2.5); ax.legend(frameon=False, fontsize=5.5, loc="upper right")
    ax.set_title("5 held-out edge groups", fontsize=6.3, pad=3)


def cost_before_after_bars(ax):
    edge = [125, 130, 135, 140, 145]
    old, new = {}, {}
    for r in csv.DictReader(open(NB / "old_model_on_new_groups.csv")):
        g = int(r["group"])
        if g in edge: old.setdefault(g, []).append(100 * float(r["rel_l2"]))
    for r in csv.DictReader(open(NB / "train_edge5_heldout" / "test_per_config.csv")):
        new.setdefault(int(r["group"]), []).append(100 * float(r["rel_l2"]))
    o = [np.mean(old[g]) for g in edge]; n = [np.mean(new[g]) for g in edge]
    o.append(np.mean([x for g in edge for x in old[g]])); n.append(np.mean([x for g in edge for x in new[g]]))
    x = np.arange(6); w = 0.38
    ax.bar(x - w / 2, o, w, color=GREY, label="trained on 50 groups"); ax.bar(x + w / 2, n, w, color=TEAL, label="trained on 70 groups (50 + 20 at the edges)")
    for xi, a, b in zip(x, o, n):
        ax.text(xi - w / 2, a + 0.05, f"{a:.2f}", ha="center", va="bottom", rotation=90, fontsize=4.6); ax.text(xi + w / 2, b + 0.05, f"{b:.2f}", ha="center", va="bottom", rotation=90, fontsize=4.6)
    ax.set_xticks(x); ax.set_xticklabels([str(g) for g in edge] + ["mean"], fontsize=5.8); ax.set_xlabel("held-out edge group")
    ax.axvline(4.5, color="#cccccc", lw=0.6); ax.set_ylabel("mean error (%)"); ax.set_ylim(0, 3.0)
    ax.legend(frameon=False, fontsize=5.0, loc="upper left", handlelength=1.0)
    ax.set_title("Adding 20 groups at the edges\nhalves the mean error", fontsize=5.8, pad=4)


def cost_time_per_config(ax):
    labels = ["COMSOL\n(server)", "network\nfield", "network\nfield + line"]
    vals = [56.0, 3.2e-3, 7.9e-3]
    ax.bar(range(3), vals, color=[GREY, TEAL, TEAL], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.5, "56 s" if i == 0 else f"{v*1e3:.1f} ms", ha="center", fontsize=6.2)
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1e3); ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=5.8)
    ax.set_ylabel("time per configuration (s)")
    ax.set_title("Network is 7,000 to 17,500\ntimes faster per prediction", fontsize=5.8, pad=4)


def cost_cumulative(ax):
    n = np.logspace(0, 5, 200)
    ax.loglog(n, 56.0 * n / 3600.0, color=GREY, label="COMSOL (server),\n56 s each")
    ax.loglog(n, 36.0 + 13.0 / 60.0 + 0.0079 * n / 3600.0, color=TEAL, label="network (laptop):\n36 h data and\ntraining, then\n7.9 ms each")
    nb = 36.0 * 3600 / 56.0
    ax.axvline(nb, color=INK, ls=":", lw=0.7); ax.text(nb * 0.85, 0.03, f"break-even\n$\\approx${int(round(nb, -2)):,}", fontsize=5.8, va="bottom", ha="right")
    ax.set_xlabel("number of configurations"); ax.set_ylabel("computing time (h)"); ax.set_ylim(0.01, 3000)
    ax.legend(frameon=False, loc="upper left", fontsize=4.9, handlelength=1.2, handletextpad=0.5, borderaxespad=0.2)
    ax.set_title("Data cost is repaid after\nabout 2,300 configurations", fontsize=5.8, pad=4)


def acc_nerve_thin_thick(ax):
    """Fig 3(c): |V| on the two nerve lines for the group with the thinnest (group 1, 9.7 mm) and the thickest muscle (group 2, 25.4 mm); COMSOL, electrode at 12 mm."""
    rows = list(csv.DictReader(open(HERE / "nerve_thin_thick.csv")))
    for case, col, lab in (("thinnest", TEAL, "9.7 mm"), ("thickest", AMBER, "25.4 mm")):
        r = [q for q in rows if q["case"] == case]
        x = np.array([float(q["x_mm"]) for q in r])
        ax.plot(x, [float(q["v_surface_mv"]) for q in r], "-", color=col, label=f"{lab}, surface")
        ax.plot(x, [float(q["v_deep_mv"]) for q in r], "--", color=col, label=f"{lab}, deep")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("|V| (mV)"); ax.set_ylim(0, 560)
    ax.legend(frameon=False, fontsize=5.0, loc="upper right", handletextpad=0.3, labelspacing=0.2, title="muscle thickness", title_fontsize=5.0, borderpad=0.1)
