"""Figure 1: framework. (a) pipeline, (b) geometry normalisation concept, (c) layer-wise radial map, (d) validation on the thinnest group.
Normalisation numbers (all from the project notes, see FINAL/figures/make_fig_normalisation.py and drafts/methods_normalization.tex):
  thinnest group Tm 9.7, Tf 0.52, Ts 0.65 mm -> R_real 23.37 mm; thickest Tm 25.4, Tf 2.41, Ts 1.84 mm -> R_real 42.15 mm;
  normalised Tm 17.5, Tf 1.5, Ts 1.25 mm -> R_norm 32.75 mm; bone outer radius 12.5 mm unchanged; common grid radius 32.65 mm;
  validation, thinnest group, 200 points x 31 electrode positions, direct COMSOL: unscaled contact 600/6200 pairs > 1 %, p95 1.98911 %, mean abs 0.92636 mV;
  scaled contact 0/6200, p95 0.06763 %, mean abs 0.05838 mV."""
import numpy as np
import matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Wedge
from common import *

RB = 12.5
NORM = dict(Tm=17.5, Tf=1.5, Ts=1.25)
THIN = dict(Tm=9.7, Tf=0.52, Ts=0.65)
THICK = dict(Tm=25.4, Tf=2.41, Ts=1.84)
GRID_R = 32.65
COL = dict(bone="#c9c9c9", muscle="#d98080", fat="#f2d36b", skin="#e8b98e")


def radii(t):
    r_m = RB + t["Tm"]; r_f = r_m + t["Tf"]
    return r_m, r_f, r_f + t["Ts"]


# ------------------------------------------------------------------ (a) pipeline
def pipeline(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#EAF4F6", ec=TEAL, fs=5.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h * (0.70 if sub else 0.5), title, ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
        if sub:
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)

    def arrow(x1, y1, x2, y2, ls="-", color=INK, lw=0.8):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0))

    ax.text(17.5, 38.8, "Data and fitting (once, training groups only)", fontsize=6.3, fontweight="bold", color=INK, va="center")
    y1, h = 24.0, 11.0
    box(17.5, y1, 17.0, h, "COMSOL", "75 groups x 31\nelectrode positions", fc="#F3F3F3", ec=GREY)
    box(38.0, y1, 17.5, h, "Normalisation", "every arm mapped to\none fixed arm", fc="#FBEBDC", ec=AMBER)
    box(59.0, y1, 18.0, h, "Common grid fields", "112,288 nodes, complex\n224,576 values")
    box(80.5, y1, 19.0, h, "PCA basis", "64 shapes + mean field\n(Gram matrix)")
    for a, b in ((34.5, 38.0), (55.5, 59.0), (77.0, 80.5)):
        arrow(a, y1 + h / 2, b, y1 + h / 2)
    ax.text(17.5, 21.6, "Prediction (any new tissue parameters)", fontsize=6.3, fontweight="bold", color=INK, va="center")
    y2 = 5.0
    box(17.5, y2, 14.5, h, "Scaling", "log10, then\nmin-max to [-1, 1]")
    box(35.5, y2, 19.0, h, "Network x 5", "3 x 128 neurons, GELU\n42,688 weights each", fc="#DDF0F3")
    box(58.0, y2, 13.0, h, "64 coeffs", "mean of the\n5 networks")
    box(74.5, y2, 25.0, h, "Field and nerve lines", "V = mean + basis x coeffs\nlines at z = 21 and 14 mm", fc="#FBEBDC", ec=AMBER)
    for a, b in ((32.0, 35.5), (54.5, 58.0), (71.0, 74.5)):
        arrow(a, y2 + h / 2, b, y2 + h / 2)
    # the same ten inputs go to COMSOL and to the network
    box(0.5, 11.0, 13.5, 16.0, "10 inputs", "9 tissue\nparameters +\nelectrode\nposition", fc="#F7F7F7", ec=INK, fs=4.8)
    arrow(14.6, 24.0, 17.0, 29.0, color=INK)
    arrow(14.6, 14.0, 17.0, 10.5, color=INK)
    ax.text(0.5, 9.0, "same inputs for COMSOL\nand for the network", fontsize=5.0, color=GREY, va="top", linespacing=1.2)
    # PCA basis to the network (training targets) and to the output
    arrow(94.0, y1 - 0.4, 94.0, y2 + h + 0.4, ls="--", color=GREY)
    ax.text(93.0, 20.2, "basis and\nmean field", fontsize=5.2, color=GREY, va="center", ha="right")
    arrow(82.0, y1 - 0.4, 52.0, y2 + h + 0.4, ls=":", color=GREY)
    ax.text(66.5, 22.6, "training targets", fontsize=5.2, color=GREY, va="center", ha="center")
    # the field and the nerve lines can also be read directly from the COMSOL fields; the network replaces this
    arrow(76.0, y1 - 0.4, 76.0, y2 + h + 0.4, ls="-", color=AMBER, lw=0.8)
    ax.text(75.0, 17.6, "direct read-out", fontsize=5.0, color=AMBER, va="center", ha="right")


# ------------------------------------------------------------------ (b) arms
def draw_arm(ax, t, cx, label, show_grid=True):
    r_m, r_f, r_s = radii(t)
    for r, c in ((r_s, COL["skin"]), (r_f, COL["fat"]), (r_m, COL["muscle"]), (RB, COL["bone"])):
        ax.add_patch(Wedge((cx, 0), r, 0, 180, facecolor=c, edgecolor="k", linewidth=0.35))
    if show_grid:
        if GRID_R > r_s:
            ax.add_patch(Wedge((cx, 0), GRID_R, 0, 180, width=GRID_R - r_s, facecolor="none", edgecolor="#b22222", hatch="////", linewidth=0.0))
        th = np.linspace(0, np.pi, 200)
        ax.plot(cx + GRID_R * np.cos(th), GRID_R * np.sin(th), color="k", ls="--", lw=0.7)
    ax.text(cx, -3.0, label, ha="center", va="top", fontsize=5.4)


def arms(ax):
    draw_arm(ax, THIN, 0, "real, thinnest\nR = 23.4 mm")
    draw_arm(ax, THICK, 72, "real, thickest\nR = 42.2 mm")
    draw_arm(ax, NORM, 152, "normalised (all groups)\nR = 32.75 mm")
    ax.set_xlim(-37, 190); ax.set_ylim(-21, 46); ax.set_aspect("equal"); ax.axis("off")
    leg = [mp.Patch(facecolor=COL["bone"], edgecolor="k", label="bone (unchanged)"), mp.Patch(facecolor=COL["muscle"], edgecolor="k", label="muscle"),
           mp.Patch(facecolor=COL["fat"], edgecolor="k", label="fat"), mp.Patch(facecolor=COL["skin"], edgecolor="k", label="skin"),
           mp.Patch(facecolor="none", edgecolor="#b22222", hatch="////", label="grid points without value"),
           plt.Line2D([0], [0], color="k", ls="--", lw=0.7, label="common grid, 32.65 mm")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=5.4, frameon=False, handlelength=1.2, columnspacing=0.8)


# ------------------------------------------------------------------ (c) radial map
def radial_map(ax):
    for t, name, c in ((THIN, "thinnest group", BLUE), (THICK, "thickest group", AMBER)):
        rm, rf, rs = radii(t); nm, nf, ns = radii(NORM)
        ax.plot([0, RB, rm, rf, rs], [0, RB, nm, nf, ns], "-o", color=c, ms=2.2, lw=1.2, label=name)
    ax.plot([0, 45], [0, 45], color=GREY, ls=":", lw=0.7); ax.text(36, 31, "identity", fontsize=5.5, color=GREY, rotation=40)
    ax.axhline(radii(NORM)[2], color="k", lw=0.4, ls="--")
    ax.set_xlabel("real radius (mm)"); ax.set_ylabel("normalised radius (mm)")
    ax.legend(fontsize=5.6, frameon=False, loc="lower right"); ax.text(15, 6.5, "bone: map = identity", fontsize=5.5, color=GREY)
    ax.grid(alpha=0.25); ax.set_xlim(0, 45); ax.set_ylim(0, 36)


# ------------------------------------------------------------------ (d) validation bars
def validation(subgs, fig):
    rows = [("pairs above 1 % (of 6200)", (600, 0), "{:.0f}"), ("95th percentile error (%)", (1.98911, 0.06763), "{:.3f}"), ("mean absolute error (mV)", (0.92636, 0.05838), "{:.3f}")]
    axs = []
    for i, (ttl, vals, fmt) in enumerate(rows):
        a = fig.add_subplot(subgs[i + 1, 0]); axs.append(a)
        a.barh([1, 0], vals, color=[GREY, BLUE], height=0.6); a.set_yticks([1, 0])
        a.set_yticklabels(["unscaled", "scaled"] if i == 0 else ["", ""], fontsize=5.8)
        a.set_xlim(0, max(vals) * 1.5); a.tick_params(axis="x", labelsize=5.2)
        for y, v in zip([1, 0], vals):
            a.text(v + max(vals) * 0.03, y, fmt.format(v), va="center", fontsize=5.8)
        a.set_title(ttl, fontsize=6.0, loc="left", pad=1.5)
    return axs


def layers_before_after(subspec, fig):
    cg = subspec.subgridspec(2, 1, hspace=1.35)
    cols = [COL["muscle"], COL["fat"], COL["skin"]]
    first = None
    for i, (t, name) in enumerate(((THIN, "thinnest group"), (THICK, "thickest group"))):
        ax = fig.add_subplot(cg[i, 0]); first = first or ax
        real = [RB] + list(radii(t)); norm = [RB] + list(radii(NORM))
        for y, edges in ((1, real), (0, norm)):
            ax.barh(y, 1.0, left=RB - 1.0, height=0.36, color=COL["bone"], edgecolor="k", lw=0.35)
            for k in range(3):
                ax.barh(y, edges[k + 1] - edges[k], left=edges[k], height=0.36, color=cols[k], edgecolor="k", lw=0.35)
        for k in range(1, 4):
            ax.plot([real[k], norm[k]], [0.82, 0.18], color=GREY, lw=0.5)
        ax.set_yticks([1, 0]); ax.set_yticklabels(["real", "normalised"], fontsize=5.6)
        centres = [(RB - 1.0 + RB) / 2] + [(norm[k] + norm[k + 1]) / 2 for k in range(3)]
        xs_lab = [15.2, 21.5, 33.0, 41.0]      # v10: labels moved so that none touches the axis or a leader line
        thick_norm = ["bone", "muscle %g mm" % NORM["Tm"], "fat %g mm" % NORM["Tf"], "skin %g mm" % NORM["Ts"]]
        for c, xl, nm_ in zip(centres, xs_lab, thick_norm):
            yl = {"bone": -1.25, "muscle": -0.62, "fat": -1.25, "skin": -0.62}[nm_.split()[0]]
            ax.annotate(nm_, xy=(c, -0.19), xytext=(xl, yl), ha="center", va="center", fontsize=5.2, arrowprops=dict(arrowstyle="-", lw=0.4, color=INK, shrinkA=0, shrinkB=0))
        ax.set_xlim(RB - 1.2, 44); ax.set_ylim(-1.55, 1.4); ax.tick_params(axis="x", labelsize=5.4)
        ax.set_title("%s: muscle %.1f mm,\nfat %.2f mm, skin %.2f mm" % (name, t["Tm"], t["Tf"], t["Ts"]), fontsize=5.2, loc="left", pad=2)
        if i == 1:
            ax.set_xlabel("radius from the arm axis (mm)", fontsize=6)
    return first


fig = plt.figure(figsize=(W, 5.3))
outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.10)
axp = fig.add_subplot(outer[0]); pipeline(axp)
bot = outer[1].subgridspec(1, 3, width_ratios=[2.35, 1.3, 1.0], wspace=0.36)
axb = fig.add_subplot(bot[0]); arms(axb); axb.set_anchor('C')
axc = layers_before_after(bot[1], fig)
dgs = bot[2].subgridspec(4, 1, height_ratios=[0.35, 1, 1, 1], hspace=1.0)
axh = fig.add_subplot(dgs[0, 0]); axh.axis("off")
axh.text(0.0, 0.2, "(d) thinnest group, surface nerve, direct COMSOL", fontsize=6.3, fontweight="bold", ha="left", va="bottom", transform=axh.transAxes)
validation(dgs, fig)
panel_label(axp, "(a)", dx=-0.005, dy=0.99)
panel_label(axb, "(b)", dx=-0.01, dy=0.99); panel_label(axc, "(c)", dx=-0.62, dy=1.12)
save(fig, "fig1_framework")
