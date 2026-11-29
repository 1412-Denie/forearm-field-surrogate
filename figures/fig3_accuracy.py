"""Figure 3: data and accuracy. (a) per-group error, (b) nerve voltage typical / corner / difficult group (held out), (c) potential on the two nerve lines for the thinnest and the thickest muscle,
(d) independent groups, (e) the 75 training groups inside the parameter ranges."""
from common import *
import panels as pn

tuned_csv = HERE / "nerve_profiles_tuned.csv"
nerve_csv = tuned_csv if tuned_csv.exists() else FINAL / "figures" / "nerve_profiles.csv"
print("nerve profiles from:", nerve_csv.name, "(final settings)" if tuned_csv.exists() else "(OLD reference settings, placeholder)")

fig = plt.figure(figsize=(W, 3.95))
outer = fig.add_gridspec(2, 1, hspace=0.80)
row1 = outer[0].subgridspec(1, 2, width_ratios=[1.3, 2.0], wspace=0.30)
bgs = row1[1].subgridspec(1, 3, wspace=0.62)
row2 = outer[1].subgridspec(1, 3, width_ratios=[0.95, 0.8, 1.5], wspace=1.2)
a = fig.add_subplot(row1[0]); b = [fig.add_subplot(bgs[i]) for i in range(3)]
c = fig.add_subplot(row2[0]); d = fig.add_subplot(row2[1]); e = fig.add_subplot(row2[2])
pn.acc_per_group(a); pn.acc_nerve_three(b, nerve_csv); pn.acc_nerve_thin_thick(c); pn.acc_independent(d); pn.acc_data_overview(e)
panel_label(a, "(a)", dx=-0.17, dy=1.10); panel_label(b[0], "(b)", dx=-0.45, dy=1.10)
panel_label(c, "(c)", dx=-0.20, dy=1.10); panel_label(d, "(d)", dx=-0.30, dy=1.10); panel_label(e, "(e)", dx=-0.86, dy=1.10)
save(fig, "fig3_accuracy")
