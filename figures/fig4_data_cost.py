"""Figure 4: data and cost. (a) edge groups before and after adding the 25 new groups, (b) time per configuration, (c) cumulative computing time."""
from common import *
import panels as pn

fig, axs = plt.subplots(1, 3, figsize=(W, 2.3), gridspec_kw=dict(wspace=0.95, width_ratios=[1.3, 0.95, 1.1]))
pn.cost_before_after_bars(axs[0]); pn.cost_time_per_config(axs[1]); pn.cost_cumulative(axs[2])
axs[1].tick_params(axis="x", labelsize=5.0)
for ax, k, dx in zip(axs, "abc", (-0.2, -0.28, -0.22)):
    panel_label(ax, f"({k})", dx=dx, dy=1.08)
save(fig, "fig4_data_cost")
