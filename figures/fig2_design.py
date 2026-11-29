"""Figure 2: design choices (as in the approved four-figure plan): (a) PCA rank, (b) activation, (c) search methods at equal budget, (d) weight decay.
The comparison with the direct-output network is not a panel any more; it is a sentence in the Results (earlier runs, weight decay not active)."""
from common import *
import panels as pn

fig = plt.figure(figsize=(W, 3.6))
gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.42)
axs = {"a": fig.add_subplot(gs[0, 0]), "b": fig.add_subplot(gs[0, 1]), "c": fig.add_subplot(gs[1, 0]), "d": fig.add_subplot(gs[1, 1])}
pn.design_rank(axs["a"]); pn.design_activation(axs["b"]); pn.design_search(axs["c"]); pn.design_weight_decay(axs["d"])
for k, ax in axs.items():
    panel_label(ax, f"({k})", dx=-0.12, dy=1.10)
save(fig, "fig2_design")
