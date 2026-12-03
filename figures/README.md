# Figure scripts

`fig1_framework.py`, `fig2_design.py`, `fig3_accuracy.py` and `fig4_data_cost.py` draw the four figures of the paper. Panel code is in `panels.py`, the common style in `common.py`. `export_nerve_thin_thick.py` writes `nerve_thin_thick.csv` from the data cache.

The scripts read result files of the project (listed below). Those files and the data cache are not part of this repository.

| Figure | Panel | Content | Data file |
|---|---|---|---|
| 1 | a | pipeline, same ten inputs for COMSOL and the network | none (schematic) |
| 1 | b, c | normalisation: real and normalised arms, layer thicknesses in mm | constants in the header of `fig1_framework.py` |
| 1 | d | validation of the contact scaling, thinnest group | numbers in the header of `fig1_framework.py` |
| 2 | a | mean error against the number of PCA shapes | rank sweep and component results |
| 2 | b | activation functions over the 75 training groups (15-round test), paired t-test | per-group errors of GELU, tanh and ReLU |
| 2 | c | search methods at 25 trainings each | `hpo_comparison/trials_tpe.csv`, `trials_random.csv`, `trials_grid.csv` |
| 2 | d | weight decay in the group-wise test | cross-validation results at weight decay 0.30, 0.20 and 0.10 |
| 3 | a | error per group, group-wise test | per-group results |
| 3 | b | COMSOL against network along the surface nerve line, with zoom | `nerve_profiles_tuned.csv` |
| 3 | c | potential on the two nerve lines, thinnest and thickest muscle | `nerve_thin_thick.csv` |
| 3 | d | 20 independent groups, reference and final settings | test results of groups 101 to 120 |
| 3 | e | the 75 training groups, relative to the mean of each parameter | data cache |
| 4 | a | error of five edge groups before and after adding 20 groups | edge-group results |
| 4 | b, c | time per configuration and cumulative cost | runtime table |

`render_comsol_tables.py` renders the appendix tables (global parameters, transformed tensors, electrode contact) from a saved COMSOL model file (`.mph`, read as a zip archive). It needs the model file, which is not part of this repository.
