# Result: fixed contact factor against per-group factor, group 31, ex = 21 mm (Block_07)

Group 31: Tm 24.738, Tf 1.980, Ts 1.635 mm; R_real 40.85 mm. Factor A = 1.4014 (as exported), factor B = 32.75/40.85 = 0.8017. Fixed factor is 1.75 times too large (largest arm of the 50 groups).
Files: grp31_A, grp31_B (common-grid exports, 112,288 points, 112,064 with a value). Script: compare_common_grid.py.

## Run A against the data cache
Whole field 0.010 % complex relative L2 error; nerve lines 0.0085 % (surface) and 0.0084 % (deep). Run A reproduces the training data.

## Run A against run B
| | complex relative L2 error | median | p95 | max | mean abs error |
|---|---|---|---|---|---|
| whole field | 1.546 % | 0.015 % | 0.135 % | 27.4 % | 0.040 mV |
| surface line (z = 21 mm) | 0.482 % | 0.338 % | 0.701 % | 0.720 % | 0.286 mV |
| deep line (z = 14 mm) | 0.184 % | 0.167 % | 0.241 % | 0.243 % | 0.108 mV |

Group 19 for comparison: whole field 1.89 %, surface 0.458 % (p95 0.676 %), deep 0.172 % (p95 0.231 %).
