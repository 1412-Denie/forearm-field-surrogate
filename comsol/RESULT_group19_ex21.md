# Result: fixed contact factor against per-group factor, group 19, ex = 21 mm (2026-11-25)

Model: Block_04.mph (copy), group 19 (Tm 25.017, Tf 1.875, Ts 0.970 mm; R_real 40.36 mm). Factor A = 32.75/23.37 = 1.4014 (as exported), factor B = 32.75/40.36 = 0.8114 (per-group). Group 19 is 1.73 times over-scaled; the largest ratio in blocks 1 to 10 is 1.80 (group 2).
Files: grp19_A (run A) and grp19_B (run B), both common-grid exports of 112,288 points (H:\common_grid.txt), COMSOL 6.4.0.429, exported 2026-11-25. Script: `compare_common_grid.py`.

## Check: run A against the data cache (group 19, ex 21)
Whole field complex relative L2 error 0.0021 %; nerve lines 0.0021 % (surface) and 0.0038 % (deep). Run A reproduces the training data, so the parameters were entered correctly.

## Run A against run B (effect of the fixed factor)
| | complex relative L2 error | median pointwise | p95 pointwise | maximum pointwise | mean abs error |
|---|---|---|---|---|---|
| whole field | 1.895 % | 0.012 % | 0.122 % | 39.8 % | 0.040 mV |
| surface nerve line (z = 21 mm) | 0.458 % | 0.308 % | 0.676 % | 0.698 % | 0.264 mV |
| deep nerve line (z = 14 mm) | 0.172 % | 0.152 % | 0.231 % | 0.232 % | 0.099 mV |

Where the difference sits (share of the squared difference of the whole field, relative L2 error inside the layer):
- bone: 0.01 %, 0.05 %
- muscle: 10.2 %, 0.73 %
- fat: 65.6 %, 4.45 %
- skin: 24.2 %, 4.15 %
- within 5 mm axially of the electrode centre: 89.3 % of the squared difference; within 10 mm: 97.5 %.
- 579 of 112,070 points differ by more than 1 %. The largest relative differences (21 to 40 %) are at r = 31.4 to 32.3 mm (fat and skin), 1 to 4 mm axially from the electrode centre.

## Reading
- Nerve lines: below 1 % (p95 0.68 % surface, 0.23 % deep). By the plan (COMSOL_test_contact_scale_plan.md): state the fixed factor as a limit with the measured effect.
- Whole field: 1.9 %, concentrated in the fat and skin under and next to the electrode. This is larger than the mean network error (0.59 %), but it is a difference between two COMSOL models (fixed against per-group contact), not network error.
- One group and one electrode position only. The control (small arm, factor ratio 1.06) is expected to be much smaller.
