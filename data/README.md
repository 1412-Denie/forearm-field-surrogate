# Tissue groups

`groups_and_parameters.csv` holds the nine tissue parameters of all 95 groups, one row per group.

- A **group** is one set of the nine tissue parameters.
- A **configuration** is one group at one electrode position. Each group has 31 positions (0 to 30 mm in steps of 1 mm).
- A **block** is five groups that were solved and exported together (155 configurations).

| Blocks | Groups | `chosen_by` | Use |
|---|---|---|---|
| 1 to 10 | 1 to 50 | `latin_hypercube` | training |
| 11 to 14 | 101 to 120 | `separate_test_set` (middle of the ranges) | independent test, never used for training |
| 15 to 19 | 121 to 145 | `farthest_point_addition` | training |

| Column | Meaning | Unit |
|---|---|---|
| `skin_thickness_mm`, `fat_thickness_mm`, `muscle_thickness_mm` | real layer thicknesses | mm |
| `sigma_skin_S_per_m`, `sigma_fat_S_per_m` | conductivity of skin and fat | S/m |
| `sigma_muscle_parallel_S_per_m`, `sigma_muscle_perpendicular_S_per_m` | muscle conductivity along and across the fibres | S/m |
| `eps_r_fat`, `eps_r_skin` | relative permittivity of fat and skin | none |

The simulated fields are not part of this repository.
