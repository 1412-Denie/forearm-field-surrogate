| Method | Trials | Best val. error (%) | Found at trial | Width | Layers | PCA k | Act. | lr | wd | Batch |
|---|---|---|---|---|---|---|---|---|---|---|
| Optuna TPE | 25 | 0.635 | 12 | 128 | 3 | 64 | gelu | 0.0031 | 0.102 | 64 |
| Random search | 25 | 0.554 | 18 | 256 | 3 | 96 | gelu | 0.0016 | 0.189 | 32 |
| Grid search (lr x wd) | 25 | 0.609 | 8 | 128 | 3 | 64 | gelu | 0.0032 | 0.106 | 64 |
