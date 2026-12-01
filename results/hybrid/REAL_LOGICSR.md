# LogicSR-Core v1: does peeling hurt on ordinary (AND/OR/NOT) logic?

Per output: random 50% of truth-table rows train, 50% test. Mean test accuracy (%).

| suite | labels | outputs | peel_front | peel | peel_front_noxor | tree | gboost | logistic | peel exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AN | clean | 450 | 94.83 | 94.92 | 94.87 | 95.41 | 90.36 | 91.18 | 241/450 |
| AN | noisy | 450 | 85.53 | 83.03 | 85.63 | 83.74 | 83.00 | 85.29 | 139/450 |
| ANO | clean | 450 | 94.21 | 94.06 | 94.21 | 94.73 | 90.32 | 91.10 | 276/450 |
| ANO | noisy | 450 | 85.19 | 82.54 | 85.69 | 83.44 | 83.09 | 85.37 | 140/450 |
| BBM | clean | 139 | 98.92 | 99.01 | 98.92 | 99.10 | 94.18 | 98.03 | 130/139 |
| BBM | noisy | 139 | 89.71 | 87.98 | 89.70 | 88.32 | 87.75 | 91.62 | 30/139 |
| IWLS | clean | 478 | 86.28 | 86.61 | 84.59 | 82.08 | 81.28 | 79.56 | 231/478 |
| ALL |  | 2556 | 89.73 | 88.79 | 89.53 | 88.45 | 86.15 | 87.33 | 1187/2556 |
