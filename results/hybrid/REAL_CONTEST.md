# IWLS 2020 under the contest rules (AIG, at most 5,000 AND gates)

100 benchmarks. Every answer is an AIG (results/hybrid/aig/*.aag), simulated on the 6,400 test minterms. Tree sizes chosen on the validation set; no templates, no test-set use.

| category | peel-and-learn | decision tree (same rules) | mean gates (peel) |
|---|---:|---:|---:|
| adder (2 MSBs) | 99.22 | 75.71 | 2237 |
| divider / remainder MSB | 89.75 | 89.75 | 232 |
| multiplier (MSB, middle bit) | 75.64 | 59.97 | 597 |
| comparator | 99.51 | 98.40 | 2732 |
| square root (LSB, middle bit) | 62.89 | 62.89 | 733 |
| PicoJava outputs | 91.01 | 91.08 | 199 |
| MCNC i10 outputs | 98.12 | 98.13 | 130 |
| other MCNC + symmetric | 89.62 | 82.80 | 367 |
| MNIST pair classification | 94.51 | 94.47 | 332 |
| CIFAR-10 pair classification | 66.72 | 66.72 | 127 |
| **all** | 86.70 | 81.99 | 769 |

## Against the 2020 teams (average test accuracy, same 100 benchmarks, same gate limit)

| entry | accuracy |
|---|---:|
| Team 1 (winner) | 88.69 |
| Team 7 | 87.50 |
| Team 8 | 87.32 |
| Team 3 | 87.25 |
| **peel-and-learn (this work)** | 86.70 |
| Team 2 | 85.95 |
| Team 9 | 84.65 |
| Team 4 | 84.64 |
| Team 5 | 84.08 |
| Team 10 | 80.25 |
| Team 6 | 62.40 |

Team numbers are from Rai et al. 2021 (arXiv 2012.02530), Table III; the top teams used hand-written function templates for arithmetic benchmarks, this entry does not.

## Per benchmark where the two differ by more than 1 point

| function | category | n | peel | tree | gates (peel) | branch |
|---|---|---:|---:|---:|---:|---|
| ex00 | adder (2 MSBs) | 32 | 99.88 | 60.92 | 1083 | exact circuit (xor-peel(S=[15, 31])) |
| ex01 | adder (2 MSBs) | 32 | 99.78 | 98.38 | 728 | exact circuit (threshold-only) |
| ex02 | adder (2 MSBs) | 64 | 99.75 | 54.64 | 2187 | exact circuit (xor-peel(S=[31, 63])) |
| ex03 | adder (2 MSBs) | 64 | 99.75 | 98.25 | 1820 | exact circuit (threshold-only) |
| ex04 | adder (2 MSBs) | 128 | 99.41 | 50.34 | 3677 | exact circuit (xor-peel(S=[63, 127])) |
| ex05 | adder (2 MSBs) | 128 | 99.50 | 98.17 | 3135 | exact circuit (threshold-only) |
| ex06 | adder (2 MSBs) | 256 | 98.89 | 49.81 | 2579 | exact circuit (xor-peel(S=[127, 255])) |
| ex08 | adder (2 MSBs) | 512 | 98.00 | 50.08 | 1166 | exact circuit (xor-peel(S=[255, 511])) |
| ex21 | multiplier (MSB, middle bit) | 16 | 99.92 | 80.72 | 101 | peeled 3 congruence(s) + tree |
| ex23 | multiplier (MSB, middle bit) | 32 | 100.00 | 93.39 | 3 | exact circuit (peel(polarity=1)) |
| ex25 | multiplier (MSB, middle bit) | 64 | 100.00 | 62.00 | 3 | exact circuit (peel(polarity=1)) |
| ex27 | multiplier (MSB, middle bit) | 128 | 100.00 | 55.36 | 3 | exact circuit (peel(polarity=1)) |
| ex29 | multiplier (MSB, middle bit) | 256 | 100.00 | 51.81 | 3 | exact circuit (peel(polarity=1)) |
| ex31 | comparator | 40 | 99.88 | 98.73 | 767 | exact circuit (threshold-only) |
| ex32 | comparator | 60 | 99.73 | 98.19 | 1435 | exact circuit (threshold-only) |
| ex33 | comparator | 80 | 99.75 | 98.53 | 1950 | exact circuit (threshold-only) |
| ex34 | comparator | 100 | 99.52 | 98.16 | 2828 | exact circuit (threshold-only) |
| ex35 | comparator | 120 | 99.38 | 98.31 | 2541 | exact circuit (threshold-only) |
| ex36 | comparator | 140 | 99.30 | 98.19 | 3402 | exact circuit (threshold-only) |
| ex39 | comparator | 200 | 99.12 | 98.06 | 4919 | exact circuit (threshold-only) |
| ex74 | other MCNC + symmetric | 16 | 100.00 | 49.84 | 45 | exact circuit (peel(polarity=1)) |
| ex75 | other MCNC + symmetric | 16 | 100.00 | 81.55 | 107 | exact circuit (threshold-only) |
