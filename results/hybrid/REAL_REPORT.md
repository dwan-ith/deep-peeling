# Real-benchmark test: IWLS 2020 learning-from-examples contest

100 functions; fit on train + validation (12,800 minterms), mean test accuracy on 6,400 held-out minterms.
Gradient budgets as in REPORT.md. Data: github.com/iwls2020-lsml-contest/iwls2020-lsml-contest.

| category | peel-and-learn (tree fallback) | peel front-end + boosting | peel front-end + MLP (neural hybrid) | peel front-end, no XOR peeling (ablation) | decision tree | gradient boosting | logistic regression | MLP | logic-gate net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adder (2 MSBs) | **99.17** | **99.17** | **99.17** | 81.33 | 75.98 | 81.39 | 74.77 | 84.22 | 67.46 |
| divider / remainder MSB | 89.77 | **89.91** | 82.62 | **89.91** | 89.77 | **89.91** | 76.62 | 82.62 | 71.59 |
| multiplier (MSB, middle bit) | 75.45 | 75.90 | 76.56 | 75.90 | 61.61 | 71.21 | 49.69 | **76.57** | 61.65 |
| comparator | **99.51** | **99.51** | **99.51** | **99.51** | 98.26 | 99.34 | 99.38 | 96.82 | 87.35 |
| square root (LSB, middle bit) | 63.40 | 62.53 | **64.33** | 62.53 | 63.40 | 62.53 | 51.24 | **64.33** | 57.70 |
| PicoJava outputs | 90.45 | **92.41** | 87.57 | **92.41** | 90.45 | 92.38 | 78.51 | 87.59 | 83.30 |
| MCNC i10 outputs | 97.71 | **99.03** | 96.72 | **99.03** | 97.71 | **99.03** | 87.57 | 96.69 | 93.47 |
| other MCNC + symmetric | 89.77 | 94.51 | **99.61** | 94.51 | 83.23 | 89.50 | 79.09 | 99.38 | 85.97 |
| MNIST pair classification | 94.25 | **98.29** | 98.01 | **98.29** | 94.25 | **98.29** | 92.65 | 98.08 | 94.42 |
| CIFAR-10 pair classification | 63.30 | **75.62** | 73.92 | **75.62** | 63.30 | **75.62** | 66.93 | 73.92 | 71.57 |
| **all 100** | 86.28 | **88.69** | 87.80 | 86.90 | 81.80 | 85.92 | 75.64 | 86.02 | 77.45 |

## Where peel-and-learn found structure

* exact threshold-modular circuit consistent with all 12,800 training rows: **27 / 100** functions
* at least one congruence peeled (from either class): **22 / 100** functions

| function | category | n | exact | test acc (peel) | test acc (front-end) | best other | structure found |
|---|---|---:|:---:|---:|---:|---:|---|
| ex00 | adder (2 MSBs) | 32 | yes | 99.88 | 99.88 | 98.45 | `([7*x0 + x1 - 94*x2 - 267*x3 + 448*x4 + 346*x5 + 1024*x6 + 1798*x7 + 2879*x8 + 6726*x9 + 12792*x10 + 25268*x11 + 49274*x12 + 97655*x13 + ...` |
| ex01 | adder (2 MSBs) | 32 | yes | 99.78 | 99.78 | 99.70 | `[8*x0 + 17*x1 - 6*x2 + 23*x3 - 28*x4 - 2*x5 - 9*x6 - 42*x7 - 70*x8 - 130*x9 - 267*x10 - 514*x11 - 1006*x12 - 1960*x13 - 3814*x14 + 7718*x...` |
| ex02 | adder (2 MSBs) | 64 | yes | 99.75 | 99.75 | 97.19 | `([-423*x0 - 259*x1 - 177*x2 + 334*x3 - 463*x4 - 45*x5 + 95*x6 - 290*x7 - 305*x8 - 131*x9 + 45*x10 - 172*x11 - 362*x12 + 3*x13 + 171*x14 -...` |
| ex03 | adder (2 MSBs) | 64 | yes | 99.75 | 99.75 | 99.61 | `[-51*x0 + 67*x1 + 135*x2 - 37*x3 + 94*x4 - 121*x5 + 51*x6 - 61*x7 - 177*x8 + 10*x9 - 30*x10 - 137*x11 - 21*x12 + 25*x13 - 75*x14 + 67*x15...` |
| ex04 | adder (2 MSBs) | 128 | yes | 99.41 | 99.41 | 65.03 | `([-163*x0 - 210*x1 + 471*x2 + 146*x3 + 156*x4 + 13*x5 + 175*x6 - 5*x7 + 38*x8 - 38*x9 - 275*x10 + 121*x11 + 114*x12 + 394*x13 + 71*x14 - ...` |
| ex05 | adder (2 MSBs) | 128 | yes | 99.50 | 99.50 | 99.39 | `[-x0 - 43*x1 - 54*x2 + 2*x3 + 38*x4 + 7*x5 + 40*x6 + 36*x7 - 100*x8 + 29*x9 + 70*x10 - 58*x11 + 13*x12 - 44*x13 + 31*x14 - 16*x15 + 68*x1...` |
| ex06 | adder (2 MSBs) | 256 | yes | 98.91 | 98.91 | 50.33 | `([-17*x0 - 68*x1 + 20*x2 - 19*x3 - 18*x4 - 74*x5 + 15*x7 - 10*x8 + 25*x9 + 33*x10 - 47*x11 + 31*x12 - 27*x13 + 64*x14 - 108*x15 - 14*x17 ...` |
| ex07 | adder (2 MSBs) | 256 | yes | 98.95 | 98.95 | 99.39 | `[39*x0 + 202*x1 + 68*x2 - 136*x3 + 127*x5 + 84*x6 + 312*x8 - 130*x10 + 221*x11 - 118*x12 - 41*x13 - 136*x14 - 195*x15 + 162*x16 + 137*x17...` |
| ex08 | adder (2 MSBs) | 512 | yes | 97.73 | 97.73 | 50.64 | `([370*x0 - 584*x1 + 34*x2 + 37*x3 - 158*x4 + 306*x5 - 205*x6 + 170*x7 + 102*x8 - 424*x10 - 93*x13 - 36*x15 + 347*x16 + 477*x17 - 216*x19 ...` |
| ex09 | adder (2 MSBs) | 512 | yes | 98.02 | 98.02 | 99.20 | `[-221*x0 + 126*x1 + 131*x2 - 59*x4 + 368*x5 - 161*x8 + 189*x9 - 173*x10 + 73*x11 + 241*x12 - 21*x13 - 228*x14 - 120*x16 - 186*x17 - 60*x1...` |
| ex21 | multiplier (MSB, middle bit) | 16 | no | 92.56 | 100.00 | 100.00 | `mod 2 dim 1 (class 1); mod 3 dim 1 (class 1); mod 5 dim 1 (class 1)` |
| ex23 | multiplier (MSB, middle bit) | 32 | yes | 100.00 | 100.00 | 100.00 | `([x15 + x31 + 1 = 0 (mod 2)] AND [x15 + x31 + 2 = 0 (mod 3)] AND [x15 + x31 + 4 = 0 (mod 5)])` |
| ex25 | multiplier (MSB, middle bit) | 64 | yes | 100.00 | 100.00 | 100.00 | `([x31 + x63 + 1 = 0 (mod 2)] AND [x31 + x63 + 2 = 0 (mod 3)] AND [x31 + x63 + 4 = 0 (mod 5)])` |
| ex27 | multiplier (MSB, middle bit) | 128 | yes | 100.00 | 100.00 | 100.00 | `([x63 + x127 + 1 = 0 (mod 2)] AND [x63 + x127 + 2 = 0 (mod 3)] AND [x63 + x127 + 4 = 0 (mod 5)])` |
| ex29 | multiplier (MSB, middle bit) | 256 | yes | 100.00 | 100.00 | 100.00 | `([x127 + x255 + 1 = 0 (mod 2)] AND [x127 + x255 + 2 = 0 (mod 3)] AND [x127 + x255 + 4 = 0 (mod 5)])` |
| ex30 | comparator | 20 | yes | 99.83 | 99.83 | 99.72 | `[x0 - 11*x1 - 18*x2 - 39*x3 - 82*x4 - 168*x5 - 330*x6 - 630*x7 - 1254*x8 + 2511*x9 + 8*x10 + 11*x11 + 23*x12 + 37*x13 + 81*x14 + 166*x15 ...` |
| ex31 | comparator | 40 | yes | 99.88 | 99.88 | 99.67 | `[7*x0 - 16*x1 + 2*x2 - 6*x3 - 8*x4 - 8*x5 + 9*x6 - 2*x7 - 10*x8 - 9*x9 - 25*x10 - 18*x11 - 56*x12 - 126*x13 - 255*x14 - 487*x15 - 1003*x1...` |
| ex32 | comparator | 60 | yes | 99.73 | 99.73 | 99.53 | `[-21*x0 + 73*x1 - 10*x2 - 26*x3 - 7*x4 + 31*x5 + 37*x6 + 26*x7 - 20*x8 - 28*x9 + 19*x10 - 34*x11 + 15*x12 + x13 - 40*x14 + 37*x15 - 40*x1...` |
| ex33 | comparator | 80 | yes | 99.75 | 99.75 | 99.48 | `[-35*x0 + 12*x1 - 12*x2 + 19*x3 - 10*x4 - 49*x5 - 60*x6 - 50*x7 - 43*x8 - 3*x9 + 81*x10 - 18*x11 + 79*x12 + 18*x13 + 5*x15 - 68*x16 + 69*...` |
| ex34 | comparator | 100 | yes | 99.52 | 99.52 | 99.23 | `[-26*x0 + 155*x2 + 189*x3 + 80*x4 - 26*x5 - 15*x6 - 64*x7 - 53*x8 - 66*x9 - 92*x10 - 77*x11 - 238*x12 + 216*x13 + 25*x14 + 61*x15 + 284*x...` |
| ex35 | comparator | 120 | yes | 99.38 | 99.38 | 99.45 | `[-2*x0 + 31*x1 + 9*x2 + 47*x3 - 51*x4 - 24*x6 - 31*x7 + 41*x8 - 6*x9 + 35*x10 - 11*x11 - 13*x12 - x13 + 4*x14 - 18*x15 - 4*x16 + 57*x17 -...` |
| ex36 | comparator | 140 | yes | 99.30 | 99.30 | 99.20 | `[45*x0 + 117*x1 - 31*x2 - 120*x3 - 76*x4 + 87*x6 + x7 + 82*x8 - 51*x9 + 8*x10 + 32*x11 + 10*x12 - 59*x13 - 7*x14 + 56*x15 - 34*x16 + 51*x...` |
| ex37 | comparator | 160 | yes | 99.28 | 99.28 | 99.25 | `[-165*x0 + 130*x1 - 44*x2 + 76*x3 - 58*x4 - 67*x5 - 62*x6 + 173*x7 + 18*x8 - 100*x9 - 194*x10 - 151*x11 + 6*x12 + x13 - 16*x14 - 201*x15 ...` |
| ex38 | comparator | 180 | yes | 99.30 | 99.30 | 99.33 | `[-294*x0 - 80*x1 - 345*x2 + 204*x3 + 217*x4 + 265*x5 - 196*x6 + 132*x8 + 254*x9 - 153*x11 + 151*x12 + 29*x14 - 26*x15 + 251*x16 + 105*x17...` |
| ex39 | comparator | 200 | yes | 99.12 | 99.12 | 99.25 | `[60*x0 - 1060*x1 + 502*x2 + 586*x3 - 446*x4 + 97*x5 + 298*x6 + 288*x7 - 1089*x8 + 712*x9 - 84*x10 + 1002*x11 + 789*x12 + 286*x13 + 259*x1...` |
| ex56 | PicoJava outputs | 83 | no | 96.52 | 97.91 | 97.97 | `[TRIVIAL class 1: 3 constant inputs only] mod 2 dim 3 (class 1); mod 3 dim 3 (class 1); mod 5 dim 3 (class 1)` |
| ex57 | PicoJava outputs | 24 | no | 98.45 | 99.80 | 99.70 | `[TRIVIAL class 1: 2 constant inputs only] mod 2 dim 2 (class 1); mod 3 dim 2 (class 1); mod 5 dim 2 (class 1)` |
| ex58 | PicoJava outputs | 80 | no | 96.31 | 99.72 | 99.52 | `[TRIVIAL class 1: 1 constant inputs only] mod 2 dim 1 (class 1); mod 3 dim 1 (class 1); mod 5 dim 1 (class 1)` |
| ex61 | MCNC i10 outputs | 37 | no | 99.66 | 99.97 | 99.97 | `[TRIVIAL class 1: 1 constant inputs only] mod 2 dim 1 (class 1); mod 3 dim 1 (class 1); mod 5 dim 1 (class 1)` |
| ex64 | MCNC i10 outputs | 47 | yes | 100.00 | 100.00 | 100.00 | `[x4 - x11 + 3*x14 - 3*x15 - 3*x16 - 2*x17 + 11*x33 + 11*x42 >= 16]` |
| ex72 | other MCNC + symmetric | 35 | no | 97.98 | 99.70 | 99.58 | `[TRIVIAL class 1: 1 constant inputs only] mod 2 dim 1 (class 1); mod 3 dim 1 (class 1); mod 5 dim 1 (class 1)` |
| ex74 | other MCNC + symmetric | 16 | yes | 100.00 | 100.00 | 97.78 | `[x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + 1 = 0 (mod 2)]` |
| ex75 | other MCNC + symmetric | 16 | yes | 100.00 | 100.00 | 100.00 | `[x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 >= 8]` |
| ex80 | MNIST pair classification | 196 | no | 89.20 | 96.34 | 96.44 | `[TRIVIAL class 0: 29 constant inputs only; class 1: 26 constant inputs only] mod 2 dim 26 (class 1); mod 3 dim 26 (class 1); mod 5 dim 26...` |
| ex81 | MNIST pair classification | 196 | no | 91.34 | 96.62 | 96.64 | `[TRIVIAL class 0: 29 constant inputs only; class 1: 33 constant inputs only] mod 2 dim 33 (class 1); mod 3 dim 33 (class 1); mod 5 dim 33...` |
| ex82 | MNIST pair classification | 196 | no | 94.81 | 98.88 | 98.97 | `[TRIVIAL class 0: 43 constant inputs only] mod 2 dim 34 (class 1); mod 3 dim 34 (class 1); mod 5 dim 34 (class 1); mod 2 dim 43 (class 0)...` |
| ex83 | MNIST pair classification | 196 | no | 96.69 | 99.20 | 99.28 | `mod 2 dim 33 (class 1); mod 3 dim 33 (class 1); mod 5 dim 33 (class 1); mod 2 dim 52 (class 0); mod 3 dim 52 (class 0); mod 5 dim 52 (cla...` |
| ex84 | MNIST pair classification | 196 | no | 94.53 | 98.72 | 98.78 | `mod 2 dim 27 (class 1); mod 3 dim 27 (class 1); mod 5 dim 27 (class 1); mod 2 dim 39 (class 0); mod 3 dim 39 (class 0); mod 5 dim 39 (cla...` |
| ex85 | MNIST pair classification | 196 | no | 95.64 | 98.78 | 98.58 | `[TRIVIAL class 1: 44 constant inputs only] mod 2 dim 44 (class 1); mod 3 dim 44 (class 1); mod 5 dim 44 (class 1); mod 2 dim 27 (class 0)...` |
| ex86 | MNIST pair classification | 196 | no | 95.91 | 98.92 | 99.00 | `[TRIVIAL class 1: 38 constant inputs only] mod 2 dim 38 (class 1); mod 3 dim 38 (class 1); mod 5 dim 38 (class 1); mod 2 dim 40 (class 0)...` |
| ex87 | MNIST pair classification | 196 | no | 95.11 | 98.81 | 98.77 | `[TRIVIAL class 1: 38 constant inputs only] mod 2 dim 38 (class 1); mod 3 dim 38 (class 1); mod 5 dim 38 (class 1); mod 2 dim 45 (class 0)...` |
| ex88 | MNIST pair classification | 196 | no | 94.23 | 98.02 | 98.14 | `[TRIVIAL class 1: 39 constant inputs only] mod 2 dim 39 (class 1); mod 3 dim 39 (class 1); mod 5 dim 39 (class 1); mod 2 dim 41 (class 0)...` |
| ex89 | MNIST pair classification | 196 | no | 94.98 | 98.61 | 98.48 | `[TRIVIAL class 1: 44 constant inputs only] mod 2 dim 44 (class 1); mod 3 dim 44 (class 1); mod 5 dim 44 (class 1); mod 2 dim 42 (class 0)...` |
