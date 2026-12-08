# Deep peeling v3 vs v4

Per seed: outputs proven / outputs (reference counterexamples). Goal: all proven, 0 counterexamples.

## Our benchmark families (3 seeds, random examples + membership queries)

| circuit | v3 | v4 |
|---|---|---|
| add 8 | 9/9 (0), 9/9 (0), 9/9 (0) | 9/9 (0), 9/9 (0), 9/9 (0) |
| add 32 | 33/33 (0), 33/33 (0), 33/33 (0) | 33/33 (0), 33/33 (0), 33/33 (0) |
| add 128 | 129/129 (0), 129/129 (0), 129/129 (0) | 129/129 (0), 129/129 (0), 129/129 (0) |
| comparator 8 | 2/2 (0), 2/2 (0), 2/2 (0) | 2/2 (2), 2/2 (0), 2/2 (0) |
| decoder 4 | 16/16 (0), 16/16 (0), 16/16 (0) | 16/16 (0), 16/16 (0), 16/16 (0) |
| hamming 4 | 4/4 (0), 4/4 (0), 4/4 (0) | 4/4 (0), 4/4 (0), 4/4 (0) |
| max 4 | 4/4 (0), 4/4 (0), 4/4 (0) | 4/4 (0), 4/4 (0), 4/4 (0) |
| max 8 | 8/8 (2), 8/8 (2), 8/8 (4) | 8/8 (2), 8/8 (4), 8/8 (2) |
| mul 4 | 8/8 (0), 8/8 (0), 8/8 (0) | 8/8 (0), 8/8 (0), 8/8 (0) |
| mul 6 | 12/12 (0), 12/12 (0), 12/12 (0) | 12/12 (0), 12/12 (0), 12/12 (0) |
| mul 8 | 16/16 (0), 16/16 (0), 16/16 (0) | 16/16 (0), 16/16 (0), 16/16 (0) |
| popcount 16 | 5/5 (0), 5/5 (0), 5/5 (0) | 5/5 (0), 5/5 (0), 5/5 (0) |
| priority 16 | 5/5 (0), 5/5 (0), 5/5 (0) | 5/5 (0), 5/5 (0), 5/5 (0) |
| shifter 8 | 8/8 (0), 8/8 (0), 8/8 (0) | 8/8 (0), 8/8 (0), 8/8 (0) |
| shifter 16 | timeout, timeout, timeout | 0/16 (0), 0/16 (0), 0/16 (0) |
| sub 8 | 9/9 (0), 9/9 (0), 9/9 (0) | 9/9 (0), 9/9 (0), 9/9 (0) |
| vote 5 | 6/6 (0), 6/6 (0), 6/6 (0) | 6/6 (0), 6/6 (0), 6/6 (0) |

## EPFL (unseen for v3; **seen** for v4: its fixes came from the v3 failures)

| circuit | v3 deep | v4 deep | v3 single layer | v4 single layer |
|---|---|---|---|---|
| adder | 129/129 | 129/129 | timeout (30 min) | 1/129 |
| arbiter | timeout (30 min) | 0/129 | timeout (30 min) | 0/129 |
| bar | timeout (30 min) | 0/128 | 0/128 | 0/128 |
| cavlc | timeout (30 min) | 11/11 | 0/11 | 0/11 |
| ctrl | 26/26 | 26/26 | 26/26 | 26/26 |
| dec | 256/256 | 256/256 | 256/256 | 256/256 |
| div | timeout (30 min) | 0/128 | 0/128 | 0/128 |
| hyp | timeout (30 min) | 0/128 | 0/128 | 0/128 |
| i2c | timeout (30 min) | 34/142 | timeout (30 min) | timeout (30 min) |
| int2float | 7/7 | 7/7 | 2/7 | 2/7 |
| log2 | timeout (30 min) | 0/32 | 0/32 | 0/32 |
| max | timeout (30 min) | 1/130 | 0/130 | 0/130 |
| mem_ctrl | timeout (30 min) | 275/1231 | timeout (30 min) | 274/1231 |
| multiplier | timeout (30 min) | timeout (30 min) | 1/128 | 1/128 |
| priority | timeout (30 min) | 0/8 | 0/8 | 0/8 |
| router | 27/30 | 27/30 | 27/30 | 27/30 |
| sin | 0/25 | 0/25 | 0/25 | 0/25 |
| sqrt | timeout (30 min) | 4/64 | 2/64 | 2/64 |
| square | timeout (30 min) | 6/128 | 4/128 | 4/128 |
| voter | — | 0/1 | 0/1 | 0/1 |
