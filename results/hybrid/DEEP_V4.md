# Deep peeling v2

Proven = exact on every input (Z3, or exhaustive check for <= 20 inputs), checked once at the end. Membership queries = inputs chosen by the learner and labelled by running the black box. Equivalence cex = counterexamples taken from the reference circuit (the goal is 0).

## All circuits, 3 seeds, random examples + membership queries

| circuit | inputs | outputs | N | seeds fully proven | outputs proven per seed | equivalence cex per seed | membership queries per seed | wide fits | seconds per seed |
|---|---|---|---|---|---|---|---|---|---|
| add 8 | 16 | 9 | 2000 | 3/3 | 9/9/9 | 0/0/0 | 0/0/0 | 0 | 0.4/0.3/0.4 |
| add 32 | 64 | 33 | 4000 | 3/3 | 33/33/33 | 0/0/0 | 0/0/0 | 0 | 1.0/1.1/1.0 |
| add 128 | 256 | 129 | 8000 | 3/3 | 129/129/129 | 0/0/0 | 0/0/0 | 0 | 15.5/15.3/15.3 |
| sub 8 | 16 | 9 | 4000 | 3/3 | 9/9/9 | 0/0/0 | 7/13/8 | 0 | 0.4/0.7/0.4 |
| mul 4 | 8 | 8 | 2000 | 3/3 | 8/8/8 | 0/0/0 | 0/0/0 | 0 | 3.6/3.4/3.4 |
| mul 6 | 12 | 12 | 4000 | 3/3 | 12/12/12 | 0/0/0 | 1/0/1 | 0 | 3.8/3.8/3.8 |
| mul 8 | 16 | 16 | 8000 | 3/3 | 16/16/16 | 0/0/0 | 43/33/31 | 0 | 5.5/5.4/5.4 |
| max 4 | 8 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 3.4/3.4/3.6 |
| hamming 4 | 11 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 0.2/0.2/0.2 |
| decoder 4 | 4 | 16 | 2000 | 3/3 | 16/16/16 | 0/0/0 | 0/0/0 | 0 | 6.1/6.3/7.3 |
| vote 5 | 15 | 6 | 4000 | 3/3 | 6/6/6 | 0/0/0 | 0/0/0 | 0 | 6.5/6.1/6.1 |
| popcount 16 | 16 | 5 | 4000 | 3/3 | 5/5/5 | 0/0/0 | 1/1/1 | 0 | 0.5/0.5/0.5 |
| shifter 8 | 11 | 8 | 4000 | 3/3 | 8/8/8 | 0/0/0 | 2/8/7 | 0 | 47.4/24.1/28.5 |
| max 8 | 16 | 8 | 4000 | 3/3 | 8/8/8 | 2/4/2 | 1765/2329/1894 | 0 | 248.6/391.4/280.2 |
| comparator 8 | 16 | 2 | 4000 | 3/3 | 2/2/2 | 2/0/0 | 968/781/1078 | 0 | 64.7/48.1/79.5 |
| priority 16 | 16 | 5 | 4000 | 3/3 | 5/5/5 | 0/0/0 | 410/345/517 | 0 | 105.3/75.4/70.1 |
| shifter 16 | 20 | 16 | 8000 | 0/3 | 0/0/0 | 0/0/0 | 1691/2088/1693 | 0 | 512.7/1457.3/1060.1 |

## Random examples only (no membership queries)

| circuit | inputs | outputs | N | proven | equivalence cex | seconds |
|---|---|---|---|---|---|---|
| add 8 | 16 | 9 | 2000 | 9/9 | 0 | 0.2 |
| add 32 | 64 | 33 | 4000 | 33/33 | 0 | 0.6 |
| sub 8 | 16 | 9 | 4000 | 9/9 | 0 | 0.3 |
| add 128 | 256 | 129 | 8000 | 129/129 | 0 | 11.3 |
| mul 4 | 8 | 8 | 2000 | 8/8 | 0 | 2.5 |
| mul 6 | 12 | 12 | 4000 | 12/12 | 1 | 3.1 |
| mul 8 | 16 | 16 | 8000 | 16/16 | 0 | 5.8 |
| max 4 | 8 | 4 | 2000 | 4/4 | 0 | 1.9 |
| hamming 4 | 11 | 4 | 2000 | 4/4 | 0 | 0.1 |
| decoder 4 | 4 | 16 | 2000 | 16/16 | 0 | 2.6 |
| vote 5 | 15 | 6 | 4000 | 6/6 | 0 | 3.5 |
| popcount 16 | 16 | 5 | 4000 | 5/5 | 1 | 0.1 |
| comparator 8 | 16 | 2 | 4000 | 1/2 | 26 | 202.4 |
| max 8 | 16 | 8 | 4000 | 6/8 | 20 | 626.7 |
| shifter 8 | 11 | 8 | 4000 | 8/8 | 0 | 10.3 |
| shifter 16 | 20 | 16 | 8000 | 0/16 | 0 | 99.6 |
| priority 16 | 16 | 5 | 4000 | 3/5 | 27 | 380.4 |

## Shuffled input positions and output order

| circuit | inputs | outputs | N | shuffle | proven | equivalence cex | membership queries | seconds |
|---|---|---|---|---|---|---|---|---|
| add 32 | 64 | 33 | 4000 | 1 | 33/33 | 0 | 0 | 58.6 |
| add 32 | 64 | 33 | 4000 | 2 | 33/33 | 0 | 0 | 48.9 |
| mul 6 | 12 | 12 | 4000 | 1 | 12/12 | 0 | 1 | 10.6 |
| mul 6 | 12 | 12 | 4000 | 2 | 12/12 | 1 | 1 | 12.0 |
| add 32 | 64 | 33 | 4000 | 3 | 33/33 | 0 | 0 | 55.0 |
| mul 6 | 12 | 12 | 4000 | 3 | 12/12 | 0 | 1 | 8.5 |
| shifter 8 | 11 | 8 | 4000 | 1 | 8/8 | 4 | 11 | 28.4 |
| shifter 8 | 11 | 8 | 4000 | 2 | 8/8 | 0 | 31 | 26.6 |
| max 4 | 8 | 4 | 2000 | 1 | 4/4 | 0 | 0 | 2.5 |
| shifter 8 | 11 | 8 | 4000 | 3 | 8/8 | 0 | 10 | 12.1 |
| max 4 | 8 | 4 | 2000 | 2 | 4/4 | 0 | 0 | 2.6 |
| max 4 | 8 | 4 | 2000 | 3 | 4/4 | 0 | 0 | 2.5 |
| comparator 8 | 16 | 2 | 4000 | 1 | 2/2 | 0 | 819 | 70.3 |
| comparator 8 | 16 | 2 | 4000 | 2 | 2/2 | 3 | 1472 | 104.4 |
| comparator 8 | 16 | 2 | 4000 | 3 | 2/2 | 3 | 1487 | 106.0 |

## Examples needed (3 seeds)

| circuit | N | seeds fully proven | equivalence cex | membership queries |
|---|---|---|---|---|
| add 32 | 256 | 3/3 | 0/0/0 | 0/0/0 |
| add 32 | 512 | 3/3 | 0/0/0 | 0/0/0 |
| add 32 | 1024 | 3/3 | 0/0/0 | 0/0/0 |
| add 32 | 2048 | 3/3 | 0/0/0 | 0/0/0 |
| add 32 | 4000 | 3/3 | 0/0/0 | 0/0/0 |
| add 32 | 4096 | 3/3 | 0/0/0 | 0/0/0 |
| mul 6 | 256 | 3/3 | 0/0/0 | 1/1/1 |
| mul 6 | 512 | 3/3 | 0/0/0 | 1/1/1 |
| mul 6 | 1024 | 3/3 | 0/0/0 | 1/0/1 |
| mul 6 | 2048 | 3/3 | 0/0/0 | 0/1/1 |
| mul 6 | 4000 | 3/3 | 0/0/0 | 1/0/1 |
| mul 6 | 4096 | 3/3 | 0/0/0 | 1/0/1 |
| shifter 8 | 256 | 3/3 | 0/0/0 | 725/681/714 |
| shifter 8 | 512 | 3/3 | 0/0/0 | 362/378/474 |
| shifter 8 | 1024 | 3/3 | 0/0/0 | 232/265/263 |
| shifter 8 | 2048 | 3/3 | 0/0/0 | 21/128/23 |
| shifter 8 | 4000 | 3/3 | 0/0/0 | 2/8/7 |
| shifter 8 | 4096 | 3/3 | 0/0/0 | 4/10/5 |

## Ablations (seed 0, membership queries on)

| circuit | variant | proven | equivalence cex | wide fits | seconds |
|---|---|---|---|---|---|
| add 32 | full | 33/33 | 0 | 0 | 1.0 |
| add 32 | no cofactoring | 33/33 | 0 | 0 | 0.6 |
| add 32 | no decision lists | 33/33 | 0 | 0 | 0.6 |
| add 32 | no control rules | 33/33 | 0 | 0 | 0.6 |
| add 32 | no products | 33/33 | 0 | 0 | 0.6 |
| add 32 | no solver check | 33/33 | 0 | 0 | 0.7 |
| add 32 | single layer only | 1/33 | 32 | 4 | 206.8 |
| comparator 8 | full | 2/2 | 2 | 0 | 64.7 |
| comparator 8 | no count rule | 2/2 | 0 | 0 | 7.1 |
| comparator 8 | no cofactoring | 2/2 | 4 | 0 | 58.6 |
| comparator 8 | no decision lists | 1/2 | 22 | 1 | 264.9 |
| comparator 8 | no control rules | 0/2 | 32 | 2 | 53.2 |
| comparator 8 | no products | 2/2 | 0 | 0 | 5.4 |
| comparator 8 | no solver check | 2/2 | 2 | 0 | 80.5 |
| comparator 8 | single layer only | 2/2 | 31 | 2 | 6.4 |
| max 4 | full | 4/4 | 0 | 0 | 3.4 |
| max 4 | no count rule | 4/4 | 0 | 0 | 5.5 |
| max 4 | no cofactoring | 4/4 | 0 | 0 | 2.6 |
| max 4 | no decision lists | 4/4 | 0 | 0 | 2.8 |
| max 4 | no control rules | 4/4 | 0 | 0 | 2.7 |
| max 4 | no products | 4/4 | 0 | 0 | 5.6 |
| max 4 | no solver check | 4/4 | 0 | 0 | 2.7 |
| max 4 | single layer only | 1/4 | 0 | 0 | 2.6 |
| mul 6 | full | 12/12 | 0 | 0 | 3.8 |
| mul 6 | no count rule | 3/12 | 0 | 0 | 11.1 |
| mul 6 | no cofactoring | 12/12 | 0 | 0 | 3.3 |
| mul 6 | no decision lists | 12/12 | 0 | 0 | 3.9 |
| mul 6 | no control rules | 12/12 | 0 | 0 | 3.3 |
| mul 6 | no products | 3/12 | 0 | 0 | 11.2 |
| mul 6 | no solver check | 12/12 | 1 | 0 | 3.8 |
| mul 6 | single layer only | 1/12 | 0 | 0 | 3.4 |
| priority 16 | full | 5/5 | 0 | 0 | 105.3 |
| priority 16 | no count rule | 5/5 | 2 | 0 | 16.0 |
| priority 16 | no cofactoring | 5/5 | 0 | 0 | 60.1 |
| priority 16 | no decision lists | 3/5 | 32 | 2 | 349.6 |
| priority 16 | no control rules | 3/5 | 34 | 2 | 86.8 |
| priority 16 | no products | 5/5 | 2 | 0 | 38.4 |
| priority 16 | no solver check | 5/5 | 0 | 0 | 103.8 |
| priority 16 | single layer only | 3/5 | 23 | 2 | 22.3 |
| shifter 8 | full | 8/8 | 0 | 0 | 47.4 |
| shifter 8 | no count rule | 8/8 | 0 | 0 | 3.0 |
| shifter 8 | no cofactoring | 8/8 | 0 | 0 | 10.4 |
| shifter 8 | no decision lists | 8/8 | 0 | 0 | 19.8 |
| shifter 8 | no control rules | 0/8 | 0 | 0 | 4.0 |
| shifter 8 | no products | 8/8 | 0 | 0 | 2.9 |
| shifter 8 | no solver check | 8/8 | 0 | 0 | 11.6 |
| shifter 8 | single layer only | 0/8 | 0 | 0 | 2.5 |

