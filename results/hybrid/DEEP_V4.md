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

## Shuffled input positions and output order

| circuit | inputs | outputs | N | shuffle | proven | equivalence cex | membership queries | seconds |
|---|---|---|---|---|---|---|---|---|

## Examples needed (3 seeds)

| circuit | N | seeds fully proven | equivalence cex | membership queries |
|---|---|---|---|---|
| add 32 | 4000 | 3/3 | 0/0/0 | 0/0/0 |
| mul 6 | 4000 | 3/3 | 0/0/0 | 1/0/1 |
| shifter 8 | 4000 | 3/3 | 0/0/0 | 2/8/7 |

## Ablations (seed 0, membership queries on)

| circuit | variant | proven | equivalence cex | wide fits | seconds |
|---|---|---|---|---|---|
| add 32 | full | 33/33 | 0 | 0 | 1.0 |
| comparator 8 | full | 2/2 | 2 | 0 | 64.7 |
| max 4 | full | 4/4 | 0 | 0 | 3.4 |
| mul 6 | full | 12/12 | 0 | 0 | 3.8 |
| priority 16 | full | 5/5 | 0 | 0 | 105.3 |
| shifter 8 | full | 8/8 | 0 | 0 | 47.4 |

