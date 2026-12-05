# Deep peeling v2

Proven = exact on every input (Z3, or exhaustive check for <= 20 inputs), checked once at the end. Membership queries = inputs chosen by the learner and labelled by running the black box. Equivalence cex = counterexamples taken from the reference circuit (the goal is 0).

## All circuits, 3 seeds, random examples + membership queries

| circuit | inputs | outputs | N | seeds fully proven | outputs proven per seed | equivalence cex per seed | membership queries per seed | wide fits | seconds per seed |
|---|---|---|---|---|---|---|---|---|---|
| add 8 | 16 | 9 | 2000 | 3/3 | 9/9/9 | 0/0/0 | 0/0/0 | 0 | 0.3/0.2/0.2 |
| add 32 | 64 | 33 | 4000 | 4/4 | 33/33/33/33 | 0/0/0/0 | 0/0/0/0 | 0 | 0.7/0.7/0.6/0.7 |
| add 128 | 256 | 129 | 8000 | 3/3 | 129/129/129 | 0/0/0 | 0/0/0 | 0 | 13.8/14.0/53.1 |
| sub 8 | 16 | 9 | 4000 | 3/3 | 9/9/9 | 0/0/0 | 1/88/75 | 0 | 11.1/7.2/17.0 |
| mul 4 | 8 | 8 | 2000 | 3/3 | 8/8/8 | 0/0/0 | 0/0/0 | 0 | 0.2/0.5/0.2 |
| mul 6 | 12 | 12 | 4000 | 3/3 | 12/12/12 | 0/0/0 | 1/87/1 | 0 | 0.9/21.4/0.6 |
| mul 8 | 16 | 16 | 8000 | 3/3 | 16/16/16 | 0/0/0 | 1258/1020/437 | 2 | 857.1/997.1/517.5 |
| max 4 | 8 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 1.5/1.3/1.3 |
| hamming 4 | 11 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 0.0/0.1/0.1 |
| decoder 4 | 4 | 16 | 2000 | 3/3 | 16/16/16 | 0/0/0 | 0/0/0 | 0 | 1.7/2.1/1.9 |
| vote 5 | 15 | 6 | 4000 | 3/3 | 6/6/6 | 0/0/0 | 0/0/0 | 0 | 1.5/1.4/7.8 |
| popcount 16 | 16 | 5 | 4000 | 3/3 | 5/5/5 | 0/0/0 | 1/1/1 | 0 | 0.4/0.4/0.5 |
| max 8 | 16 | 8 | 4000 | 0/1 | 5 | 48 | 836 | 3 | 1708.0 |
| comparator 8 | 16 | 2 | 4000 | 0/3 | 1/1/1 | 20/22/20 | 806/810/890 | 3 | 502.4/382.2/419.3 |
| priority 16 | 16 | 5 | 4000 | 0/3 | 3/3/3 | 34/33/34 | 89/227/137 | 6 | 381.4/485.8/285.9 |
| shifter 8 | 11 | 8 | 4000 | 3/3 | 8/8/8 | 0/0/0 | 8/13/17 | 0 | 114.6/76.7/103.9 |

## Random examples only (no membership queries)

| circuit | inputs | outputs | N | proven | equivalence cex | seconds |
|---|---|---|---|---|---|---|

## Shuffled input positions and output order

| circuit | inputs | outputs | N | shuffle | proven | equivalence cex | membership queries | seconds |
|---|---|---|---|---|---|---|---|---|

## Examples needed (3 seeds)

| circuit | N | seeds fully proven | equivalence cex | membership queries |
|---|---|---|---|---|
| add 32 | 4000 | 4/4 | 0/0/0/0 | 0/0/0/0 |
| mul 6 | 4000 | 3/3 | 0/0/0 | 1/87/1 |
| shifter 8 | 4000 | 3/3 | 0/0/0 | 8/13/17 |

## Ablations (seed 0, membership queries on)

| circuit | variant | proven | equivalence cex | wide fits | seconds |
|---|---|---|---|---|---|
| add 32 | full | 33/33 | 0 | 0 | 0.7 |
| add 32 | full | 33/33 | 0 | 0 | 0.7 |
| add 32 | no cofactoring | 33/33 | 0 | 0 | 4.6 |
| add 32 | no products | 33/33 | 0 | 0 | 4.2 |
| add 32 | no solver check | 33/33 | 0 | 0 | 3.5 |
| max 4 | full | 4/4 | 0 | 0 | 1.5 |
| mul 6 | full | 12/12 | 0 | 0 | 0.9 |
| mul 6 | single layer only | 1/12 | 0 | 0 | 3.6 |
| priority 16 | full | 3/5 | 34 | 2 | 381.4 |
| shifter 8 | full | 8/8 | 0 | 0 | 114.6 |

