# Deep peeling v2

Proven = exact on every input (Z3, or exhaustive check for <= 20 inputs), checked once at the end. Membership queries = inputs chosen by the learner and labelled by running the black box. Equivalence cex = counterexamples taken from the reference circuit (the goal is 0).

## All circuits, 3 seeds, random examples + membership queries

| circuit | inputs | outputs | N | seeds fully proven | outputs proven per seed | equivalence cex per seed | membership queries per seed | wide fits | seconds per seed |
|---|---|---|---|---|---|---|---|---|---|
| add 8 | 16 | 9 | 2000 | 3/3 | 9/9/9 | 0/0/0 | 0/0/0 | 0 | 0.3/0.3/0.2 |
| add 32 | 64 | 33 | 4000 | 3/3 | 33/33/33 | 0/0/0 | 0/0/0 | 0 | 0.7/0.7/0.6 |
| add 128 | 256 | 129 | 8000 | 3/3 | 129/129/129 | 0/0/0 | 0/0/0 | 0 | 14.5/14.9/14.8 |
| sub 8 | 16 | 9 | 4000 | 3/3 | 9/9/9 | 0/0/0 | 7/93/8 | 0 | 4.3/8.4/0.4 |
| mul 4 | 8 | 8 | 2000 | 3/3 | 8/8/8 | 0/0/0 | 0/0/0 | 0 | 3.8/4.1/3.9 |
| mul 6 | 12 | 12 | 4000 | 3/3 | 12/12/12 | 0/0/0 | 1/96/1 | 0 | 4.5/13.3/2.9 |
| mul 8 | 16 | 16 | 8000 | 3/3 | 16/16/16 | 0/0/0 | 620/1145/226 | 0 | 57.2/139.7/33.1 |
| max 4 | 8 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 2.3/2.3/2.3 |
| max 8 | 16 | 8 | 4000 | 3/3 | 8/8/8 | 2/2/4 | 1963/1978/2724 | 0 | 341.6/877.8/1669.9 |
| hamming 4 | 11 | 4 | 2000 | 3/3 | 4/4/4 | 0/0/0 | 0/0/0 | 0 | 0.1/0.1/0.2 |
| decoder 4 | 4 | 16 | 2000 | 3/3 | 16/16/16 | 0/0/0 | 0/0/0 | 0 | 11.3/12.5/8.3 |
| vote 5 | 15 | 6 | 4000 | 3/3 | 6/6/6 | 0/0/0 | 0/0/0 | 0 | 11.6/7.5/8.4 |
| popcount 16 | 16 | 5 | 4000 | 3/3 | 5/5/5 | 0/0/0 | 1/1/1 | 0 | 0.3/0.4/0.4 |
| comparator 8 | 16 | 2 | 4000 | 3/3 | 2/2/2 | 0/0/0 | 551/716/834 | 0 | 169.0/158.5/288.6 |
| priority 16 | 16 | 5 | 4000 | 3/3 | 5/5/5 | 0/0/0 | 270/313/756 | 0 | 178.5/265.4/489.8 |
| shifter 8 | 11 | 8 | 4000 | 3/3 | 8/8/8 | 0/0/0 | 7/8/38 | 0 | 69.7/21.2/133.4 |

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
| mul 6 | 4000 | 3/3 | 0/0/0 | 1/96/1 |
| shifter 8 | 4000 | 3/3 | 0/0/0 | 7/8/38 |

## Ablations (seed 0, membership queries on)

| circuit | variant | proven | equivalence cex | wide fits | seconds |
|---|---|---|---|---|---|
| add 32 | full | 33/33 | 0 | 0 | 0.7 |
| comparator 8 | full | 2/2 | 0 | 0 | 169.0 |
| max 4 | full | 4/4 | 0 | 0 | 2.3 |
| mul 6 | full | 12/12 | 0 | 0 | 4.5 |
| priority 16 | full | 5/5 | 0 | 0 | 178.5 |
| shifter 8 | full | 8/8 | 0 | 0 | 69.7 |

