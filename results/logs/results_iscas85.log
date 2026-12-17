# Unseen benchmark: ISCAS-85 (deep peeling v4, frozen)

Method frozen before the run. 8,000 random examples + membership queries (the learner runs the circuit on inputs it chooses). The circuit file is used once, for the final proof (Z3 per output, 60 s limit; exhaustive for <= 20 inputs). No counterexample rounds. 30-minute limit per circuit.

| circuit | function | inputs | outputs | gates | **deep: proven** | deep: refuted | deep: proof timeouts | deep: exact on 20k test | single layer: proven | membership queries | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c17 | toy NAND circuit | 5 | 2 | 6 | **2/2** | 0 | 0 | 2/2 | 0/2 | 0 | 2.8 |
| c432 | 27-channel interrupt controller | 36 | 7 | 212 | **1/7** | 0 | 0 | 1/7 | 0/7 | 2080 | 1457.7 |
| c499 | 32-bit single-error-correcting circuit | 41 | 32 | 414 | **0/32** | 0 | 0 | 0/32 | 0/32 | 1272 | 1453.8 |
| c880 | 8-bit ALU | 60 | 26 | 346 | **17/26** | 0 | 0 | 17/26 | 17/26 | 3216 | 1443.4 |
| c1355 | 32-bit single-error-correcting circuit (c499 in NAND gates) | 41 | 32 | 518 | **0/32** | 0 | 0 | 0/32 | 0/32 | 1872 | 1454.8 |
| c1908 | 16-bit SEC/DED circuit | 33 | 25 | 618 | **0/25** | 0 | 0 | 0/25 | 0/25 | 3314 | 1446.8 |
| c2670 | 12-bit ALU and controller | 233 | 140 | 883 | **119/140** | 2 | 0 | 121/140 | 105/140 | 2968 | 1446.8 |
| c3540 | 8-bit ALU | 50 | 22 | 1,270 | **4/22** | 0 | 0 | 4/22 | 4/22 | 2808 | 1440.5 |
| c5315 | — | | | | timeout (30 min) | | | | | | |
| c6288 | — | | | | timeout (30 min) | | | | | | |
| c7552 | 32-bit adder/comparator | 207 | 108 | 2,632 | **58/108** | 1 | 0 | 59/108 | 56/108 | 1664 | 1469.0 |
