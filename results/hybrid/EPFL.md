# Unseen real circuits: EPFL combinational benchmarks

Method frozen before the run. 8,000 random examples + membership queries (the learner runs the circuit on inputs it chooses). The circuit file is used once, for the final proof (Z3 per output, 60 s limit; exhaustive for <= 20 inputs). No counterexample rounds. 30-minute limit per circuit.

| circuit | suite | inputs | outputs | gates | **deep: proven** | deep: refuted | deep: proof timeouts | deep: exact on 20k test | single layer: proven | membership queries | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adder | arithmetic | 256 | 129 | 1,020 | **129/129** | 0 | 0 | 129/129 | timeout (30 min) | 0 | 25.9 |
| bar | — | | | | timeout (30 min) | | | | | | |
| div | — | | | | timeout (30 min) | | | | | | |
| hyp | — | | | | timeout (30 min) | | | | | | |
| log2 | — | | | | timeout (30 min) | | | | | | |
| max | — | | | | timeout (30 min) | | | | | | |
| multiplier | — | | | | timeout (30 min) | | | | | | |
| sin | arithmetic | 24 | 25 | 5,416 | **0/25** | 2 | 0 | 1/25 | 0/25 | 4000 | 814.2 |
| sqrt | — | | | | timeout (30 min) | | | | | | |
| square | — | | | | timeout (30 min) | | | | | | |
| arbiter | — | | | | timeout (30 min) | | | | | | |
| cavlc | — | | | | timeout (30 min) | | | | | | |
| ctrl | control | 7 | 26 | 174 | **26/26** | 0 | 0 | 26/26 | 26/26 | 0 | 18.3 |
| dec | control | 8 | 256 | 304 | **256/256** | 0 | 0 | 256/256 | 256/256 | 0 | 657.9 |
| i2c | — | | | | timeout (30 min) | | | | | | |
| int2float | control | 11 | 7 | 260 | **7/7** | 0 | 0 | 7/7 | 2/7 | 5 | 1193.4 |
| mem_ctrl | — | | | | timeout (30 min) | | | | | | |
| priority | — | | | | timeout (30 min) | | | | | | |
| router | control | 60 | 30 | 257 | **27/30** | 3 | 0 | 29/30 | 27/30 | 4000 | 301.7 |
| voter | — | | | | crashed:    ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                           dtype=dtype, casting=casting)
                           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
numpy._core._exceptions._ArrayMemoryError: Unable to allocate 3.74 GiB for an array with shape (8000, 501502) and data type uint8
 | | | | | | |
