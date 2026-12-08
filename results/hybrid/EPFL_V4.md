# Unseen real circuits: EPFL combinational benchmarks

Method frozen before the run. 8,000 random examples + membership queries (the learner runs the circuit on inputs it chooses). The circuit file is used once, for the final proof (Z3 per output, 60 s limit; exhaustive for <= 20 inputs). No counterexample rounds. 30-minute limit per circuit.

| circuit | suite | inputs | outputs | gates | **deep: proven** | deep: refuted | deep: proof timeouts | deep: exact on 20k test | single layer: proven | membership queries | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adder | arithmetic | 256 | 129 | 1,020 | **129/129** | 0 | 0 | 129/129 | 1/129 | 0 | 24.7 |
| bar | arithmetic | 135 | 128 | 3,336 | **0/128** | 0 | 0 | 0/128 | 0/128 | 1088 | 1523.8 |
| div | arithmetic | 128 | 128 | 57,247 | **0/128** | 52 | 0 | 51/128 | 0/128 | 1416 | 1468.5 |
| hyp | arithmetic | 256 | 128 | 214,335 | **0/128** | 0 | 0 | 0/128 | 0/128 | 3016 | 1491.1 |
| log2 | arithmetic | 32 | 32 | 32,060 | **0/32** | 0 | 0 | 0/32 | 0/32 | 3381 | 1463.5 |
| max | arithmetic | 512 | 130 | 2,865 | **1/130** | 0 | 0 | 1/130 | 0/130 | 4104 | 1650.7 |
| multiplier | — | | | | timeout (30 min) | | | | | | |
| sin | arithmetic | 24 | 25 | 5,416 | **0/25** | 0 | 0 | 0/25 | 0/25 | 3521 | 1458.5 |
| sqrt | arithmetic | 128 | 64 | 24,618 | **4/64** | 0 | 0 | 4/64 | 2/64 | 5032 | 1404.1 |
| square | arithmetic | 64 | 128 | 18,484 | **6/128** | 1 | 0 | 6/128 | 4/128 | 904 | 1442.8 |
| arbiter | control | 256 | 129 | 11,839 | **0/129** | 0 | 0 | 0/129 | 0/129 | 2056 | 1447.5 |
| cavlc | control | 10 | 11 | 693 | **11/11** | 0 | 0 | 11/11 | 0/11 | 0 | 127.3 |
| ctrl | control | 7 | 26 | 174 | **26/26** | 0 | 0 | 26/26 | 26/26 | 0 | 4.8 |
| dec | control | 8 | 256 | 304 | **256/256** | 0 | 0 | 256/256 | 256/256 | 0 | 160.1 |
| i2c | control | 147 | 142 | 1,342 | **34/142** | 12 | 0 | 46/142 | timeout (30 min) | 2300 | 1441.8 |
| int2float | control | 11 | 7 | 260 | **7/7** | 0 | 0 | 7/7 | 2/7 | 7 | 62.8 |
| mem_ctrl | control | 1204 | 1231 | 46,836 | **275/1231** | 247 | 0 | 522/1231 | 274/1231 | 9640 | 1450.1 |
| priority | control | 128 | 8 | 978 | **0/8** | 8 | 0 | 4/8 | 0/8 | 5032 | 963.3 |
| router | control | 60 | 30 | 257 | **27/30** | 3 | 0 | 29/30 | 27/30 | 4000 | 385.9 |
| voter | control | 1001 | 1 | 13,758 | **0/1** | 0 | 0 | 0/1 | 0/1 | 8088 | 89.0 |
