# Neural Circuits

Learn Boolean circuits from input–output examples, inspect the gates and check equivalence with Z3. The project includes an interactive studio, a Python library and reproducible experiments on arithmetic, routing and control logic.

## Run the studio

Use Python 3.11–3.13 and run these commands from the repository root.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn web.server:app --host 127.0.0.1 --port 8765
```

Open [the studio](http://127.0.0.1:8765/) to enter an equation, edit a truth table or explore SAT formulas. General expressions support up to ten input bits in total.

### Try a 128-bit adder

Open the [wide adder demo](http://127.0.0.1:8765/#adder128), or choose **128 bit** in the studio.

1. Set the example count to 128 and the seed to 0. Select **Learn & verify**.
2. Check the fitted output count and the separate Z3 result. The adder has 256 input pins and 129 outputs including carry-out.
3. Choose **Full carry** to add one to the largest unsigned 128-bit word. Use **Trace** to follow the carry through the recovered stages.
4. Enter your own decimal, hexadecimal or binary operands. Download the run JSON to inspect the wiring and timings.

Wide mode uses a specialized learner. It knows the local sum and carry rules and infers the shuffled pin pairs and output order from random examples. A separate bit-vector reference checks the result across all inputs. A verified model computes the same function as the reference. Its physical implementation can differ.

## Reproduce from the command line

No external circuit files are needed for these examples.

```sh
python -m experiments.arithmetic.sparse_count --widths 128 --rows 128 --seeds 0 --export adder128.smt2
python -m experiments.discovery.local_discovery transfer
python -m experiments.arithmetic.anchor_sweep --curve
```

The first command writes an SMT-LIB equivalence check for a complete candidate. Use a fresh filename for each export. The other two commands evaluate hidden Boolean rules on synthetic circuits and measure the effect of observing different sum bits. Experiment runners print JSON lines or write to the local results directory.

For the exported mismatch query, `unsat` proves equivalence and `sat` gives a counterexample. A timeout, unknown result or incomplete candidate is inconclusive. Sample accuracy alone cannot establish exact recovery.

## Repository layout

| Path | Purpose |
| --- | --- |
| [neural_circuits/hybrid](neural_circuits/hybrid) | Deep peeling, decomposition, sparse arithmetic, learned truth tables and routing |
| [neural_circuits/core](neural_circuits/core) | Circuit definitions, training events and studio integration |
| [web](web) | FastAPI server and browser interface |
| [experiments/arithmetic](experiments/arithmetic) | Addition, carry visibility and scaling |
| [experiments/discovery](experiments/discovery) | Hidden functions, signal verification and shared routing |
| [experiments/identifiability](experiments/identifiability) | Alternative wirings, fault simulation and distinguishing inputs |
| [experiments/decomposition](experiments/decomposition) | Decomposition, control splits and paired comparisons |
| [experiments/benchmarks](experiments/benchmarks) | External benchmark runners |
| [experiments/baselines](experiments/baselines) | Baselines and circuit-size comparisons |
| [experiments/realbench.py](experiments/realbench.py) | Shared benchmark protocol and row provenance |
| [experiments/reporting](experiments/reporting) | Summaries of locally generated runs |
| [experiments/legacy](experiments/legacy) | Earlier experiments and smoke tests |
| [tests](tests) | Unit tests and equivalence checks |

## External data

The studio and synthetic demos work without benchmark downloads. Real-design runs require separately obtained benchmark files under `data/external/`. Examples include `epfl/adder.aig`, `iscas85/c880.bench` and `iwls2020/benchmarks/train/ex00.train.pla`. Some analyses also need matching archived training rows or prior run outputs. Benchmark data, generated artifacts and working notes are excluded from the repository.

## Tests

```sh
python -m pytest -q tests/test_wide_studio.py tests/test_sparse_count.py tests/test_carry_access.py
python -m pytest -q tests
```

The second command includes longer training and solver tests. When comparing runs, record the seed, example budget, query access and verification method. Results obtained with solver feedback measure a different learning setting from passive examples.
