import json
from neural_circuits.hybrid.iscas import read_bench
from .interface_compare import run

if __name__=="__main__":
    aig=read_bench("data/external/iscas85/c880.bench")
    for j in (17,21,25):
        print(json.dumps(run(aig,j,"interface_validated",seconds=20)),flush=True)
