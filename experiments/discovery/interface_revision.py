import json
from neural_circuits.hybrid.iscas import read_bench
from .interface_compare import run

if __name__=="__main__":
    a=read_bench("data/external/iscas85/c880.bench")
    for j in (17,21,25):
        for arm in ("baseline","interface_bool","interface_relevant"):
            print(json.dumps(run(a,j,arm,seconds=20)),flush=True)
