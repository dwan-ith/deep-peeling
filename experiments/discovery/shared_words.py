"""Each arm sees shuffled Boolean pins without word boundaries."""
import json
from .raw_words import trial
from .word_suite import TASKS

if __name__=="__main__":
    for seed in (0,1,2):
        for expr in TASKS:
            for row in trial(expr,seed,comparison=True):
                print(json.dumps(dict(circuit=expr,**row)),flush=True)
