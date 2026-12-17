"""Known word boundaries, no operator hint. Includes out-of-grammar controls."""
import json
from web.expressions import learn

TASKS = ["a + b", "a - b", "a * b", "a / b", "a % b", "a < b", "a == b",
         "max(a,b)", "min(a,b)", "a ^ b", "a & b", "a | b", "a << 2", "a >> 1",
         "s ? b : a", "maj(a,b,c)", "popcount(a)", "popcount(a) >= 2", "(a ^ b) + c",
         "(a + b) ^ (c + d)", "(a * b) + (c * d)", "(a & b) | (c & d)",
         "((a + b) * c) ^ d", "(a + b) * (c + d)", "popcount(a ^ b)"]

if __name__ == "__main__":
    for width in (8,32,128):
        for seed in (41,42,43):
            for expr in TASKS:
                row=learn(expr,width,128,seed)
                row.pop("examples",None)
                print(json.dumps(row),flush=True)
