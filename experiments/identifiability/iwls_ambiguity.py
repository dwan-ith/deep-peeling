"""Certify an entire set of consistent wirings using exact integer ranges."""
from pathlib import Path
from math import factorial
import json


def limits(g, ones):
    """Extremes assigning ones among two copies of weights 1,...,2^(g-1)."""
    def minimum(s):
        q,r = divmod(s,2)
        return 2*((1<<q)-1) + (r<<q)
    return minimum(ones),2*((1<<g)-1)-minimum(2*g-ones)


def invariant(a,b,w,g):
    mask = (1<<g)-1
    fixed = (a & ~mask)+(b & ~mask)
    lo,hi = limits(g,(a & mask).bit_count()+(b & mask).bit_count())
    return (fixed+lo)>>(w-1) == (fixed+hi)>>(w-1)


def largest(rows,w):
    # Nested permutation groups. The unwrapped top-bit quotient is constant
    # iff its parity is constant for g <= w-2.
    left,right = 0,w-2
    while left<right:
        mid=(left+right+1)//2
        if all(invariant(a,b,w,mid) for a,b in rows):
            left=mid
        else:
            right=mid-1
    return left


def unique_pairs(rows,w):
    """Known sum bit order, all columns synthesized. Check uniqueness inductively."""
    def col(words,k):
        return sum(((x>>k)&1)<<i for i,x in enumerate(words))
    pins=[col(words,k) for words in zip(*rows) for k in range(w)]
    used=set()
    carry=0
    for k in range(w):
        residual=col([a+b for a,b in rows],k)^carry
        options={}
        matches=[]
        for i,v in enumerate(pins):
            if i in used:
                continue
            matches.extend((j,i) for j in options.get(v^residual,()))
            options.setdefault(v,[]).append(i)
        if len(matches)!=1:
            return False
        i,j=matches[0]
        used.update((i,j))
        carry=(pins[i]&pins[j]) | ((pins[i]^pins[j])&carry)
    return True


def read(path,w):
    rows=[]
    for line in path.read_text().splitlines():
        if not line or line[0] not in "01":
            continue
        pins,label=line.split()
        assert len(pins)==2*w
        a,b=int(pins[:w][::-1],2),int(pins[w:][::-1],2)
        assert ((a+b)>>(w-1))&1 == int(label)
        rows.append((a,b))
    assert len(rows)==6400
    return rows


def trial(i):
    name=f"ex{2*i:02}"
    w=16<<i
    base=Path("data/external/iwls2020/benchmarks")
    rows=[]
    for part,suffix in [("train","train"),("validation","valid"),("test","test")]:
        rows.extend(read(base/part/f"{name}.{suffix}.pla",w))
        g=largest(rows,w)
        count=factorial(2*g)//(1<<g)
        # All words observed on 64 rows distinguish every single cross-weight
        # swap if the 2w input columns have distinct signatures.
        signatures={tuple((row[j]>>k)&1 for row in rows[:64]) for j in (0,1) for k in range(w)}
        yield dict(name=name,w=w,through=part,n=len(rows),g=g,
                   functions=str(count),log2_floor=count.bit_length()-1,
                   all_64_columns_unique=len(signatures)==2*w,
                   all_sums_64_unique=unique_pairs(rows[:64],w))


if __name__=="__main__":
    for i in range(5):
        for result in trial(i):
            print(json.dumps(result))
