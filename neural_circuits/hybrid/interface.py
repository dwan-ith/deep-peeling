"""Experimental automatic multi-bit interface followed by query decomposition."""
import time
import numpy as np
import z3
from .decomp import DecompLearner, Budget, to_z3


def lookup(values, variables):
    level=[z3.IntVal(int(v)) for v in values]
    for x in variables:
        level=[z3.If(x,b,a) for a,b in zip(level[::2],level[1::2])]
    return level[0]


class InterfaceLearner:
    def __init__(self,ask,n,seed,deadline,*,relevant=False,boolean_code=False,validate=False):
        self.ask,self.n,self.deadline=ask,n,deadline
        self.rng=np.random.default_rng(seed)
        self.seed=seed
        self.block=None
        self.contexts=self.rng.integers(0,2,(32,n),dtype=np.uint8)
        self.events=[]
        self.inner=None
        self.relevant=relevant
        self.boolean_code=boolean_code
        self.discovery_rows=0
        self.validate=validate

    def signatures(self,block):
        q=np.tile(self.contexts,(1<<len(block),1))
        q[:,block]=(np.repeat(np.arange(1<<len(block)),len(self.contexts))[:,None]>>np.arange(len(block)))&1
        y=self.ask(q).reshape(1<<len(block),len(self.contexts))
        self.discovery_rows+=len(q)
        _,reps,codes=np.unique(y,axis=0,return_index=True,return_inverse=True)
        return reps,codes

    def fit(self):
        x=self.contexts[:12]
        y=self.ask(x)
        gradients=[]
        for i in range(self.n):
            q=x.copy()
            q[:,i]^=1
            gradients.append(self.ask(q)^y)
        d=np.array(gradients)
        active=np.flatnonzero(d.any(axis=1)) if self.relevant else np.arange(self.n)
        candidates=set()
        for i in active:
            # Similar activation patterns suggest a local block, without assuming it.
            order=active[np.argsort(np.count_nonzero(d[active]!=d[i],axis=1))]
            for size in (4,6):
                block=tuple(sorted(set([int(i),*[int(v) for v in order if v!=i][:size-1]])))
                if len(block)==size:candidates.add(block)
        best=None
        choices=[]
        for block in sorted(candidates):
            if time.time()>self.deadline: raise Budget()
            reps,codes=self.signatures(block)
            bits=(len(reps)-1).bit_length()
            gain=len(block)-bits
            if gain>0 and len(reps)>1:
                score=(gain,-len(reps))
                if best is None or score>best[0]:best=(score,block,reps,codes)
                choices.append((score,block,reps,codes))
        if self.validate and choices:
            best=None
            self.contexts=np.vstack([self.contexts,self.rng.integers(0,2,(128,self.n),dtype=np.uint8)])
            for _,block,_,_ in sorted(choices,key=lambda c:c[0],reverse=True)[:5]:
                reps,codes=self.signatures(block)
                bits=(len(reps)-1).bit_length()
                if bits<len(block):
                    score=(len(block)-bits,-len(reps))
                    if best is None or score>best[0]:best=(score,block,reps,codes)
        if best is not None:
            _,self.block,self.reps,self.codes=best
            self.rest=[i for i in range(self.n) if i not in self.block]
        self.refit()
        return self

    def refit(self):
        if self.block is None:
            size=self.n
            callback=self.ask
        else:
            self.bits=(len(self.reps)-1).bit_length()
            size=len(self.rest)+self.bits
            def callback(z):
                ids=z[:,:self.bits]@(1<<np.arange(self.bits))
                ids=np.where(ids<len(self.reps),ids,0)
                raw=np.zeros((len(z),self.n),np.uint8)
                raw[:,self.rest]=z[:,self.bits:]
                raw[:,self.block]=(self.reps[ids,None]>>np.arange(len(self.block)))&1
                return self.ask(raw)
        self.inner=DecompLearner(callback,size,seed=self.seed,deadline=self.deadline,
                                 T=8,r_support=32,m_pairs=8,v_check=128)
        self.inner.fit()

    def symbolic(self,xs):
        if self.block is None:return to_z3(self.inner.root,xs)
        if self.boolean_code:
            derived=[]
            for b in range(self.bits):
                level=[z3.BoolVal(bool(int(c)>>b&1)) for c in self.codes]
                for i in self.block:
                    level=[z3.If(xs[i],high,low) for low,high in zip(level[::2],level[1::2])]
                derived.append(level[0])
            derived += [xs[i] for i in self.rest]
        else:
            code=lookup(self.codes,[xs[i] for i in self.block])
            derived=[(code/(1<<b))%2==1 for b in range(self.bits)]+[xs[i] for i in self.rest]
        return to_z3(self.inner.root,derived)

    def repair(self,x):
        if self.block is None:
            self.inner.repair(x)
            return
        key=int(x[list(self.block)]@(1<<np.arange(len(self.block))))
        c=int(self.codes[key])
        representative=x.copy()
        representative[list(self.block)]=(int(self.reps[c])>>np.arange(len(self.block)))&1
        values=self.ask(np.stack([x,representative]))
        if values[0]!=values[1]:
            self.contexts=np.vstack([self.contexts,x])
            self.reps,self.codes=self.signatures(self.block)
            self.events.append("split interface")
            self.refit()
        else:
            encoded=np.concatenate([(c>>np.arange(self.bits))&1,x[self.rest]]).astype(np.uint8)
            self.events.append("repair quotient")
            self.inner.repair(encoded)
