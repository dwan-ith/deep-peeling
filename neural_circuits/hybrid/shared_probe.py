"""Learn multi-output logic from batched membership queries, without output labels or EQ."""
from itertools import combinations
import numpy as np
from .local_rules import Graph, Lut
from . import routing, local_rules


def pack(a):
    return int.from_bytes(np.packbits(a,bitorder="little").tobytes(),"little")


def sample(n, ask, seed):
    if not 1 <= n <= 256:
        raise ValueError("This probe budget supports 1 to 256 input pins")
    rng = np.random.default_rng(seed)
    random = rng.integers(0,2,(2048,n),dtype=np.uint8)
    bases = np.vstack([np.zeros(n,np.uint8),np.ones(n,np.uint8),random[:30]])
    flips = np.tile(bases[:,None,:],(1,n,1))
    flips[:,np.arange(n),np.arange(n)] ^= 1
    pairs = np.zeros((n*(n-1)//2,n),np.uint8)
    i,j = np.triu_indices(n,1)
    pairs[np.arange(len(i)),i] = pairs[np.arange(len(j)),j] = 1
    ladder = np.tri(n+1,n,-1,dtype=np.uint8)[:,rng.permutation(n)]
    # Bias inputs independently in two groups. Rare enables can be active
    # while a competing bank is almost entirely disabled.
    classes = ask(np.vstack([bases[:1],flips[0]]))
    group = np.any(classes[1:] != classes[0],axis=1)
    sparse = rng.random((1024,n)) < min(0.5, 2/n)
    balanced = rng.integers(0,2,(1024,n),dtype=np.uint8)
    mixed = np.vstack([np.where(group,sparse,balanced),np.where(group,balanced,sparse)])
    x = np.vstack([bases,flips.reshape(-1,n),random,pairs,ladder,mixed,1-mixed])
    y = np.vstack([classes[:1],ask(x[1:32]),classes[1:],ask(x[32+n:])])
    change = y[32:32+n*32].reshape(32,n,-1) ^ y[:32,None,:]
    # Candidate selectors influence many outputs at once. Probe each address
    # with independent data columns, even when the detected count is wrong.
    influence = change.sum(axis=(0,2))
    rank = np.argsort(-influence)
    k = min(8,int(np.sum(influence>max(32,influence.max()/3))))
    if k and k<n:
        z = rng.integers(0,2,(24*(1<<k),n),dtype=np.uint8)
        z[:,rank[:k]] = (np.arange(len(z))[:,None] >> np.arange(k)) & 1
        x,y = np.vstack([x,z]),np.vstack([y,ask(z)])
    supports={tuple(np.flatnonzero(col)) for col in change.any(axis=0).T}
    extra=[]
    left=4096
    for pins in sorted(supports,key=lambda p:(len(p),p)):
        if not 1<=len(pins)<=8: continue
        idx=x[:,pins] @ (1<<np.arange(len(pins)))
        missing=np.setdiff1d(np.arange(1<<len(pins)),idx)[:left]
        if not len(missing): continue
        z=rng.integers(0,2,(len(missing),n),dtype=np.uint8)
        z[:,pins]=(missing[:,None] >> np.arange(len(pins))) & 1
        extra.append(z)
        left-=len(missing)
        if not left: break
    if extra:
        z=np.vstack(extra)
        x,y=np.vstack([x,z]),np.vstack([y,ask(z)])
    # The weight-two rows also give all derivatives at every one-hot input.
    at_one = np.empty((n,n,y.shape[1]),np.uint8)
    at_one[i,j] = at_one[j,i] = y[32+32*n+len(random):][:len(i)]
    at_one[np.arange(n),np.arange(n)] = y[0]
    change = np.concatenate([change, at_one ^ y[32:32+n,None,:]])
    return x,y,change,rank


def decision(features, target, mask):
    """Peel a constant cofactor and continue only on its complement."""
    path=[]
    while True:
        yes,no = target & mask, ~target & mask
        if not yes or not no:
            return path,int(bool(yes))
        for pin,values in features:
            on = mask & values
            if not on or on == mask:
                continue
            if not on & yes or not on & no:
                path.append((pin,1,int(bool(on & yes))))
                mask ^= on
                break
            off = mask ^ on
            if not off & yes or not off & no:
                path.append((pin,0,int(bool(off & yes))))
                mask = on
                break
        else:
            return None


def cover(raw, target, X, y, limit=500000):
    """Search sparse positive examples for short terms that cover no negative."""
    remaining=target
    terms=[]
    # Low-weight witnesses reduce the search from C(n,4) to C(weight,4).
    positives=np.flatnonzero(y)
    order=positives[np.argsort(X[positives].sum(axis=1))]
    while remaining and len(terms)<64:
        row=next(int(i) for i in order if remaining>>int(i)&1)
        sparse=np.flatnonzero(X[row]).tolist()
        for size in range(1,5):
            for term in combinations(sparse,size):
                limit-=1
                if limit<0: return None
                active=raw[term[0]]
                for i in term[1:]: active &= raw[i]
                if not active & ~target:
                    terms.append(term)
                    remaining &= ~active
                    break
            else:
                continue
            break
        else:
            return None
    return None if remaining else terms


def fit(data, *, tables_only=False, use_parity=True, use_cells=True, use_cover=False):
    X,Y,change,rank = data
    n,m = X.shape[1],Y.shape[1]
    g = Graph(n,[],[None]*m,[])
    methods = ['abstain']*m
    memo = {}
    def gate(pins,t):
        key = Lut(tuple(pins),int(t))
        if key not in memo:
            memo[key] = n+len(g.gates)
            g.gates.append(key)
        return memo[key]
    def import_graph(bank,cols,method):
        mapped=list(range(n))
        for node in bank.gates:
            mapped.append(gate([mapped[i] for i in node.pins],node.table))
        for j,p in zip(cols,bank.outputs,strict=True):
            if p is not None:
                g.outputs[j],methods[j]=mapped[p],method
    if not tables_only:
        bank=routing.fit(X,Y,ranking=rank,max_controls=8)
        if bank is not None:
            return bank,["routing"]*m
    raw=list(map(pack,X.T))
    full=(1<<len(X))-1
    for j,y in enumerate(Y.T):
        target=pack(y)
        if target in (0,full) or target in raw:
            g.outputs[j]=gate([],target==full) if target in (0,full) else raw.index(target)
            methods[j]="constant" if target in (0,full) else "wire"
            continue
        groups={}
        for i,key in enumerate(np.packbits(change[:,:,j],axis=0).T):
            if key.any():
                groups.setdefault(key.tobytes(),[]).append(i)
        pins=sorted(i for group in groups.values() for i in group)
        if not tables_only:
            raw_features=list(enumerate(raw))
            for mode in ("decision","parity"):
                if mode=="decision":
                    features=raw_features
                else:
                    if not use_parity or len(pins)==len(groups): break
                    features=[]
                    for group in groups.values():
                        p,v=group[0],raw[group[0]]
                        for i in group[1:]:
                            p,v=gate([p,i],6),v^raw[i]
                        features.append((p,v))
                result=decision(features,target,full)
                if result is not None:
                    path,bit=result
                    node=gate([],bit)
                    for p,b,val in reversed(path):
                        args=[node,node,p]
                        args[b]=gate([],val)
                        node=gate(args,0xCA)
                    g.outputs[j],methods[j]=node,mode
                    break
        if g.outputs[j] is not None: continue
        if not tables_only and len(pins)>=4 and len(pins)%2==0:
            # Try a nested majority chain of signed literals. At the zero
            # anchor, a pair of opposite polarities reveals which one wins.
            active=[i for i in pins if change[0,i,j]]
            quiet=[i for i in pins if not change[0,i,j]]
            if len(active)==len(quiet):
                wins=change[32:,:,j][np.ix_(quiet,active)]
                k=len(active)
                if sorted(wins.sum(0))==list(range(k)) and sorted(wins.sum(1))==list(range(k)):
                    pairs=list(zip(np.array(active)[np.argsort(wins.sum(0))],
                                   np.array(quiet)[np.argsort(wins.sum(1))[::-1]]))
                    v=0
                    for a,b in pairs:
                        v=(raw[a] & ~raw[b]) | ((raw[a] | ~raw[b]) & v)
                    if (v ^ (full if y[0] else 0))==target:
                        node=gate([],0)
                        for a,b in pairs:
                            node=gate([int(a),gate([int(b)],1),node],232)
                        g.outputs[j]=gate([node],1) if y[0] else node
                        methods[j]="majority"
                        continue
        if not tables_only and len(pins)>3:
            # Interchangeable inputs in an OR group have the same singleton
            # and pair responses, treating duplicate activation as idempotent.
            neighborhoods=change[32:,:,j].copy()
            np.fill_diagonal(neighborhoods,0)
            buckets={}
            for i in pins:
                key=(int(change[0,i,j]),neighborhoods[:,i].tobytes())
                buckets.setdefault(key,[]).append(i)
            if 1<=len(buckets)<=6 and len(buckets)<len(pins):
                idx=np.zeros(len(X),dtype=int)
                for b,group in enumerate(buckets.values()):
                    idx |= X[:,group].any(axis=1).astype(int)<<b
                lut=np.zeros(1<<len(buckets),np.uint8)
                lut[idx]=y
                if np.array_equal(lut[idx],y) and len(np.unique(idx))==len(lut):
                    axes=[]
                    for group in buckets.values():
                        node=group[0]
                        for i in group[1:]: node=gate([node,i],14)
                        axes.append(node)
                    g.outputs[j],methods[j]=gate(axes,pack(lut)),"grouped"
                    continue
        if not tables_only and pins:
            axes=pins
            weights=X[:,pins].sum(axis=1,dtype=int)
            table=np.zeros(len(pins)+1,np.uint8)
            table[weights]=y
            if use_parity and len(groups)<len(pins) and not np.array_equal(table[weights],y):
                axes=[p for p,_ in features]
                weights=sum(np.bitwise_xor.reduce(X[:,block],axis=1).astype(int)
                            for block in groups.values())
                table=np.zeros(len(axes)+1,np.uint8)
                table[weights]=y
            if np.array_equal(table[weights],y) and len(np.unique(weights))==len(table):
                # Shared binary population count, followed by an arbitrary map.
                acc=[]
                for i,pin in enumerate(axes,1):
                    carry=pin
                    for b in range(len(acc)):
                        old=acc[b]
                        acc[b]=gate([old,carry],6)
                        carry=gate([old,carry],8)
                    if i.bit_length()>len(acc): acc.append(carry)
                g.outputs[j],methods[j]=gate(acc,pack(table)),"weight"
                continue
        if 0<len(pins)<=8:
            idx=X[:,pins] @ (1<<np.arange(len(pins)))
            lut=np.zeros(1<<len(pins),np.uint8)
            lut[idx]=y
            if np.array_equal(lut[idx],y):
                g.outputs[j],methods[j]=gate(pins,pack(lut)),"table"
    rest=[j for j,p in enumerate(g.outputs) if p is None]
    if not tables_only and rest and use_cells and n<=64 and m<=64:
        # Include solved siblings as anchors. Train on uniform rows first.
        start=32+32*n
        bank=local_rules.fit(X[start:start+1024],Y[start:start+1024])
        valid=(bank.predict(X)==Y).all(axis=0)
        bank.outputs=[p if ok and g.outputs[j] is None else None
                      for j,(p,ok) in enumerate(zip(bank.outputs,valid))]
        import_graph(bank,range(m),"local")
    if use_cover and not tables_only:
        for j in rest:
            if g.outputs[j] is not None or Y[0,j] or not Y[1,j]: continue
            if (change[:32,:,j] & (X[:32] ^ Y[:32,j,None])).any(): continue
            terms=cover(raw,pack(Y[:,j]),X,Y[:,j])
            if terms:
                root=gate([],0)
                for term in terms:
                    p=term[0]
                    for i in term[1:]: p=gate([p,i],8)
                    root=gate([p,root],14)
                g.outputs[j],methods[j]=root,"cover"
    return g,methods


def learn(n, ask, seed=0, *, use_cover=False):
    """Return a candidate graph, per-output methods and total membership rows."""
    data=sample(n,ask,seed)
    graph,methods=fit(data,use_cover=use_cover)
    return graph,methods,len(data[0])


def permutation_bank(n, ask, max_controls=10):
    """Optional fast path. Outside the positive permutation promise, verify the result."""
    if not 1 <= n <= 256:
        raise ValueError("Expected 1 to 256 input pins")
    basis=ask(np.eye(n,dtype=np.uint8))
    m=basis.shape[1]
    data=np.flatnonzero(basis.any(axis=1))
    controls=np.flatnonzero(~basis.any(axis=1))
    k=len(controls)
    if (m<1 or len(data)!=m or k>max_controls or
            not np.all(basis.sum(axis=0)==1)):
        return None,n
    bits=(m-1).bit_length()
    levels=[list(map(int,data[basis[data].argmax(axis=0)]))]
    if k:
        x=np.zeros(((2**k-1)*bits,n),np.uint8)
        x[:,controls]=(np.repeat(np.arange(1,2**k),bits)[:,None]>>np.arange(k))&1
        x[:,data]=(np.arange(m)>>np.tile(np.arange(bits),2**k-1)[:,None])&1
        if bits:
            ids=(ask(x).reshape(-1,bits,m).transpose(0,2,1) @ (1<<np.arange(bits)))
            if not np.all(np.sort(ids,axis=1)==np.arange(m)):
                return None,n+len(x)
            levels.extend(data[ids].tolist())
        else:
            levels*=2**k
    g=Graph(n,[],[],[],tuple(map(int,controls)))
    cache={}
    for path in zip(*levels):
        level=list(path)
        for s in controls:
            nxt=[]
            for a,b in zip(level[::2],level[1::2]):
                key=Lut((a,b,int(s)),202)
                if a!=b and key not in cache:
                    cache[key]=n+len(g.gates)
                    g.gates.append(key)
                nxt.append(a if a==b else cache[key])
            level=nxt
        g.outputs.append(level[0])
    return g,n+(2**k-1)*bits
