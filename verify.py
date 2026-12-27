"""Exact tests for the 117/25 bound. Python 3.9+, standard library.
The simplex, cut, fill, block, integral DP, and several adversarial fixtures
are adapted from the supplied M3_Q95_141_METRIC_CAPACITATED_FACILITY verifier.
There are no runtime dependencies on its files."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
from fractions import Fraction as Q
from itertools import combinations, product, permutations
from collections import Counter, deque
from random import Random

if not __debug__:
    raise SystemExit("Assertions are required")

# Distinct client indices 0,...,n-1 and site nodes n+i.
K = Q(117,25)
A0 = 1/K
B = Q(12,25)
T0 = 1-B
ALPHA = 1/T0
LAM = 3*ALPHA-1
LIMIT = (K-ALPHA)/2
SLACK = Q(1,1000)
SPLIT = Q(9,10)
RATES = (Q(259,100), Q(47,20))
rng = Random(95141)
stats = Counter()
ZERO = Q(0)
ONE = Q(1)


def dot(a,x):
    return sum((v*x[j] for j,v in a.items()), ZERO)


def axpy(a,t,b):
    """Modify sparse a by adding t b."""
    if t:
        for j,v in b.items():
            w = a.get(j,0) + t*v
            if w:
                a[j] = w
            else:
                a.pop(j,None)


def simplex(n,rows,c):
    """Tiny independent two-phase exact simplex. Max c x, A x <= b, x >= 0.
    Returns a certified optimal primal and dual, or None and a Farkas vector.
    Bland ordering. Each row represents basic = rhs - coefficients*nonbasic.
    """
    N = n+len(rows)
    B, rhs, tab = [], [], []
    for i,(a,b) in enumerate(rows):
        sign = -1 if b<0 else 1
        r = {j:Q(v)*sign for j,v in a.items() if v}
        if b<0:
            r[n+i] = -ONE
        B.append(n+i if b>=0 else N+i)
        rhs.append(abs(Q(b)))
        tab.append(r)

    def pivot(i,j):
        old = B[i]
        piv = tab[i].pop(j)
        B[i] = j
        tab[i][old] = ONE
        tab[i] = {k:v/piv for k,v in tab[i].items()}
        rhs[i] /= piv
        for h,row in enumerate(tab):
            a = row.pop(j,0)
            if a:
                rhs[h] -= a*rhs[i]
                axpy(row,-a,tab[i])
        return rhs[i],tab[i]

    def phase(obj):
        r = {j:Q(v) for j,v in obj.items() if v}
        val = ZERO
        for i,j in enumerate(B):
            a = r.pop(j,0)
            if a:
                val += a*rhs[i]
                axpy(r,-a,tab[i])
        while True:
            j = min((j for j,v in r.items() if v>0),default=None)
            if j is None:
                break
            cand = [(rhs[i]/row[j],B[i],i) for i,row in enumerate(tab)
                    if row.get(j,0)>0]
            assert cand, "unbounded test LP"
            _,_,i = min(cand)
            a = r.pop(j)
            z,row = pivot(i,j)
            val += a*z
            axpy(r,-a,row)
        dual = [-r.get(n+i,ZERO) for i in range(len(rows))]
        assert all(v>=0 for v in dual)
        assert val==sum(v*b for v,(_,b) in zip(dual,rows))
        excess = {}
        for v,(row,_) in zip(dual,rows):
            axpy(excess,v,row)
        assert all(excess.get(j,0)>=obj.get(j,0) for j in range(n))
        return val,dual

    val,dual = phase({j:-1 for j in B if j>=N})
    if val<0:
        return None,dual
    assert val==0
    for i,j in enumerate(B):
        if j>=N:
            assert rhs[i]==0
            enter = min((k for k in tab[i] if k<N),default=None)
            if enter is not None:
                pivot(i,enter)
    for row in tab:
        for j in list(row):
            if j>=N:
                del row[j]
    val,dual = phase(c)
    x = [ZERO]*n
    for i,j in enumerate(B):
        if j<n:
            x[j] = rhs[i]
        if j>=N:
            assert not tab[i] and rhs[i]==0
    assert min(x,default=0)>=0 and val==dot(c,x)
    assert all(dot(row,x)<=b for row,b in rows)
    return x,dual


def maxcut(n,u,x,U,t):
    """Edmonds-Karp with rational capacities, plus a min-cut certificate."""
    s,e = -1,-2
    cap = {(s,j):ONE for j in range(n)}
    cap.update({(j,n+i):x[i][j]/t for i in U for j in range(n)})
    cap.update({(n+i,e):Q(u[i]) for i in U})
    adj = {v:[] for v in range(-2,n+len(u))}
    res = Counter(cap)
    for j,k in cap:
        adj[j].append(k)
        adj[k].append(j)
    while True:
        tree = {s:None}
        queue = deque([s])
        while queue:
            j = queue.popleft()
            for k in adj[j]:
                if k not in tree and res[j,k]>0:
                    tree[k]=j
                    queue.append(k)
        if e not in tree:
            break
        k,edges = e,[]
        while k!=s:
            edges.append((tree[k],k))
            k = tree[k]
        z = min(res[edge] for edge in edges)
        for j,k in edges:
            res[j,k] -= z
            res[k,j] += z
    R = tuple(j for j in range(n) if j in tree)
    T = tuple(i for i in U if n+i in tree)
    h = [[res[n+i,j] if i in U else ZERO for j in range(n)] for i in range(len(u))]
    assert sum(map(sum,h)) == sum(c for (j,k),c in cap.items() if j in tree and k not in tree)
    for i in U:
        assert sum(h[i])<=u[i] and all(0<=v<=x[i][j]/t for j,v in enumerate(h[i]))
        if i in T:
            assert sum(h[i][j] for j in R)==u[i]==sum(h[i])
        else:
            assert all(h[i][j]==x[i][j]/t for j in R)
    for j in range(n):
        assert sum(row[j] for row in h)<=1
        if j not in R:
            assert sum(h[i][j] for i in U if i not in T)==1
    return R,T,h


def fills(R,T,u,d,n):
    slots = tuple(i for i in T for _ in range(u[i]))
    for clients in permutations(R,len(slots)):
        yield sum(d[j][n+i] for j,i in zip(clients,slots)),clients,slots


def fill(R,T,u,d,n):
    G,clients,slots = min(fills(R,T,u,d,n))
    return G,dict(zip(clients,slots))


def direct_paths(R,T,g,p,n,reverse=False):
    """Integral witness, independently of the block LP."""
    buckets = {i:sorted([j for j in g if g[j]==i],reverse=reverse) for i in T}
    seen = set()
    for s in R:
        if s in g:
            continue
        j,path = s,[s]
        while True:
            assert j not in seen
            seen.add(j)
            i = p[j]
            path.append(n+i)
            if i not in T:
                break
            j = buckets[i].pop()
            path.append(j)
        # A site can recur in the injection proof. Erase the intervening cycle.
        simple = []
        for k in path:
            if k in simple:
                simple = simple[:simple.index(k)]
            simple.append(k)
        yield tuple(simple)


def block(n,u,R,T,g,master,d,box=False):
    """Solve the frozen multicommodity test, or project a certified Farkas cut.
    Master variables y_i then x_ij, matrix stored as site rows.
    """
    m = len(u)
    W = [j for j in R if j not in g]
    arcs = [(j,n+i) for j in R for i in range(m)] + [(n+i,j) for j,i in g.items()]
    var = {(s,e):k for k,(s,e) in enumerate(product(W,arcs))}
    rows,aff = [],[]
    def add(a,b=0,idx=None,mul=1):
        rows.append((a,Q(b) if idx is None else mul*master[idx]))
        aff.append((b,idx,mul))
    for e in arcs:
        j,v = e
        a = {var[s,e]:1 for s in W}
        if j<n:
            add(a,idx=m+(v-n)*n+j)
        else:
            add(a,1)
    for s in W:
        for v in list(R)+[n+i for i in T]:
            a = {var[s,e]:(1 if e[0]==v else -1) for e in arcs if v in e}
            add(a,int(v==s))
            add({j:-c for j,c in a.items()},-int(v==s))
        for i in range(m):
            if i not in T:
                add({var[s,(j,n+i)]:1 for j in R},idx=i)
    if box:
        for i in range(m):
            if i not in T:
                add({var[s,(j,n+i)]:1 for j in R for s in W},idx=i,mul=u[i])
    # Minimize total length with a unit hop surcharge to eliminate cycles.
    obj = {v:-1-d[e[0]][e[1]] for (_,e),v in var.items()}
    sol,dual = simplex(len(var),rows,obj)
    if sol is None:
        a,b = {},ZERO
        for c,(const,j,mul) in zip(dual,aff):
            b += c*const
            if j is not None:
                axpy(a,-c,{j:mul})
        assert dot(a,master)>b
        return None,(a,b)
    paths = Counter()
    for s in W:
        flow = {e:sol[var[s,e]] for e in arcs if sol[var[s,e]]}
        q = ZERO
        while q<1:
            nodes = [s]
            while nodes[-1]<n or nodes[-1]-n in T:
                v = next(v for (j,v),z in flow.items() if j==nodes[-1] and z)
                assert v not in nodes
                nodes.append(v)
            edges = list(zip(nodes,nodes[1:]))
            w = min(flow[e] for e in edges)
            paths[tuple(nodes)] += w
            for e in edges:
                flow[e]-=w
            q += w
        assert q==1 and not any(flow.values())
    return paths,None


def matrix(m,n):
    return [[ZERO]*n for _ in range(m)]


def distances(loc,graph=False):
    n = len(loc)
    if not graph:
        return [[abs(x-y) for y in loc] for x in loc]
    d = [[0]*n for _ in loc]
    for i,j in combinations(range(n),2):
        d[i][j]=d[j][i]=rng.randint(1,28)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                d[i][j]=min(d[i][j],d[i][k]+d[k][j])
    return d


def integral(n,u,f,d,allowed=None):
    """Independent subset DP. If allowed is given, charge all its fees."""
    S = range(len(u)) if allowed is None else sorted(allowed)
    dp = {0:0}
    for i in S:
        nxt = dict(dp)
        price = f[i] if allowed is None else 0
        for mask,value in dp.items():
            free = [j for j in range(n) if not (mask>>j)&1]
            for k in range(1,min(u[i],len(free))+1):
                for clients in combinations(free,k):
                    cost = value+price+sum(d[j][n+i] for j in clients)
                    new = mask+sum(1<<j for j in clients)
                    if cost<nxt.get(new,cost+1):
                        nxt[new]=cost
        dp=nxt
    return dp[(1<<n)-1]+(0 if allowed is None else sum(f[i] for i in S))



def allowance(y):
    return min(B,T0-SLACK-y)


def transfer(n,u,f,y,d,z,I,W,scale):
    """Only sites still closed. Work in units before scaling the columns."""
    m=len(u)
    active={s for s in W if scale[s]}
    mult=[ONE]*m
    kept=matrix(m,n)
    send=matrix(m,m)
    receivers=set()
    grid=1000*m*n
    M=ZERO
    while True:
        r={s:sum(mult[i]*z[i][s] for i in I) for s in active}
        active={s for s in active if r[s]>B}
        if not active:
            break
        X={(i,s):mult[i]*z[i][s]*scale[s] for i in I for s in active}
        w={i:sum(X[i,s] for s in active) for i in I}
        rows=[i for i in I if w[i]]
        b={i:mult[i]*y[i]/allowance(y[i]) for i in rows}
        C={i:sum(d[n+i][s]*X[i,s] for s in active) for i in rows}
        V={i:f[i]*b[i]+2*C[i] for i in rows}
        candidates=[]
        avg=ZERO
        for p in rows:
            q={i:sum(X[p,s]*X[i,s]/(scale[s]*r[s]) for s in active) for i in rows}
            assert sum(q.values())==w[p]
            sig={i:q[i]/(b[p]*w[i]) for i in rows}
            assert all(0<=v<=1 for v in sig.values())
            sig[p]=ONE
            assert sum(sig[i]*w[i] for i in rows)<=ALPHA*(T0-SLACK)*u[p]
            diff={i:d[n+i][n+p]*w[i]-V[i] for i in rows}
            gap=f[p]+sum(sig[i]*diff[i] for i in rows)
            avg+=b[p]*gap
            if gap<=0:
                candidates.append((gap,p,sig,diff))
            else:
                stats['expensive_pivots']+=1
        assert avg<=0 and candidates
        # Least slack among legal candidates to stress the accounting.
        gap,p,sig,diff=max(candidates)
        assert p not in receivers
        receivers.add(p)
        for i in rows:
            raw=mult[i]*(1-sig[i])*grid
            k=raw//1
            if raw!=k:
                if diff[i]>0:
                    k+=1
                    stats['round_up']+=1
                else:
                    stats['round_down']+=1
            new=Q(k,grid)
            assert 0<=new<=mult[i]
            sig[i]=1-new/mult[i]
            for s in active:
                h=(mult[i]-new)*z[i][s]
                kept[i][s]+=h
                send[i][p]+=h*scale[s]
                M+=h*scale[s]*d[n+i][n+p]
            mult[i]=new
        assert f[p]+sum(sig[i]*diff[i] for i in rows)<=gap<=0
        assert sum(send[i][p] for i in I)<=u[p] and mult[p]==0
        stats['pivots']+=1
    for s in W:
        if scale[s]:
            assert all(0<=kept[i][s]<=z[i][s] for i in I)
            loss=sum(z[i][s]-kept[i][s] for i in I)
            assert 0<=loss<=B
            stats['positive_loss']+=int(loss>0)
    for i in I:
        assert sum(send[i])==sum(kept[i][s]*scale[s] for s in W)
    assert sum(f[i] for i in receivers)+M<=sum(
        f[i]*y[i]/allowance(y[i]) for i in I)+2*sum(
        d[n+i][s]*scale[s]*kept[i][s] for s in W for i in I)
    stats['multi_pivot_runs']+=int(len(receivers)>1)
    return receivers,kept,send,M


def chance(y):
    c=allowance(y)
    p=y*(K*c-1)/(c-y)
    assert 0<=p<1 and p+(1-p)*y/c==K*y
    return p


def prepare(I,W,f,y,z,weight):
    """One independent coin per small site. weight[i][s] is the total 2A+D."""
    probs={i:chance(y[i]) for i in I}
    starts={}
    for s in W:
        r=sum((z[i][s] for i in I),ZERO)
        if r<=B:
            stats['H_only']+=1
            continue
        rate=RATES[int(r>SPLIT)]
        delta=ALPHA*(r-B)
        total=sum(weight[i][s] for i in I)
        penalty=LAM*total
        entries=[]
        for i in I:
            if not z[i][s]:
                continue
            price=delta*weight[i][s]/z[i][s]
            c=rate*z[i][s]/probs[i]
            assert 0<c<=z[i][s]/y[i]<=1
            assert delta*c+ALPHA*z[i][s]<=z[i][s]/y[i]
            if price<=penalty:
                entries.append((price,i,c))
            else:
                stats['clipped']+=1
        starts[s]=(delta,penalty,sorted(entries))
        stats['rate_'+str(rate)]+=1
    return probs,starts


def expectation(I,f,y,probs,starts):
    value=sum(f[i]*(probs[i]+(1-probs[i])*y[i]/allowance(y[i])) for i in I)
    for delta,penalty,entries in starts.values():
        v=penalty
        for price,i,c in reversed(entries):
            q=c*probs[i]
            assert v>=price
            v=q*price+(1-q)*v
        value+=v
    return value


def realize(m,n,I,W,probs,starts):
    """Evaluate actual direct services, without using the expectation routine."""
    assert all(v in (0,1) for v in probs.values())
    early={i for i in I if probs[i]}
    direct=matrix(m,n)
    scale={s:ZERO for s in W}
    extra=ZERO
    for s,(delta,penalty,entries) in starts.items():
        rem=ONE
        for price,i,c in entries:
            if i in early:
                extra+=price*c*rem
                direct[i][s]=delta*c*rem
                rem*=1-c
        scale[s]=ALPHA*rem
        extra+=penalty*rem
        assert sum(direct[i][s] for i in I)+delta*rem==delta
    return early,direct,scale,extra


def fix_coins(n,I,W,f,y,z,weight,exhaust=False):
    probs,starts=prepare(I,W,f,y,z,weight)
    value=expectation(I,f,y,probs,starts)
    F=sum(f[i]*y[i] for i in I)
    assert value<=K*F+LIMIT*sum(weight[i][s] for i in I for s in W)
    if exhaust:
        mass=out=ZERO
        for bits in product((ZERO,ONE),repeat=len(I)):
            v=dict(zip(I,bits))
            q=ONE
            for i in I:
                q*=probs[i] if v[i] else 1-probs[i]
            early,direct,scale,cost=realize(len(y),n,I,W,v,starts)
            cost+=sum(f[i] if i in early else f[i]*y[i]/allowance(y[i]) for i in I)
            for i in early:
                for s in starts:
                    assert y[i]*(direct[i][s]+scale[s]*z[i][s])<=z[i][s]
            mass+=q
            out+=q*cost
            stats['coin_patterns']+=1
        assert mass==1 and out==value
    for i in I:
        p=probs[i]
        probs[i]=ZERO
        lo=expectation(I,f,y,probs,starts)
        probs[i]=ONE
        hi=expectation(I,f,y,probs,starts)
        assert value==(1-p)*lo+p*hi
        probs[i]=ONE if hi<lo else ZERO
        value=min(lo,hi)
        stats['early' if probs[i] else 'late']+=1
        if y[i]:
            stats['variable_allowance' if allowance(y[i])<B else 'flat_allowance']+=1
    early,direct,scale,cost=realize(len(y),n,I,W,probs,starts)
    assert cost+sum(f[i] if i in early else f[i]*y[i]/allowance(y[i]) for i in I)==value
    return early,direct,scale,value


def round_point(n,u,f,d,point,scenarios=None,box=False,exhaust=False):
    m,t,a = len(u),T0,A0
    F,D = tuple(range(m)),tuple(range(n))
    y = point[:m]
    x = [point[m+i*n:m+(i+1)*n] for i in F]
    assert all(0<=v<=1 for v in point)
    if not box:
        assert all(sum(x[i])<=u[i]*y[i] and all(q<=y[i] for q in x[i]) for i in F)
        assert all(sum(x[i][j] for i in F)==1 for j in D)
    U = tuple(i for i in F if y[i]>=a)
    I = tuple(i for i in F if i not in U)
    R,T,h = maxcut(n,u,x,U,t)
    H = [i for i in U if i not in T]
    E = [j for j in D if j not in R]
    G,g = fill(R,T,u,d,n)
    W = [j for j in R if j not in g]
    def C(L,K):
        return sum((d[j][n+i]*x[i][j] for i in L for j in K),ZERO)
    assert G<=C(T,R)/t
    if scenarios is None:
        paths,cut = block(n,u,R,T,g,point,d,box)
        if cut is not None:
            return cut
        stats['flow_LPs']+=1
    else:
        paths = Counter()
        for k,p in enumerate(scenarios):
            for P in direct_paths(R,T,g,p,n,k%2):
                paths[P]+=Q(1,len(scenarios))
    z = matrix(m,n)
    forward,back = Counter(),Counter()
    lengths = {}
    for P,v in paths.items():
        s,i=P[0],P[-1]-n
        assert s in W and i not in T and len(P)==len(set(P))
        z[i][s]+=v
        A=backlen=0
        for k in range(0,len(P)-1,2):
            j,l = P[k],P[k+1]-n
            forward[l,j]+=v
            if k+2<len(P):
                c=P[k+2]
                assert g[c]==l
                back[l,c]+=v
                A+=d[j][n+l]
                backlen+=d[n+l][c]
        end=d[P[-2]][P[-1]]
        assert backlen<=A and d[s][n+i]<=A+backlen+end
        assert A+backlen+end<=2*A+end
        lengths[P]=A,backlen,end
        stats['paths']+=1
        stats['long_paths']+=int(len(P)>=6)
    assert all(v<=x[i][j] for (i,j),v in forward.items())
    assert all(v<=1 for v in back.values())
    for s in W:
        assert sum(z[i][s] for i in F)==1 and all(z[i][s]<=y[i] for i in F)
    assert all(sum(z[i])<=u[i]*y[i] for i in F)
    stats['mixed_cuts']+=int(bool(E and H and T and W))
    stats['shared_reverse']+=int(any(sum((n+i,j) in zip(P,P[1:]) for P in paths)>1 for i,j in back))
    stats['H_terminals']+=int(any(sum(z[i])>0 for i in H))
    weight=matrix(m,n)
    for P,v in paths.items():
        A,backlen,end=lengths[P]
        weight[P[-1]-n][P[0]]+=v*(2*A+end)
    early,direct,scale,value=fix_coins(n,I,W,f,y,z,weight,exhaust)
    late=[i for i in I if i not in early]
    J,kept,send,M=transfer(n,u,f,y,d,z,late,W,scale)
    assert not J.intersection(early)
    for i in early:
        kept[i]=z[i][:]
    hfactor={}
    theta={}
    for s in W:
        r=sum((z[i][s] for i in I),ZERO)
        q=sum(kept[i][s] for i in I)
        hfactor[s]=ALPHA if r>B else 1/(1-r)
        theta[s]=ZERO
        if scale[s]:
            assert r>B and q>=r-B>0
            theta[s]=scale[s]*(r-B)/q
            assert 0<theta[s]<=scale[s]
            stats['inflated']+=int(theta[s]>1)
            stats['deflated']+=int(theta[s]<1)
        assert hfactor[s]*(1-r)+sum(direct[i][s] for i in I)+theta[s]*q==1
        for i in early:
            if y[i]:
                assert y[i]*(direct[i][s]+scale[s]*z[i][s])<=z[i][s]
                stats['dual_use']+=int(bool(direct[i][s] and theta[s]*z[i][s]))
    X=matrix(m,n)
    for j,i in g.items():
        X[i][j]=ONE
    for j in E:
        for i in H:
            X[i][j]=h[i][j]
    def service():
        return sum(X[i][j]*d[j][n+i] for j in D for i in F)
    base=service()
    assert base<=G+ALPHA*C(H,E)
    hprice=tail=exchange=movement=ZERO
    for P,v in paths.items():
        s,i=P[0],P[-1]-n
        A,backlen,end=lengths[P]
        if i in H:
            mass=v*hfactor[s]
            ordinary=v
            hprice+=ALPHA*v*(A+end)
        else:
            k=v*kept[i][s]/z[i][s]
            mass=k*theta[s]
            ordinary=min(k,mass)
            X[i][s]+=v*direct[i][s]/z[i][s]
            tail+=v*end
            movement+=2*scale[s]*k*d[n+i][s]
            assert mass*(A+backlen+end)-2*ordinary*backlen+2*scale[s]*k*d[n+i][s] <= (
                k*scale[s]*((6-2/ALPHA)*A+3*end))
        assert 0<=ordinary<=v and mass>=ordinary
        exchange+=mass*(A+backlen+end)-2*ordinary*backlen
        for j in range(0,len(P)-1,2):
            src,l=P[j],P[j+1]-n
            X[l][src]+=ordinary
            if j+2<len(P):
                X[l][P[j+2]]-=ordinary
        X[i][s]+=mass-ordinary
    directprice=sum(direct[i][s]*weight[i][s]/z[i][s] for s in W for i in early if z[i][s])
    assert service()<=base+exchange+directprice
    assert all(min(row)>=0 for row in X)
    assert all(sum(X[i][j] for i in F)==1 for j in D)
    assert all(sum(X[i])<=u[i] for i in set(U)|early)
    assert all(sum(X[i])==sum(kept[i][s]*theta[s] for s in W) for i in late)
    prev=service()
    # Pool actual terminal service, including clients different from the starts.
    original={i:X[i][:] for i in late}
    for i in late:
        X[i]=[ZERO]*n
    for i in late:
        space=send[i][:]
        for j,v in enumerate(original[i]):
            for p in sorted(J):
                move=min(space[p],v)
                X[p][j]+=move
                space[p]-=move
                v-=move
            assert v==0
    assert service()<=prev+M
    opened=set(U)|early|J
    assert all(sum(X[i])<=(u[i] if i in opened else 0) and min(X[i])>=0 for i in F)
    frac=service()+sum(f[i] for i in opened)
    fees=sum(f[i]*y[i] for i in F)
    assert exchange+movement<=hprice+tail+sum(
        scale[s]/ALPHA*LAM*weight[i][s] for s in W for i in I)
    proxy=base+sum(f[i] for i in U)+value+hprice+tail
    bound=K*fees+K*C(T,R)+ALPHA*C(H,R)+ALPHA*C(H,E)+(LIMIT+1)*C(I,R)
    assert frac<=proxy<=bound<=K*(fees+C(F,D))
    actual=integral(n,u,f,d,opened)
    assert actual<=frac
    stats['full_runs']+=1
    stats['both_stages']+=int(bool(J and early))
    stats['fractional_runs']+=int(any(0<val<1 for val in point))
    return None


def point_of(u,scenarios):
    m,n=len(u),len(scenarios[0])
    assert all(all(p.count(i)<=u[i] for i in range(m)) for p in scenarios)
    return [Q(sum(i in p for p in scenarios),len(scenarios)) for i in range(m)]+[
        Q(sum(p[j]==i for p in scenarios),len(scenarios)) for i in range(m) for j in range(n)]


def natural_rows(n,u):
    m=len(u)
    rows=[]
    for i in range(m):
        row={i:-u[i]}
        for j in range(n):
            row[m+i*n+j]=1
            rows.append(({m+i*n+j:1,i:-1},0))
        rows.extend([(row,0),({i:1},1)])
    for j in range(n):
        row={m+i*n+j:1 for i in range(m)}
        rows.extend([(row,1),({k:-1 for k in row},-1)])
    return rows


def vertex_search(n,u,f,d,restrictions=()):
    """Iterated exact LP solves on the cuts encountered, for testing only."""
    m=len(u)
    rows=natural_rows(n,u)+list(restrictions)
    c={i:-v for i,v in enumerate(f)}
    c.update({m+i*n+j:-d[j][n+i] for i in range(m) for j in range(n)})
    for it in range(40):
        point,_=simplex(m*(n+1),rows,c)
        assert point is not None
        stats['vertices']+=1
        stats['fractional_vertices']+=int(any(v.denominator!=1 for v in point))
        cut=round_point(n,u,f,d,point)
        if cut is None:
            if not restrictions:
                assert -dot(c,point)<=integral(n,u,f,d)
            stats['successful_vertices']+=1
            stats['successful_fractional_vertices']+=int(any(v.denominator!=1 for v in point))
            return
        a,b=cut
        assert all(v<=0 for v in a.values()) and dot(a,point)>b
        # Checking minimal openings suffices by monotonicity, even for unused sites.
        for p in product(range(m),repeat=n):
            if all(p.count(i)<=u[i] for i in range(m)):
                assert sum(a.get(i,0) for i in set(p))+sum(a.get(m+i*n+j,0) for j,i in enumerate(p))<=b
                stats['cut_comparisons']+=1
        rows.append(cut)
        stats['separations']+=1
    raise AssertionError("test iteration cap")


def subsets(L):
    for k in range(len(L)+1):
        yield from combinations(L,k)


def attack_fill():
    n,u=4,(1,2,3)
    for loc in ([1,4,7,11,0,5,9],[1,1,3,3,0,2,6],list(range(7)),None):
        d=distances(loc) if loc else [[int(i!=j) for i in range(7)] for j in range(7)]
        opts=[p for p in product(range(3),repeat=n) if all(p.count(i)<=u[i] for i in range(3))]
        for R,T in product(subsets(range(n)),subsets(range(3))):
            if sum(u[i] for i in T)>len(R):
                continue
            choices=list(fills(R,T,u,d,n))
            cheap=min(choices)[0]
            for G,owners,slots in choices:
                if G!=cheap:
                    continue
                g=dict(zip(owners,slots))
                for p,rev in product(opts,[False,True]):
                    seen=set()
                    out=Counter()
                    for path in direct_paths(R,T,g,p,n,rev):
                        assert not seen.intersection(path[::2])
                        seen.update(path[::2])
                        out[path[-1]-n]+=1
                        replaced=dict(g)
                        A=B=0
                        for k in range(0,len(path)-2,2):
                            src,site,c=path[k:k+3]
                            A+=d[src][site]
                            B+=d[site][c]
                            del replaced[c]
                            replaced[src]=site-n
                            stats['pairwise_failures']+=int(d[site][c]>d[src][site])
                        assert Counter(replaced.values())==Counter(g.values())
                        assert sum(d[j][n+i] for j,i in replaced.items())==G+A-B>=G
                        assert d[path[0]][path[-1]]<=2*A+d[path[-2]][path[-1]]
                    assert sum(out.values())==len(R)-len(g)
                    assert all(i not in T and v<=sum(p[j]==i for j in R) for i,v in out.items())
                    stats['fill_comparisons']+=1
    # Negative controls. On the line, sites 0,100 and clients 1,99.
    # Wrong fill takes client 99. The free client costs 99 instead of at most 3.
    d=distances([1,99,0,100])
    assert d[0][3]==99>2*d[0][2]+d[1][3]==3
    # A minimum fill can have a more expensive reverse step on a later arc.
    # Enumerate a witness and check its full path comparison.
    witness=None
    for a,b,c,h,k in permutations(range(7),5):
        d=distances([a,b,c,h,k])
        G,g=fill((0,1,2),(0,1),(1,1),d,3)
        if g=={1:0,2:1} and d[1][4]<d[2][4]:
            assert d[0][3]+d[1][4]>=G
            witness=(a,b,c,h,k)
            break
    assert witness
    # On a tight tie, shortcut length really can be 2 A + D.
    d=distances([-1,1,0,2])
    assert d[0][3]==2*d[0][2]+d[1][3]==3


def attack_vertices():
    for n in (7,8,9):
        u=[n-1,n]
        d=[[int(i!=j) for i in range(n+2)] for j in range(n+2)]
        before=stats['separations']
        vertex_search(n,u,[0,10],d)
        assert stats['separations']>before
    # Genuine unrestricted optima. Each client has n-1 cheap neighbors.
    # The uniform 1/(n-1) off-diagonal vertex saturates all capacity bounds.
    for n in (8,9):
        u=[n-1]*n
        d=[[int(i!=j)+int(abs(i-j)==n) for i in range(2*n)] for j in range(2*n)]
        before=stats['both_stages']
        vertex_search(n,u,[1]*n,d)
        assert stats['both_stages']==before+1
    for trial in range(55):
        n,m=rng.randrange(2,6),rng.randrange(2,6)
        u=[rng.randint(1,n) for _ in range(m)]
        if sum(u)<n:
            u[0]=n
        d=distances(rng.sample(range(50),n+m),trial%2)
        f=[rng.randrange(0,36) for i in u]
        vertex_search(n,u,f,d)
    # Additional restricted vertices for stress only. The opening caps are
    # test input constraints supplying small entries, never validity cuts.
    for j in range(5):
        n,m=3,11
        d=distances(rng.sample(range(60),n+m),j%2)
        vertex_search(n,[3]*m,[rng.randrange(9) for _ in range(m)],d,
                      [({i:1},Q(1,9)) for i in range(m)])


def box_tests():
    # MFN box master. Arbitrarily enlarge x in feasible mixtures, violating natural
    # bounds while preserving every fixed MFN test by monotonicity.
    n=4
    d=distances([0,10,20,50,9,19,51]+list(range(22,32)))
    u=[1,1,2]+[2]*10
    f=list(range(len(u)))
    S=[(0,1,i,2) for i in range(3,9)]+[(i,0,1,2) for i in range(9,13)]+[(2,0,1,2)]
    for trial in range(12):
        point=point_of(u,S)
        m=len(u)
        i=3+trial%10
        for j in range(n):
            point[m+n*i+j]=ONE
        assert sum(point[m+n*i:m+n*i+n])>u[i]*point[i]
        assert round_point(n,u,f,d,point,box=True) is None
    # Without terminal sum bounds, two starts can each send 1/7 to every
    # small site. Seven unit capacities times 1/7 give only one unit in total.
    n=2
    u=[1]*7
    d=distances(range(9))
    point=[Q(1,7)]*7+[ONE]*14
    assert block(n,u,(0,1),(),{},point,d)[0] is not None
    a,b=round_point(n,u,[1]*7,d,point,box=True)
    assert dot(a,point)>b
    for p in permutations(range(7),2):
        assert dot(a,point_of(u,[p]))<=b


def attack_paths():
    n=4
    d=distances([0,10,20,50,9,19,51]+list(range(22,32)))
    u=[1,1,2]+[2]*10
    f=list(range(len(u)))
    S=[(0,1,i,2) for i in range(3,9)]+[(i,0,1,2) for i in range(9,13)]+[(2,0,1,2)]
    point=point_of(u,S)
    # h directly sends a positive amount from client 0 to H in this instance.
    # Keeping it along with all regenerated unit coverage overfills the column.
    m=len(u)
    x=[point[m+i*n:m+(i+1)*n] for i in range(m)]
    R,T,h=maxcut(n,u,x,(0,1,2),T0)
    assert R==(0,1,2) and T==(0,1) and 1+h[2][0]>1
    for mode in (None,S):
        assert round_point(n,u,f,d,point,mode,exhaust=True) is None
    # Two free starts send positive flow through the same occupied slot.
    n=3
    u=[1]+[2]*10
    d=distances([0,3,9,4]+list(range(11,21)))
    S=[(0,i,i) if i%2 else (i,i,0) for i in range(1,11)]
    point=point_of(u,S)
    for mode in (None,S):
        assert round_point(n,u,[0]*11,d,point,mode,exhaust=True) is None
    # General mixtures with multiple terminal clients per site and zero fees.
    for trial in range(90):
        n=rng.randrange(2,6)
        m=rng.randrange(10,17)
        u=[rng.randint(1,n),rng.randint(1,n)]+[n]*(m-2)
        f=[rng.randint(0,12) if trial%3 else 0 for _ in u]
        d=distances(rng.sample(range(80),n+m),trial%2)
        S=[]
        for i in range(2,m):
            p=[i]*n
            idx=rng.sample(range(n),n)
            for l in range(2):
                for _ in range(min(len(idx),rng.randint(0,u[l]))):
                    p[idx.pop()]=l
            S.append(tuple(p))
        point=point_of(u,S)
        assert round_point(n,u,f,d,point,scenarios=S if trial%4 else None) is None
    # Empty flow block and exactly thresholded openings, including all-zero cost.
    for n in (1,3):
        u=[n,n]
        S=[(0,)*n]*25+[(1,)*n]*92
        assert round_point(n,u,[0,0],distances([0]*(n+2)),point_of(u,S)) is None


def negative_controls():
    # Even if outside openings sum to more than one, the x capacities can
    # prevent enough terminal flow. This point yields a mixed x,y cut.
    u=[1,3,2,2]
    d=distances([0,10,19,21,1,20,11,12])
    y=[ONE,ONE,Q(3,20),Q(3,20)]
    x=[[Q(1,2),Q(1,2),ZERO,ZERO],[Q(1,5),Q(1,5),ONE,ONE]]+[
        [Q(3,20),Q(3,20),ZERO,ZERO] for _ in range(2)]
    point=y+sum(x,[])
    a,b=round_point(4,u,[1]*4,d,point)
    assert dot(a,point)>b and min(a)<4<=max(a)
    for p in product(range(4),repeat=4):
        if all(p.count(i)<=u[i] for i in range(4)):
            assert dot(a,point_of(u,[p]))<=b
            stats["mixed_cut_comparisons"]+=1
    # Full inflation on a shared reverse arc would make the fill negative.
    # Two starts each send 1/2 through T and 1/5 to H. The filled client
    # sends 1/7 to each of seven terminals. Direct 3/10 can be dropped.
    n=3
    u=[1,1,2,2]+[3]*7
    y=[ONE,ONE,Q(3,20),Q(3,20)]+[Q(1,7)]*7
    x=[[Q(1,2),Q(1,2),ZERO],[Q(1,5),Q(1,5),ZERO]]+[
        [Q(3,20),Q(3,20),ZERO] for _ in range(2)]+[[ZERO,ZERO,Q(1,7)] for _ in range(7)]
    d=distances([0,10,5,4,6,7,8,11,12,13,14,15,16,17])
    R,T,_=maxcut(n,u,x,(0,1),T0)
    assert R==(0,1,2) and T==(0,) and fill(R,T,u,d,n)[1]=={2:0}
    assert Q(3,10)<B and 2*(1-ALPHA/5)>1
    assert round_point(n,u,[0]*11,d,y+sum(x,[])) is None
    # The early oracle can accept a point excluded by an untested block.
    # This is why the search only infers a lower bound from failure.
    n=3
    u=[2,3]
    point=list(map(Q,[1,'1/3']+['2/3']*3+['1/3']*3))
    d=distances([0,1,2,3,4])
    assert round_point(n,u,[0,1],d,point) is None
    _,g=fill(tuple(range(3)),(0,),u,d,3)
    paths,cut=block(n,u,tuple(range(3)),(0,),g,point,d)
    assert paths is None and cut is not None


def constants():
    from math import factorial,comb
    assert K==Q(117,25)<5 and LIMIT==Q(448,325)
    assert ALPHA<=2 and 2*ALPHA<K and LIMIT+1<K
    assert 2*A0<T0-SLACK and A0<B
    # Clear the positive denominator c-y. Check each polynomial on [0,1/K].
    for r,rate in zip((SPLIT,ONE),RATES):
        delta=ALPHA*(r-B)
        for c0,j in ((B,0),(T0-SLACK,1)):
            for h,w in ((ONE,ZERO),(1/delta,ALPHA/delta)):
                C=(K*c0-1)*h-rate*c0
                D=-K*j*h-(K*c0-1)*w+rate*(j+1)
                G=K*j*w
                assert C>0 and C+D*A0+G*A0**2>0
                if G:
                    assert 4*G*C-D**2>(2 if r==SPLIT else Q(9,100))
                else:
                    assert min(C,C+D*A0)>=Q(3,1000)
                stats['capacity_polynomials']+=1
    # Independently expand the polynomial in r before substituting
    # r=(lo+hi*x)/(1+x), clearing (1+x)^6.
    tables=((440,488604,2887569,6649658,7441583,4022556,828321),
            (28484,234041,726424,1129558,942822,403345,69213))
    for lo,hi,rate,table in zip((B,SPLIT),(SPLIT,ONE),RATES,tables):
        coeff=[ZERO]*7
        assert ALPHA*B+(LIMIT-ALPHA)*hi>0
        for j in range(6):
            coeff[j]+=ALPHA*B*rate**j/factorial(j)
            coeff[j+1]+=(LIMIT-ALPHA)*rate**j/factorial(j)
        coeff[0]-=ALPHA*B
        coeff[1]-=LAM-ALPHA
        out=[ZERO]*7
        for j,c in enumerate(coeff):
            for i in range(j+1):
                for k in range(7-j):
                    out[i+k]+=c*comb(j,i)*lo**(j-i)*hi**i*comb(6-j,k)
        assert tuple(v*10**6//1 for v in out)==table and min(out)>0
        stats['envelope_coefficients']+=len(out)
    for i in range(2001):
        y=A0*i/2001
        p=chance(y)
        for r,rate in zip((SPLIT,ONE),RATES):
            assert p>=rate*y
            assert p*(1-ALPHA*y)>=(r-B)*ALPHA*rate*y
            stats['capacity_spots']+=1
    # Removing the reserve can overfill a site even with a single prior offer.
    y=Q(1,5)
    z=y/2
    assert z/y+ALPHA*z*(1-z/y)>z/y
    # Two clients with z=y/2 would fill a unit site before their extra loads.
    assert 2*z==y
    # Budget search, including zero optimum and exact grid ties.
    for q in range(1,60):
        for r in range(0,250,3):
            P=Q(r,q)
            N=118*q+1
            budget=Q(-(-N*P//1),N)
            assert budget>=P and (K*budget)//1==(K*P)//1
            stats['budget_spots']+=1


def attack_transfers():
    for trial in range(110):
        n,m=rng.randint(1,6),rng.randint(8,21)
        d=distances(rng.sample(range(120),m+n),trial%4==0)
        y=[A0*Q(rng.randint(5,99),100) for i in range(m)]
        z=matrix(m,n)
        for j in range(n):
            free=ONE
            for i in rng.sample(range(m),m):
                z[i][j]=min(free,y[i]*Q(rng.randint(0,10),10))
                free-=z[i][j]
        u=[max(1,-(-sum(z[i])//y[i])) for i in range(m)]
        f=[rng.choice((0,0,0,1,100,1000)) for i in range(m)]
        scale={s:ALPHA*rng.choice((ONE,Q(1,10**15),Q(rng.randrange(0,101),100)))
               for s in range(n)}
        transfer(n,u,f,y,d,z,tuple(range(m)),tuple(range(n)),scale)
    for epsilon in (ZERO,Q(1,10**20)):
        z=[[B/3],[B/3],[B/3+epsilon]]
        receivers,_,_,_=transfer(1,[1]*3,[0]*3,[r[0] for r in z],
                                  distances([0,1,2,3]),z,(0,1,2),(0,),{0:ALPHA})
        assert bool(receivers)==bool(epsilon)


def stress_direct():
    # Exact boundary columns, deliberate clipping and both allowance formulas.
    eps=Q(1,10**12)
    for r in (B-eps,B,B+eps,SPLIT-eps,SPLIT,SPLIT+eps,ONE):
        I=tuple(range(8))
        z=[[eps]]+[[(r-eps)/6] for _ in range(6)]+[[ZERO]]
        y=[eps]+[A0-eps]*6+[ZERO]
        w=[[z[i][0]*(10**15 if i==0 else 1)] for i in I]
        fix_coins(1,I,(0,),[100]*8,y,z,w,True)
    # High prices leave entire second stage to the transfer. A tiny site
    # fraction and nontrivial distances test the actual rounding too.
    for m in (6,10,27):
        for price in (0,10**8):
            n=3
            u=[n]*m
            S=[(i,)*n for i in range(m)]
            d=distances(list(range(n+m)))
            assert round_point(n,u,[price]*m,d,point_of(u,S),S) is None
    # Ensure a small start reaches its transfer stage with a tiny r-B.
    # Use a large site serving one client from E to keep it in U.
    for r in (B+eps,SPLIT,SPLIT+eps,ONE):
        n=2
        u=[2]+[1]*6
        y=[ONE]+[r/6]*6
        x=[[ONE,1-r]]+[[ZERO,r/6] for _ in range(6)]
        d=distances([0,5,1,7,11,13,17,19,23])
        assert round_point(n,u,[1]+[10**7]*6,d,y+sum(x,[]),exhaust=True) is None


def gap_families():
    for n in range(2,11):
        d=[[int(i!=j) for i in range(2*n)] for j in range(2*n)]
        u=[n-1,n]
        point=[ONE,Q(1,n)]+[Q(n-1,n)]*n+[Q(1,n)]*n
        assert all(dot(a,point)<=b for a,b in natural_rows(n,u))
        # Local configurations: omit each client with probability 1/n
        # at the first site. The second takes all with probability 1/n.
        for client in range(n):
            assert sum(Q(1,n) for j in range(n) if j!=client)==point[2+client]
            assert point[2+n+client]==point[1]
        assert integral(n,u,[0,n*n],d)==n*n+n
        assert n+n*n*point[1]==2*n
        u=[n-1]*n
        assert integral(n,u,[n*n]*n,d)==2*n*n+n
        Y=Q(1,n-1)
        P=[Y]*n+[Q(1,n)]*(n*n)
        assert all(dot(a,P)<=b for a,b in natural_rows(n,u))
        stats['gap_sizes']+=1
    # Enumerate all integral partial assignments of the MFN lower bound.
    # fwd, rev, and end are physical loads. Demands use separate sinks.
    for n in range(2,6):
        F=tuple(range(n))
        y=Q(1,n-1)
        for g in product(range(-1,n),repeat=n):
            load=Counter(g)
            if any(load[i]>=n for i in F):
                continue
            starts=[j for j in F if g[j]<0]
            r=len(starts)
            k=n-r
            fwd,rev,end=Counter(),Counter(),Counter()
            heavy=next((i for i in F if r and k and load[i]==k),None)
            for s in starts:
                for i in F:
                    fwd[s,i]+=Q(1,n)
                    end[s,i]+=Q(1,n)
                if heavy is not None:
                    # Route equal pieces over all assigned clients and exits.
                    v=Q(1,r*n*(n-1)**2)
                    for j in F:
                        if g[j]!=heavy:
                            continue
                        for dest in F:
                            if dest==heavy:
                                continue
                            rev[heavy,j]+=v
                            fwd[j,dest]+=v
                            end[s,heavy]-=v
                            end[s,dest]+=v
                    stats['MFN_rerouted_starts']+=1
                assert sum(end[s,i] for i in F)==1
                assert all(0<=end[s,i]<=y for i in F)
            assert all(v<=Q(1,n) for v in fwd.values())
            assert all(v<=1 and g[j]==i for (i,j),v in rev.items())
            for i in F:
                term=sum(end[s,i] for s in starts)
                assert term<=y*(n-1-load[i])
                assert term==sum(fwd[j,i]-rev[i,j] for j in F)
            stats['MFN_partial_assignments']+=1

def omission_tests():
    # Generate convex combinations of injections, then enumerate the actual
    # outcome of drawing a pair and flipping every free service decision.
    # Tests the bound on the whole matching polytope, even without other blocks.
    gen=Random(387)
    for n in range(2,7):
        for m in (n,n+2):
            d=distances(list(range(n+m)),True)
            f=[gen.randrange(0,75) for i in range(m)]
            family=[gen.sample(range(m),n) for _ in range(7)]
            M=matrix(m,n)
            opened=Counter()
            served=Counter()
            prob=Q(2,len(family)*n*(n-1)*2**(n-2))
            for matching in family:
                for j,i in enumerate(matching):
                    M[i][j]+=Q(1,len(family))
                for j,k in combinations(range(n),2):
                    for rest in product((matching[j],matching[k]),repeat=n-2):
                        seq=iter(rest)
                        sol=[matching[k] if h==j else matching[j] if h==k else next(seq)
                             for h in range(n)]
                        assert len(set(sol))==2
                        for i in set(sol):
                            opened[i]+=prob
                        for h,i in enumerate(sol):
                            served[i,h]+=prob
                        stats['omission_outcomes']+=1
            y=[sum(row)/(n-1) for row in M]
            z=[[y[i]-M[i][j]/(n-1) for j in range(n)] for i in range(m)]
            assert all(sum(row[j] for row in z)==1 for j in range(n))
            assert all(opened[i]==2*(n-1)*y[i]/n for i in range(m))
            assert all(served[i,j]==z[i][j] for i in range(m) for j in range(n))
            bound=sum(opened[i]*f[i]+sum(z[i][j]*d[n+i][j] for j in range(n))
                      for i in range(m))
            assert integral(n,[n-1]*m,f,d)<=bound


def additive_cover(n,u,y,x,f,site,client):
    """Verify the gap-two construction against an independent assignment DP."""
    F=range(len(u))
    loads=list(map(sum,x))
    assert all(sum(row[j] for row in x)>=1 for j in range(n))
    big={i for i in F if 2*y[i]>=1}
    opened=set(big)
    cap={i:min(u[i],2*loads[i]) for i in big}
    if sum(cap.values())<n:
        T={i for i in big if 2*loads[i]>=u[i]}
        r=n-sum(u[i] for i in T)
        spare=sum(cap[i] for i in big-T)
        assert 0<=spare<r
        assert sum(min(loads[i],u[i]*y[i],r*y[i]) for i in F if i not in T)>=r
        c={i:min(loads[i]/y[i],u[i],r) for i in F if i not in big and y[i] and loads[i]}
        need=2*r-spare
        assert sum(2*y[i]*c[i] for i in c)>=need
        for i in sorted(c,key=lambda i:Q(f[i])/c[i]+site[i]):
            if c[i]>need:
                stats['dropped_item']+=int(need>0)
                break
            need-=c[i]
            opened.add(i)
            cap[i]=c[i]
        stats['additive_prefix']+=1
        stats['loose_big']+=int(spare>0)
    assert sum(cap.values())>=n and all(0<=cap[i]<=u[i] for i in opened)
    radii=client+site
    d=[[0 if i==j else radii[i]+radii[j] for j in range(len(radii))] for i in range(len(radii))]
    price=sum(f[i]+site[i]*cap[i] for i in opened)+sum(client)
    bound=2*sum(y[i]*f[i]+loads[i]*site[i] for i in F)+sum(client)
    assert integral(n,u,f,d,opened)<=price<=bound
    stats['additive_runs']+=1


def additive_tests():
    for n in range(3,9):
        additive_cover(n,[n-1]*n,[Q(1,n-1)]*n,[[Q(1,n)]*n for _ in range(n)],
                       [n*n]*n,list(range(1,n+1)),[1]*n)
    for trial in range(90):
        m,n=rng.randrange(7,13),rng.randrange(2,7)
        u=[1,n]+[n]*(m-2)
        # A big site with sparse service, another big site, and many small sites.
        scenarios=[]
        for i in range(2,m):
            p=[i]*n
            if trial%3!=0:
                p[0]=1
            if trial%3==1 and n>=3:
                p[1]=0
            scenarios.append(tuple(p))
        point=point_of(u,scenarios)
        y=point[:m]
        x=[point[m+i*n:m+(i+1)*n] for i in range(m)]
        # Extra forward capacities test the weaker box LP as well.
        if trial%4==0:
            x[-1][0]=ONE
        f=[rng.randrange(70) for i in u]
        site=[Q(rng.randrange(1,60),rng.randrange(1,30)) for i in u]
        client=[Q(rng.randrange(1,20),7) for _ in range(n)]
        additive_cover(n,u,y,x,f,site,client)
    # An explicit fractional last item: size 2, need 5 after one loose big site.
    n=3
    y=[ONE]+[Q(1,4)]*6
    x=[[Q(1,6)]*n]+[[Q(1,6)]*n for _ in range(6)]
    # Increase x of a mixture: half the time one uniformly chosen client uses
    # the big site and the rest one small site, half the time split clients
    # between two small sites. Randomize small site and client identities.
    additive_cover(n,[3]+[2]*6,y,x,[0]+[1]*6,[1]*7,[1]*n)


if __name__=='__main__':
    constants()
    attack_fill()
    attack_vertices()
    attack_paths()
    negative_controls()
    box_tests()
    attack_transfers()
    stress_direct()
    gap_families()
    additive_tests()
    omission_tests()
    for name in ('round_up','round_down','separations','expensive_pivots','long_paths',
                 'mixed_cuts','positive_loss','H_terminals','shared_reverse',
                 'successful_fractional_vertices','multi_pivot_runs','both_stages',
                 'clipped','inflated','deflated','dual_use','flat_allowance',
                 'variable_allowance','additive_prefix','loose_big','dropped_item','H_only','rate_47/20','rate_259/100'):
        assert stats[name]>0,name
    for k in sorted(stats):
        print('%-34s %d'%(k,stats[k]))
    print("PASS. Exact 117/25 checks, rounding, cuts and gap witnesses.")
