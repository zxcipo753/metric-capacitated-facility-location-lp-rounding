"""Rational certificates for Joint Transfers for Hard Capacitated Facility Location.

Run with Python 3.9 or later and assertions enabled. The coefficient tests
cover closed intervals. The LP, path and assignment routines independently
exercise the constructions on finite examples. No input files are required.
"""

from collections import Counter, deque
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, factorial
from random import Random

if not __debug__:
    raise SystemExit("Run with assertions enabled")
ZERO, ONE = Q(0), Q(1)
rng = Random(533904)
stats = Counter()
audit = Counter()


def dot(a, x):
    return sum((v * x[j] for j, v in a.items()), ZERO)


def axpy(a, t, b):
    """Modify sparse a by adding t b."""
    if t:
        for j, v in b.items():
            w = a.get(j, 0) + t * v
            if w:
                a[j] = w
            else:
                a.pop(j, None)


def simplex(n, rows, c):
    """Tiny independent two-phase exact simplex. Max c x, A x <= b, x >= 0.
    Returns a certified optimal primal and dual, or None and a Farkas vector.
    Bland ordering. Each row represents basic = rhs - coefficients*nonbasic.
    """
    N = n + len(rows)
    B, rhs, tab = [], [], []
    for i, (a, b) in enumerate(rows):
        sign = -1 if b < 0 else 1
        r = {j: Q(v) * sign for j, v in a.items() if v}
        if b < 0:
            r[n + i] = -ONE
        B.append(n + i if b >= 0 else N + i)
        rhs.append(abs(Q(b)))
        tab.append(r)

    def pivot(i, j):
        old = B[i]
        piv = tab[i].pop(j)
        B[i] = j
        tab[i][old] = ONE
        tab[i] = {k: v / piv for k, v in tab[i].items()}
        rhs[i] /= piv
        for h, row in enumerate(tab):
            a = row.pop(j, 0)
            if a:
                rhs[h] -= a * rhs[i]
                axpy(row, -a, tab[i])
        return rhs[i], tab[i]

    def phase(obj):
        r = {j: Q(v) for j, v in obj.items() if v}
        val = ZERO
        for i, j in enumerate(B):
            a = r.pop(j, 0)
            if a:
                val += a * rhs[i]
                axpy(r, -a, tab[i])
        while True:
            j = min((j for j, v in r.items() if v > 0), default=None)
            if j is None:
                break
            cand = [
                (rhs[i] / row[j], B[i], i) for i, row in enumerate(tab) if row.get(j, 0) > 0
            ]
            assert cand, "unbounded test LP"
            _, _, i = min(cand)
            a = r.pop(j)
            z, row = pivot(i, j)
            val += a * z
            axpy(r, -a, row)
        dual = [-r.get(n + i, ZERO) for i in range(len(rows))]
        assert all(v >= 0 for v in dual)
        assert val == sum(v * b for v, (_, b) in zip(dual, rows))
        excess = {}
        for v, (row, _) in zip(dual, rows):
            axpy(excess, v, row)
        assert all(excess.get(j, 0) >= obj.get(j, 0) for j in range(n))
        return val, dual

    val, dual = phase({j: -1 for j in B if j >= N})
    if val < 0:
        return None, dual
    assert val == 0
    for i, j in enumerate(B):
        if j >= N:
            assert rhs[i] == 0
            enter = min((k for k in tab[i] if k < N), default=None)
            if enter is not None:
                pivot(i, enter)
    for row in tab:
        for j in list(row):
            if j >= N:
                del row[j]
    val, dual = phase(c)
    x = [ZERO] * n
    for i, j in enumerate(B):
        if j < n:
            x[j] = rhs[i]
        if j >= N:
            assert not tab[i] and rhs[i] == 0
    assert min(x, default=0) >= 0 and val == dot(c, x)
    assert all(dot(row, x) <= b for row, b in rows)
    return x, dual


def maxcut(n, u, x, U, t):
    """Edmonds-Karp with rational capacities, plus a min-cut certificate."""
    s, e = -1, -2
    cap = {(s, j): ONE for j in range(n)}
    cap.update({(j, n + i): x[i][j] / t for i in U for j in range(n)})
    cap.update({(n + i, e): Q(u[i]) for i in U})
    adj = {v: [] for v in range(-2, n + len(u))}
    res = Counter(cap)
    for j, k in cap:
        adj[j].append(k)
        adj[k].append(j)
    while True:
        tree = {s: None}
        queue = deque([s])
        while queue:
            j = queue.popleft()
            for k in adj[j]:
                if k not in tree and res[j, k] > 0:
                    tree[k] = j
                    queue.append(k)
        if e not in tree:
            break
        k, edges = e, []
        while k != s:
            edges.append((tree[k], k))
            k = tree[k]
        z = min(res[edge] for edge in edges)
        for j, k in edges:
            res[j, k] -= z
            res[k, j] += z
    R = tuple(j for j in range(n) if j in tree)
    T = tuple(i for i in U if n + i in tree)
    h = [[res[n + i, j] if i in U else ZERO for j in range(n)] for i in range(len(u))]
    assert sum(map(sum, h)) == sum(
        c for (j, k), c in cap.items() if j in tree and k not in tree
    )
    for i in U:
        assert sum(h[i]) <= u[i] and all(0 <= v <= x[i][j] / t for j, v in enumerate(h[i]))
        if i in T:
            assert sum(h[i][j] for j in R) == u[i] == sum(h[i])
        else:
            assert all(h[i][j] == x[i][j] / t for j in R)
    for j in range(n):
        assert sum(row[j] for row in h) <= 1
        if j not in R:
            assert sum(h[i][j] for i in U if i not in T) == 1
    return R, T, h


def fills(R, T, u, d, n):
    slots = tuple(i for i in T for _ in range(u[i]))
    for clients in permutations(R, len(slots)):
        yield sum(d[j][n + i] for j, i in zip(clients, slots)), clients, slots


def fill(R, T, u, d, n):
    G, clients, slots = min(fills(R, T, u, d, n))
    return G, dict(zip(clients, slots))


def direct_paths(R, T, g, p, n, reverse=False):
    """Integral witness, independently of the block LP."""
    buckets = {i: sorted([j for j in g if g[j] == i], reverse=reverse) for i in T}
    seen = set()
    for s in R:
        if s in g:
            continue
        j, path = s, [s]
        while True:
            assert j not in seen
            seen.add(j)
            i = p[j]
            path.append(n + i)
            if i not in T:
                break
            j = buckets[i].pop()
            path.append(j)
        # A site can recur in the injection proof. Erase the intervening cycle.
        simple = []
        for k in path:
            if k in simple:
                simple = simple[: simple.index(k)]
            simple.append(k)
        yield tuple(simple)


def block(n, u, R, T, g, master, d, box=False):
    """Solve the frozen multicommodity test, or project a certified Farkas cut.
    Master variables y_i then x_ij, matrix stored as site rows.
    """
    m = len(u)
    W = [j for j in R if j not in g]
    arcs = [(j, n + i) for j in R for i in range(m)] + [(n + i, j) for j, i in g.items()]
    var = {(s, e): k for k, (s, e) in enumerate(product(W, arcs))}
    rows, aff = [], []

    def add(a, b=0, idx=None, mul=1):
        rows.append((a, Q(b) if idx is None else mul * master[idx]))
        aff.append((b, idx, mul))

    for e in arcs:
        j, v = e
        a = {var[s, e]: 1 for s in W}
        if j < n:
            add(a, idx=m + (v - n) * n + j)
        else:
            add(a, 1)
    for s in W:
        for v in list(R) + [n + i for i in T]:
            a = {var[s, e]: (1 if e[0] == v else -1) for e in arcs if v in e}
            add(a, int(v == s))
            add({j: -c for j, c in a.items()}, -int(v == s))
        for i in range(m):
            if i not in T:
                add({var[s, (j, n + i)]: 1 for j in R}, idx=i)
    if box:
        for i in range(m):
            if i not in T:
                add({var[s, (j, n + i)]: 1 for j in R for s in W}, idx=i, mul=u[i])
    # Minimize total length with a unit hop surcharge to eliminate cycles.
    obj = {v: -1 - d[e[0]][e[1]] for (_, e), v in var.items()}
    sol, dual = simplex(len(var), rows, obj)
    if sol is None:
        a, b = {}, ZERO
        for c, (const, j, mul) in zip(dual, aff):
            b += c * const
            if j is not None:
                axpy(a, -c, {j: mul})
        assert dot(a, master) > b
        return None, (a, b)
    paths = Counter()
    for s in W:
        flow = {e: sol[var[s, e]] for e in arcs if sol[var[s, e]]}
        q = ZERO
        while q < 1:
            nodes = [s]
            while nodes[-1] < n or nodes[-1] - n in T:
                v = next(v for (j, v), z in flow.items() if j == nodes[-1] and z)
                assert v not in nodes
                nodes.append(v)
            edges = list(zip(nodes, nodes[1:]))
            w = min(flow[e] for e in edges)
            paths[tuple(nodes)] += w
            for e in edges:
                flow[e] -= w
            q += w
        assert q == 1 and not any(flow.values())
    return paths, None


def matrix(m, n):
    return [[ZERO] * n for _ in range(m)]


def distances(loc, graph=False):
    n = len(loc)
    if not graph:
        return [[abs(x - y) for y in loc] for x in loc]
    d = [[0] * n for _ in loc]
    for i, j in combinations(range(n), 2):
        d[i][j] = d[j][i] = rng.randint(1, 28)
    for k in range(n):
        for i in range(n):
            for j in range(n):
                d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    return d


def integral(n, u, f, d, allowed=None):
    """Independent subset DP. If allowed is given, charge all its fees."""
    S = range(len(u)) if allowed is None else sorted(allowed)
    dp = {0: 0}
    trace = {0: ()}
    for i in S:
        paths = dict(trace)
        nxt = dict(dp)
        price = f[i] if allowed is None else 0
        for mask, value in dp.items():
            free = [j for j in range(n) if not (mask >> j) & 1]
            for k in range(1, min(u[i], len(free)) + 1):
                for clients in combinations(free, k):
                    cost = value + price + sum(d[j][n + i] for j in clients)
                    new = mask + sum(1 << j for j in clients)
                    if cost < nxt.get(new, cost + 1):
                        nxt[new] = cost
                        paths[new] = trace[mask] + tuple((j, i) for j in clients)
        dp, trace = nxt, paths
    full = (1 << n) - 1
    cost = dp[full] + (0 if allowed is None else sum(f[i] for i in S))
    assignment = tuple(i for j, i in sorted(trace[full]))
    assert sorted(j for j, i in trace[full]) == list(range(n))
    opened = set(assignment) if allowed is None else set(S)
    assert set(assignment) <= opened and all(assignment.count(i) <= u[i] for i in opened)
    assert cost == sum(f[i] for i in opened) + sum(
        d[j][n + i] for j, i in enumerate(assignment)
    )
    stats["assignment_checks"] += 1
    return cost


def natural_rows(n, u):
    m = len(u)
    rows = []
    for i in range(m):
        row = {i: -u[i]}
        for j in range(n):
            row[m + i * n + j] = 1
            rows.append(({m + i * n + j: 1, i: -1}, 0))
        rows.extend([(row, 0), ({i: 1}, 1)])
    for j in range(n):
        row = {m + i * n + j: 1 for i in range(m)}
        rows.extend([(row, 1), ({k: -1 for k in row}, -1)])
    return rows


def plus(a, b):
    return [
        (a[i] if i < len(a) else ZERO) + (b[i] if i < len(b) else ZERO)
        for i in range(max(len(a), len(b)))
    ]


def times(*args):
    a = [ONE]
    for v in args:
        b = v if isinstance(v, list) else [Q(v)]
        h = [ZERO] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for l, y in enumerate(b):
                h[i + l] += x * y
        a = h
    return a


def minus(a, b):
    return plus(a, times(-1, b))


def ev(poly, r):
    return sum(c * pow(r, i) for i, c in enumerate(poly))


def transformed(poly, l, u):
    """Coefficients of the interval transformation in Section 7, low degree first."""
    out = [poly[-1]]
    for j in range(1, len(poly)):
        out = plus(times(out, [l, u]), [poly[-1 - j] * comb(j, k) for k in range(j + 1)])
    return out


def split_instance():
    # Rows 0-3 are fully open t, J, A, B. Rows 4-7 are i, l, a, b.
    return (
        [2, 1, 1, 1, 7, 7, 7, 7],
        [ONE] * 4 + [Q(1, 3)] * 4,
        [
            [Q(h, 6) for h in row]
            for row in (
                (2, 2, 4, 1, 1, 1, 1),
                (2, 2, 0, 0, 0, 0, 0),
                (0, 0, 0, 2, 2, 0, 0),
                (0, 0, 0, 0, 0, 2, 2),
                (2, 2, 0, 0, 0, 0, 0),
                (0, 0, 2, 1, 1, 1, 1),
                (0, 0, 0, 2, 2, 0, 0),
                (0, 0, 0, 0, 0, 2, 2),
            )
        ],
    )


def small_mfn(u, y, x, g):
    """All simple paths from free clients, exits allowed at partially filled rows."""
    n = len(g)
    m = len(u)
    paths = []

    def grow(path):
        j = path[-1]
        for i in range(m):
            v = n + i
            if v in path or not x[i][j]:
                continue
            if g.count(i) < u[i]:
                paths.append(path + (v,))
            for k, h in enumerate(g):
                if h == i and k not in path:
                    grow(path + (v, k))

    rows = []
    for s, i in enumerate(g):
        if i < 0:
            first = len(paths)
            grow((s,))
            rows.append(({k: -1 for k in range(first, len(paths))}, -1))
            for v, Y in enumerate(y):
                if Y < 1:
                    rows.append(
                        ({k: 1 for k in range(first, len(paths)) if paths[k][-1] == n + v}, Y)
                    )
    edges = [set(zip(p, p[1:])) for p in paths]
    for i in range(m):
        rows.append(
            (
                {k: 1 for k, p in enumerate(paths) if p[-1] == n + i},
                (u[i] - g.count(i)) * y[i],
            )
        )
        for j in range(n):
            if x[i][j]:
                rows.append(({k: 1 for k, a in enumerate(edges) if (j, n + i) in a}, x[i][j]))
            if g[j] == i:
                rows.append(({k: 1 for k, a in enumerate(edges) if (n + i, j) in a}, 1))
    sol, dual = simplex(len(paths), [(a, b) for a, b in rows if a or b < 0], {})
    return sol is not None


def test_block(n, u, R, T, g, point, aggregate=None):
    """Tiny path LP with independent Farkas check, for fixtures only.
    The optional metric selects the aggregate excess test.
    Omit paths on zero-capacity arcs only in this pointwise test."""
    m = len(u)
    y = point[:m]
    x = [point[m + i * n : m + (i + 1) * n] for i in range(m)]
    P = []
    starts = [s for s in R if s not in g]

    def grow(path):
        for i in range(m):
            if not x[i][path[-1]] or n + i in path:
                continue
            if i not in T:
                P.append(path + (n + i,))
            else:
                for j in g:
                    if g[j] == i and j not in path:
                        grow(path + (n + i, j))

    for s in starts:
        grow((s,))
    rows = []
    ends = Counter()
    fw = {}
    rev = {}
    color = {}
    for k, p in enumerate(P):
        i = p[-1] - n
        ends[k] = i
        for j, b in zip(p[::2], p[1::2]):
            fw.setdefault((b - n, j), {})[k] = 1
        for a, j in zip(p[1:-1:2], p[2::2]):
            rev.setdefault(j, {})[k] = 1
            color.setdefault((i, j), {})[k] = 1
    for s in starts:
        rows.append(({k: -1 for k, p in enumerate(P) if p[0] == s}, -1))
        rows.append(({k: 1 for k, p in enumerate(P) if p[0] == s}, 1))
    for i in range(m):
        if i not in T:
            rows.append(({k: 1 for k in ends if ends[k] == i}, u[i] * y[i]))
            for s in starts:
                rows.append(({k: 1 for k in ends if ends[k] == i and P[k][0] == s}, y[i]))
    rows.extend((a, 1) for a in rev.values())
    extra = 0
    rows.extend((a, x[i][j]) for (i, j), a in fw.items())
    if aggregate is not None:
        cost = {}
        for (i, j), a in color.items():
            idx = len(P) + extra
            extra += 1
            rows.append((a | {idx: -1}, y[i]))
            cost[idx] = aggregate[n + g[j]][j]
        rhs = sum(x[i][j] * aggregate[n + i][j] for j in R for i in range(m) if i not in T)
        rows.append((cost, rhs))
    elif LIFT:
        rows.extend((a, y[i]) for (i, j), a in color.items())
    sol, _ = simplex(
        len(P) + extra,
        [(a, b) for a, b in rows if a or b < 0],
        {k: -len(p) for k, p in enumerate(P)},
    )
    if sol is None:
        return None
    return Counter({p: sol[k] for k, p in enumerate(P) if sol[k]})


def fixture_cut(n, u, R, T, g, pt):
    """Project a failed ordinary or labelled path LP in a small test."""
    m = len(u)
    paths = []

    def grow(p):
        for i in range(m):
            if n + i in p or not pt[m + i * n + p[-1]]:
                continue
            if i not in T:
                paths.append(p + (n + i,))
            else:
                for j in g:
                    if g[j] == i and j not in p:
                        grow(p + (n + i, j))

    starts = [s for s in R if s not in g]
    for s in starts:
        grow((s,))
    aff = []

    def add(indices, coef=None, constant=0, sign=1):
        aff.append(({k: sign for k in indices}, constant, coef or {}))

    for s in starts:
        ids = [k for k, P in enumerate(paths) if P[0] == s]
        add(ids, constant=-1, sign=-1)
    edges = [set(zip(P, P[1:])) for P in paths]
    for i in range(m):
        for j in R:
            add((k for k, e in enumerate(edges) if (j, n + i) in e), {m + i * n + j: 1})
    for j, t in g.items():
        ids = [k for k, e in enumerate(edges) if (n + t, j) in e]
        add(ids, constant=1)

    for i in range(m):
        if i in T:
            continue
        ids = [k for k, p in enumerate(paths) if p[-1] == n + i]
        add(ids, {i: u[i]})
        for s in starts:
            add((k for k in ids if paths[k][0] == s), {i: 1})
        if LIFT:
            for j, t in g.items():
                add((k for k in ids if (n + t, j) in edges[k]), {i: 1})

    sol, dual = simplex(len(paths), [(a, c + dot(b, pt)) for a, c, b in aff], {})
    assert sol is None
    rhs = ZERO
    left = {}
    for h, (a, c, b) in zip(dual, aff):
        rhs += h * c
        axpy(left, -h, b)
    # Every omitted path uses a forward arc with zero capacity at this point.
    # Restore a dual price on such arcs to make the cut valid at other points.
    price = max(dual[: len(starts)])
    for j in R:
        for i in range(m):
            idx = m + i * n + j
            if not pt[idx]:
                axpy(left, -price, {idx: 1})
    return left, rhs


EPS = Q(99999, 100000)


def Rpol(z):
    return sum(pow(-z, j) / factorial(j) for j in range(11))


def Rlow(z):
    return Rpol(z) - pow(z, 11) / factorial(11)


def theta(de):
    return (1 - Rpol(RATE * pow(EPS, 2) * de)) / (RATE * de) if LIFT else ZERO


def chi(de):
    return Q(363, 1000) + Q(11, 100) * (1 - de)


def setup(mode):
    """Select the ordinary (False) or pooled (True) parameters.

    B, C0, RATE, LIMIT, WMAX and CAP denote b, c, beta, ell, W_* and M.
    TABLE lists triples (R_0, u, t) in increasing endpoint order.
    """
    global K, B, C0, A0, ALPHA, WMAX, RATE, LIMIT, LIFT, T0, SLACK, CAP, TABLE
    LIFT = mode
    if mode:
        K, B, C0 = Q(383, 100), Q(383, 1000), Q(355, 1000)
        u = [
            1,
            1,
            1,
            1,
            1,
            24,
            57,
            88,
            116,
            143,
            168,
            191,
            212,
            232,
            251,
            268,
            284,
            299,
            313,
            327,
            339,
            350,
            361,
            371,
            380,
            389,
            397,
            404,
            411,
            418,
        ]
        t = [
            506,
            505,
            504,
            502,
            501,
            499,
            497,
            494,
            492,
            489,
            486,
            484,
            481,
            478,
            475,
            471,
            468,
            465,
            462,
            459,
            455,
            452,
            449,
            446,
            442,
            439,
            436,
            433,
            429,
            426,
        ]
        TABLE = [(Q(k, 100), Q(a, 1000), Q(b, 1000)) for k, a, b in zip(range(71, 101), u, t)]
    else:
        K, B, C0 = Q(513, 125), Q(1, 3), Q(1, 3)
        TABLE = [(Q(4, 5), ZERO, Q(45, 100)), (ONE, ZERO, Q(314, 1000))]
    A0 = 1 / K
    T0 = 1 - B
    ALPHA, WMAX = 1 / T0, 1 / (1 - C0)
    RATE = K - 1 / C0
    LIMIT = (K - ALPHA) / 2
    SLACK = Q(1, 100000)
    CAP = (1 - SLACK) / C0
    assert 0 < A0 < C0 <= B < 2 * C0 < 1
    assert 0 < RATE < Q(6, 5) and WMAX <= ALPHA < 2 and ALPHA < 2 * LIMIT
    assert CAP - WMAX > 1 and C0 < 1 / WMAX
    assert 4 * pow(Q(6, 5), 10) / factorial(11) < 1 - EPS
    if mode:
        assert 1 - ALPHA + LIMIT > Q(46, 125) and LIMIT > 1
        assert 2 * (1 - Rlow(RATE)) < ALPHA
        assert RATE > 1 and Rlow(RATE) > Q(363, 1000)
        assert Rpol(RATE * EPS * B) < Q(68, 100)
        assert 1 - Rlow(RATE) + Q(55, 100) * Q(473, 1000) < LIMIT
        assert sum(ONE / factorial(k) for k in range(9)) > Q(125, 46)
        assert Q(363, 1000) * RATE * Q(18, 56) > Q(11, 100)
    print("K", K, "alpha beta ell W cap", ALPHA, RATE, LIMIT, WMAX, CAP, flush=True)


def band(r):
    end, u, t = next(row for row in TABLE if r <= row[0])
    return Q(3, 2) - C0 / end, u, t


def poly_exp(z, n):
    p = [ONE]
    for j in reversed(range(1, n + 1)):
        p = plus([ONE], times(p, z, -ONE / j))
    return p


def certify():
    """Verify the transfer, reserve and column bounds on every closed band."""
    r = [ZERO, ONE]
    d = [-C0, ONE]
    de = times(ALPHA, [-B, ONE])
    unit = [ONE]
    lo = poly_exp(times(RATE, r), 13)
    hi = poly_exp(times(RATE, EPS if LIFT else ONE, r), 12)
    credit = (
        times(1 / RATE, minus(unit, poly_exp(times(RATE * pow(EPS, 2), de), 10)))
        if LIFT
        else [ZERO]
    )
    free = minus(times(LIMIT, r), times(minus(de, credit), minus(unit, lo)))
    mins = Counter()

    def check(name, p, l, h, degree, depth=0, strict=True):
        assert len(p) <= degree + 1
        vec = transformed(p + [ZERO] * (degree + 1 - len(p)), l, h)
        if min(vec) > 0 or (not strict and min(vec) == 0):
            audit[name] += len(vec)
            audit["depth"] = max(audit["depth"], depth)
            mins[name] = min(mins.get(name, min(vec)), min(vec))
            return
        assert min(ev(p, l), ev(p, h)) >= 0 and depth < 20, (name, l, h, ev(p, l), ev(p, h))
        mid = (l + h) / 2
        check(name, p, l, mid, degree, depth + 1, strict)
        check(name, p, mid, h, degree, depth + 1, strict)

    left = B
    switch = (ALPHA * B - C0) / (ALPHA - 1)
    for R, u, t in TABLE:
        A = Q(3, 2) - C0 / R
        assert left < R and 1 <= A < Q(3, 2) and 0 <= u <= t <= 1
        # Affine branches for j, C and the two endpoints of lambda.
        types = [(A, t, True)]
        if LIFT:
            types.append((Q(3, 2), u, False))
        for a, v, saved in types:
            for l in [ZERO, C0]:
                C = min(ONE, a - (1 - v) * l) if saved else Q(1, 2)
                for n, z in [(1 / C0, unit), (2, r), (CAP * (1 - l) - 1, d)]:
                    p = plus(times(n, [C0, a - 1]), times(z, [C - 2, v * l / C0]))
                    check("pivot", p, C0, R, 2, strict=False)
        if not LIFT:
            bill = times(ALPHA, A + t * C0, r, hi)
            check("price", minus(free, bill), left, R, 28)
        else:
            for l, h in zip([left, max(left, switch)], [min(R, switch), R]):
                if h <= l:
                    continue
                excess = minus(de, d) if l >= switch else [ZERO]
                high = plus(times(Q(3, 2), de), times(u, excess))
                low = plus(times(A, de), times(t, excess))
                gap = minus(high, low)
                check("bonus", minus(gap, times(Q(1, 2), de, d)), l, h, 2, strict=False)
                check("bonus", minus(times(Q(55, 100), d), gap), l, h, 2)
                discount = minus([Q(473, 1000)], times(Q(11, 100), de))
                bill = times(r, hi, minus(high, times(discount, gap)))
                check("price", minus(times(d, free), bill), l, h, 28)
        left = R
    assert left == 1
    for q in range(1, 60):
        for idx in range(0, 250, 3):
            v = Q(idx, q)
            scale = (K.numerator + 1) * q + 1
            assert (K * Q(-(-scale * v // 1), scale)) // 1 == K * v // 1
            audit["grid"] += 1
    expected = (1080, 186, 899, 2486588803907) if LIFT else (36, 0, 58, 249299890020)
    assert (
        audit["pivot"],
        audit["bonus"],
        audit["price"],
        mins["price"] * pow(10, 15) // 1,
    ) == expected
    assert audit["depth"] == 0 and audit["grid"] == 4956
    print(
        "floors x 1e15",
        {k: v * pow(10, 15) // 1 for k, v in mins.items()},
        sorted(audit.items()),
        flush=True,
    )


def rev(P):
    return tuple(zip(P[1:-1:2], P[2::2]))


def prod(p, loss):
    a = ONE
    for i, v in loss.items():
        a *= 1 - p[i] * v
    return a


def join(x, y):
    z = x.copy()
    for i, v in y.items():
        z[i] = 1 - (1 - v) * (1 - z.get(i, ZERO))
    return z


def expect(term, p):
    a, i, loss = term
    assert i not in loss
    return a * prod(p, loss) * (ONE if i is None else p[i])


def block_pieces(n, y, paths):
    """Initialize every path and compute v_ei and k_ei before selecting requests."""
    pieces = {}
    total = Counter()
    for P, mass in paths.items():
        i = P[-1] - n
        pieces[P] = (ZERO, i, {})
        assert mass > 0
        for e in rev(P):
            total[e, i] += mass
    keep = {(e, i): min(ONE, y[i] / mass) for (e, i), mass in total.items()}
    return pieces, total, keep


def early_round(n, y, f, d, I, W, z, L, paths, lengths, hit, exhaust):
    """Fix site bits by conditional expectations of the combined charge."""
    # Clipping uses the entire block, including starts completed at large sites.
    # Only the request coefficients of live small-site paths become positive.
    pieces, total, clipping = block_pieces(n, y, paths)
    p = {i: RATE * y[i] / (1 - y[i] / C0) for i in I}
    for i in I:
        assert 0 <= p[i] < 1 and p[i] + (1 - p[i]) * y[i] / C0 == K * y[i]
    info = {}
    charge = []
    small_mass = {s: sum((z[i][s] for i in I), ZERO) for s in W}
    active = {s: r for s, r in small_mass.items() if r > B}
    for s, r in active.items():
        de = ALPHA * (r - B)
        w = de / (r - C0)
        A, u, t = band(r)
        l = max(ZERO, 1 - 1 / w)
        F = A + t * l
        M = Q(3, 2) + u * l if LIFT else F
        G = M - F
        V = sum(z[i][s] * v for i, v in L[s].items())
        loss = {}
        theory = ZERO
        for i in sorted(L[s], key=lambda i: (L[s][i], i)):
            v = z[i][s]
            b = (1 - Rpol(RATE * v)) if LIFT else RATE * v
            a = b / p[i]
            assert 0 < a <= 1 and de * a + WMAX * v <= v / y[i]
            theory += (1 - theta(de)) * de * L[s][i] * b * prod(p, loss)
            if not LIFT:
                charge.append((de * a * L[s][i], i, loss.copy()))
            else:
                for P, mass in paths.items():
                    if P[0] == s and P[-1] == n + i:
                        rate = de * a * mass / v
                        pieces[P] = (rate, i, loss.copy())
                        charge.append((rate * sum(lengths[P]), i, loss.copy()))
            loss[i] = a
        surv = prod(p, loss)
        info[s] = de, w, M, G, loss
        charge.append((w * M * V, None, loss))
        theory += w * (M - G * chi(de)) * V * surv
        assert theory <= LIMIT * V
        if LIFT:
            assert Q(363, 1000) < surv < Q(68, 100)
            assert Q(18, 100) * de <= w * G * surv <= Q(38, 100)
    grant = {}
    residual = {}
    if LIFT:
        users = {}
        for P, (rate, i, _) in pieces.items():
            if not rate:
                continue
            for e in rev(P):
                users.setdefault(e, []).append(P)
        for e, group in users.items():
            h = hit[e]
            m = 1 - h
            target = actual = late = late_target = prefix_goal = ZERO
            prior = {}
            unscaled = Counter()
            requested = Counter()
            for P in group:
                requested[P[-1] - n] += paths[P]
            assert sum(requested.values()) <= m
            for P in sorted(group, key=lambda k: (-prod(p, pieces[k][2]), k)):
                a, i, x = pieces[P]
                de, w, M, G, loss = info[P[0]]
                # Only the early reservation is clipped, never the request.
                keep = clipping[e, i]
                assert requested[i] <= total[e, i] and keep * total[e, i] <= y[i]
                audit["softened"] += int(keep < 1)
                if keep < 1 and requested[i] <= y[i]:
                    audit["completed_start_clip"] += 1
                a *= keep
                unscaled[i] += a
                assert unscaled[i] <= 1
                old = prior.get(i, ZERO)
                other = {k: b for k, b in prior.items() if k != i}
                inc = (1 - p[i] * old) * (1 - Rpol(p[i] * a)) / p[i]
                assert 0 <= inc <= a
                prior[i] = old + inc
                assert prior[i] <= 1
                grant[P, e] = piece = (m * inc, i, join(x, other))
                charge.append((-2 * d[e[0]][e[1]] * piece[0], i, piece[2]))
                actual += expect(piece, p)
                target += theta(de) * keep * expect(pieces[P], p)
                prefix_goal += theta(de) * a * p[i]
                assert m * (1 - prod(p, prior)) + Q(46, 125) * h >= prefix_goal
                audit["prefix"] += 1
                audit["repeated_bit"] += int(old > 0)
            residual[e] = prior
            assert actual + Q(46, 125) * h >= target
            for P in group:
                de, w, M, G, loss = info[P[0]]
                v = paths[P]
                b = w * G * v
                pair = join(loss, prior)
                charge.append((-2 * d[e[0]][e[1]] * b, None, pair))
                late += b * prod(p, pair)
                late_target += b * prod(p, loss) * chi(de)
            assert late >= late_target
            audit["with_H"] += int(h > 0)

    def objective(bits):
        fee = sum(f[i] * (bits[i] + (1 - bits[i]) * y[i] / C0) for i in I)
        return fee + sum(expect(term, bits) for term in charge)

    def packing(bits):
        used = hit.copy()
        for (P, e), term in grant.items():
            x = expect(term, bits)
            assert 0 <= x <= expect(pieces[P], bits)
            used[e] += x
        for e, a in residual.items():
            assert used[e] + (1 - hit[e]) * prod(bits, a) <= 1

    value = initial = objective(p)
    if exhaust:
        ave = ZERO
        for b in product((ZERO, ONE), repeat=len(I)):
            bits = dict(zip(I, b))
            mass = ONE
            for i in I:
                mass *= p[i] if bits[i] else 1 - p[i]
            packing(bits)
            ave += mass * objective(bits)
            audit["patterns"] += 1
        assert ave == value
    for i in I:
        pr = p[i]
        p[i] = ZERO
        low = objective(p)
        p[i] = ONE
        high = objective(p)
        assert value == pr * high + (1 - pr) * low
        p[i] = ONE if pr and high < low else ZERO
        value = objective(p)
    assert value <= initial
    packing(p)
    opened = {i for i in I if p[i]}
    scale = {s: w * prod(p, loss) for s, (de, w, M, G, loss) in info.items()}
    spare = {e: prod(p, loss) for e, loss in residual.items()}
    first = matrix(len(y), n)
    for s, (de, w, M, G, loss) in info.items():
        rest = ONE
        for i, a in loss.items():
            first[i][s] = de * rest * p[i] * a
            rest *= 1 - p[i] * a
        assert de * rest + sum(row[s] for row in first) == de
    for i in I:
        assert sum(first[i]) <= sum(z[i]) * (1 / y[i] - WMAX) if y[i] else not sum(first[i])
    return (
        initial,
        value,
        opened,
        scale,
        spare,
        first,
        {P: expect(t, p) for P, t in pieces.items() if t[0]},
        {k: expect(t, p) for k, t in grant.items()},
    )


def transfer(n, u, f, y, d, I, z, L, save, base, scale, early):
    """Execute the common row reductions with the scale-dependent potential."""
    # save is L in ordinary mode, 2 times the reserved reverse length otherwise.
    m = len(y)
    mult = dict.fromkeys(I, ONE)
    grid = 100000 * m * n
    live = {s for s, g in scale.items() if g}
    rates = {s: band(sum(z[i][s] for i in I)) for s in live}
    opened = set()
    moves = []
    extra = matrix(m, n)

    def fee(i):
        return mult[i] * y[i] * f[i] / C0

    def coeff(s, i):
        A, U, t = rates[s]
        v = save[s][i]
        return A * v + Q(3, 2) * (L[s][i] - v), t * v + U * (L[s][i] - v)

    def pot():
        v = sum(fee(i) for i in I if i not in early)
        for s in live:
            g = scale[s]
            for i in L[s]:
                a, t = coeff(s, i)
                v += mult[i] * z[i][s] * (g * a + max(0, g - 1) * t)
        return v

    def remove(p, sig, offers):
        cost = load = ZERO
        for s in sorted(live):
            V = {i: mult[i] * z[i][s] for i in L[s] if mult[i]}
            g = scale[s]
            q = sum(V.values())
            amount = g * (q - C0) * offers.get(s, ZERO)
            extra[p][s] += amount
            cost += amount * L[s].get(p, ZERO)
            load += amount
            h = g * (1 - offers.get(s, ZERO))
            left = q - C0
            dropped = ZERO
            count = 0
            for i in sorted(V, key=lambda i: (L[s][i], i)):
                b = V[i] * sig.get(i, ZERO)
                dropped += b
                part = min(b, left)
                left -= part
                if h * part:
                    count += 1
                    moves.append((s, i, p, part, h))
                    load += part * h
                    cost += part * (
                        h * (base[s][i] + L[s][i] + d[n + i][n + p])
                        - min(ONE, h) * save[s][i]
                    )
            assert amount + h * (left + min(q - C0, dropped)) == g * (q - C0)
            audit["bundles"] += int(count > 1)
            audit["overlap"] += int(amount > 0 and dropped > 0)
            scale[s] = h
            if not left or not h:
                live.remove(s)
        for i, v in sig.items():
            mult[i] *= 1 - v
            assert 0 <= mult[i] <= 1 and (mult[i] * grid).denominator == 1
        return cost, load

    spent = ZERO
    start = pot()
    for i in sorted(early):
        before = pot()
        cost, load = remove(i, {i: ONE}, {})
        assert cost + pot() <= before and load <= WMAX * sum(z[i])
        spent += cost
    while live:
        before = pot()
        rows = sorted(i for i in I if mult[i] and any(z[i][s] for s in live))
        b = {i: mult[i] * y[i] / C0 for i in rows}
        v = {(i, s): mult[i] * z[i][s] for s in live for i in rows}
        q = {s: sum(v[i, s] for i in rows) for s in live}
        X = {(i, s): v[i, s] * scale[s] for i, s in v}
        weight = {i: sum(X[i, s] for s in live) for i in rows}
        joint = {
            (p, i): sum(X[i, s] * v[p, s] / q[s] for s in live) for p in rows for i in rows
        }
        mu = {i: b[i] * (1 - joint[i, i] / weight[i]) / (1 - b[i]) for i in rows}
        assert all(
            b[i] <= mu[i] and sum(joint[p, i] for p in rows) == weight[i] for i in rows
        )
        offers = {}
        donor = {}
        gain0 = Counter()
        rhs = ZERO
        for s in live:
            g = scale[s]
            l = max(ZERO, 1 - 1 / g)
            j = min(1 / C0, 2 / q[s], (CAP - g) / (g * (q[s] - C0)))
            assert l <= j * C0 <= 1 and j * q[s] <= 2
            A, U, t = rates[s]
            C = min(ONE, A - (1 - t) * l)
            eff = ZERO
            for i in rows:
                if not X[i, s]:
                    continue
                a0, t0 = coeff(s, i)
                Z = L[s][i]
                v0 = save[s][i]
                D = a0 + l * t0 / (j * C0)
                eff += v[i, s] * D
                donor[i, s] = C * v0 + Q(1, 2) * (Z - v0) - base[s][i]
                assert 0 <= donor[i, s] <= Z - base[s][i]
                assert j * (q[s] * D - (q[s] - C0) * Z) + donor[i, s] + base[s][i] >= 2 * Z
                rhs += X[i, s] * (
                    j * (q[s] * D - (q[s] - C0) * Z) + donor[i, s] + base[s][i] - 2 * Z
                )
            for p in rows:
                benefit = eff - (q[s] - C0) * L[s].get(p, ZERO)
                e = offers[p, s] = j * v[p, s] / b[p] if benefit >= 0 else ZERO
                assert 0 <= e <= 1
                gain0[p] += g * e * benefit
                h = g * (1 - e)
                audit["scale_drop"] += int(g > 1 and 0 < h < 1)
                for i in rows:
                    if X[i, s]:
                        a0, t0 = coeff(s, i)
                        assert max(0, g - 1) - max(0, h - 1) >= g * e * l / (j * C0)
                        assert (
                            h * a0 + max(0, h - 1) * t0
                            >= h * (donor[i, s] + L[s][i] + base[s][i])
                            - min(h, ONE) * save[s][i]
                        )
        mean = ZERO
        choices = []
        for p in rows:
            sig = {i: joint[p, i] / (mu[p] * weight[i]) for i in rows}
            assert all(0 <= v0 <= 1 for v0 in sig.values())
            e = {s: offers[p, s] for s in live}
            direct = sum(e[s] * scale[s] * (q[s] - C0) for s in live)
            load = weight[p] + sum(sig[i] * weight[i] for i in rows if i != p)
            assert load == weight[p] / b[p] and direct + load <= (1 - SLACK) * u[p]
            coef = {
                i: fee(i) * (i != p)
                + sum(
                    X[i, s] * (1 - e[s]) * (donor[i, s] - d[n + i][n + p])
                    for s in live
                    if X[i, s]
                )
                for i in rows
            }
            gain = fee(p) - f[p] + gain0[p] + dot(coef, sig)
            mean += mu[p] * gain
            if gain >= 0:
                choices.append((gain, p, sig, e, coef))
        assert choices and mean >= rhs >= 0
        gain, p, sig, e, coef = max(choices)
        for i in rows:
            amt = mult[i] * (1 - sig[i]) * grid
            k = amt // 1
            if k != amt:
                k += int(coef[i] < 0)
                audit["up" if coef[i] < 0 else "down"] += 1
            sig[i] = 1 - Q(k, grid) / mult[i]
        cost, load = remove(p, sig, e)
        rest, own = remove(p, {p: ONE}, {})
        assert load + own <= u[p]
        bill = f[p] + cost + rest
        assert bill + pot() + gain <= before and p not in opened and p not in early
        opened.add(p)
        spent += bill
        audit["pivots"] += 1
    assert spent <= start
    return opened, moves, extra, start


def point_of(u, assignments):
    return [Q(sum(i in p for p in assignments), len(assignments)) for i in range(len(u))] + [
        Q(sum(p[j] == i for p in assignments), len(assignments))
        for i in range(len(u))
        for j in range(len(assignments[0]))
    ]


def run(n, u, f, d, pt, exhaust=False, given=None):
    """Check a selected block, realize grants, and optimize the final assignment."""
    m = len(u)
    y = pt[:m]
    x = [pt[m + i * n : m + (i + 1) * n] for i in range(m)]
    F = range(m)
    D = range(n)
    U = [i for i in F if y[i] >= A0]
    I = [i for i in F if i not in U]
    R, T, h = maxcut(n, u, x, U, T0)
    H = [i for i in U if i not in T]
    E = [j for j in D if j not in R]
    G, g = fill(R, T, u, d, n)
    W = [j for j in R if j not in g]
    paths = test_block(n, u, R, T, g, pt) if given is None else given
    if paths is None:
        cut = fixture_cut(n, u, R, T, g, pt)
        assert dot(cut[0], pt) > cut[1]
        audit["cuts"] += 1
        return cut

    def C(A, V):
        return sum((x[i][j] * d[j][n + i] for i in A for j in V), ZERO)

    assert G <= ALPHA * C(T, R)
    fw, hit, back, labels = Counter(), Counter(), Counter(), Counter()
    z = matrix(m, n)
    L = {s: Counter() for s in W}
    base = {s: Counter() for s in W}
    save = {s: Counter() for s in W}
    lengths = {}
    for P, v in paths.items():
        s, i = P[0], P[-1] - n
        assert v > 0 and len(P) == len(set(P)) and s in W and i not in T
        z[i][s] += v
        a, b = ZERO, ZERO
        for j, k in zip(P[::2], P[1::2]):
            fw[k - n, j] += v
            if k != P[-1]:
                a += d[j][k]
        for e in rev(P):
            b += d[e[0]][e[1]]
            assert g[e[1]] == e[0] - n
            labels[e, i] += v
            back[e] += v
            if i in H:
                hit[e] += v
        last = d[P[-2]][P[-1]]
        assert b <= a and d[s][n + i] <= a + b + last
        lengths[P] = a, b, last
        if i in I:
            L[s][i] += v * (a + b + last if LIFT else 2 * (a + last))
            base[s][i] += ZERO if LIFT else v * (a - b + last)
    assert all(v <= x[i][j] for (i, j), v in fw.items())
    assert all(v <= 1 for v in back.values())
    if LIFT:
        excess = sum(
            max(ZERO, mass - y[i]) * d[e[0]][e[1]] for (e, i), mass in labels.items()
        )
        assert excess <= C([i for i in F if i not in T], R)
    assert all(sum(z[i]) <= u[i] * y[i] and max(z[i]) <= y[i] for i in F)
    for s in W:
        assert sum(z[i][s] for i in F) == 1
        for i in L[s]:
            L[s][i] /= z[i][s]
            base[s][i] /= z[i][s]
            assert 0 <= base[s][i] <= min(L[s][i] / 2, L[s][i] - d[s][n + i])
    first0, first1, early, scale, spare, off, req, grants = early_round(
        n, y, f, d, I, W, z, L, paths, lengths, hit, exhaust
    )
    for P, v in paths.items():
        s, i = P[0], P[-1] - n
        if i in I:
            save[s][i] += (
                v
                / z[i][s]
                * (
                    2 * sum(spare.get(e, ONE) * d[e[0]][e[1]] for e in rev(P))
                    if LIFT
                    else L[s][i]
                )
            )
    J, moves, direct, capital = transfer(n, u, f, y, d, I, z, L, save, base, scale, early)
    X = matrix(m, n)
    for j, i in g.items():
        X[i][j] = ONE
    for i in H:
        for j in E:
            X[i][j] = h[i][j]
    used = Counter()

    def route(P, mass, use, p):
        cuts = sorted({ZERO, mass, *use.values()})
        for e, r in use.items():
            assert 0 <= r <= mass
            used[e] += r
            audit["partial"] += int(0 < r < mass)
        for left, right in zip(cuts, cuts[1:]):
            j = P[0]
            for t, k in rev(P):
                if use[t, k] >= right:
                    X[t - n][j] += right - left
                    X[t - n][k] -= right - left
                    j = k
            X[p][j] += right - left

    Hcost = start_cost = ZERO
    check = matrix(m, n)
    for P, v in paths.items():
        s, i = P[0], P[-1] - n
        a, b, last = lengths[P]
        if i in H:
            rate = min(ALPHA, 1 / sum(z[k][s] for k in H))
            Hcost += v * (rate * (a + b + last) - 2 * b)
            route(P, rate * v, dict.fromkeys(rev(P), v), i)
            continue
        if P in req:
            uses = {e: grants[P, e] for e in rev(P)}
            start_cost += req[P] * (a + b + last) - 2 * sum(
                d[e[0]][e[1]] * g0 for e, g0 in uses.items()
            )
            route(P, req[P], uses, i)
            check[i][s] += req[P]
        original = ZERO
        for col, k, p, part, rate in moves:
            if col == s and k == i:
                amt = part * v / z[i][s]
                original += amt
                uses = {e: min(ONE, rate) * amt * spare.get(e, ONE) for e in rev(P)}
                audit["late_grants"] += int(bool(uses))
                route(P, amt * rate, uses, p)
        assert original <= v
    if LIFT:
        assert check == off
    for i in I:
        for s in W:
            X[i][s] += direct[i][s]
            if not LIFT:
                X[i][s] += off[i][s]
                start_cost += off[i][s] * L[s].get(i, ZERO)
    assert all(v <= 1 for v in used.values())
    assert start_cost + capital + sum(f[i] for i in early) <= first1
    opened = set(U) | early | J
    assert all(min(X[i]) >= 0 and sum(X[i]) <= u[i] * int(i in opened) for i in F)
    assert all(sum(X[i][s] for i in F) == 1 for s in D)
    fixed = G + ALPHA * C(H, E) + sum(f[i] for i in U) + Hcost
    target = K * (sum(f[i] * y[i] for i in F) + C(F, D))
    frac = sum(f[i] + sum(X[i][s] * d[n + i][s] for s in D) for i in opened)
    out = integral(n, u, f, d, opened)
    assert out <= frac <= fixed + first1 <= fixed + first0 <= target
    audit["rounds"] += 1
    audit["mixed"] += int(bool(early and J))
    return out


def fixtures():
    rnd = Random(541)
    for k in range(90):
        n = 3 + k % 3
        m = 8 + k % 5
        u = [rnd.randrange(1, n), rnd.randrange(1, n)] + [n] * (m - 2)
        f = [rnd.choice([0, 1, 20, 100000]) for i in u]
        d = distances(rnd.sample(range(120), n + m), k % 4 == 0)
        S = []
        for i in range(2, m):
            a = [i] * n
            idx = rnd.sample(list(range(n)), n)
            for h in range(2):
                for l in range(min(len(idx), rnd.randint(0, u[h]))):
                    a[idx.pop()] = h
            S.append(tuple(a))
        point = point_of(u, S)
        if k % 6 == 0:
            point[m + n * 2] = ONE
        assert isinstance(run(n, u, f, d, point, k < 12), int)
    for k in range(36):
        n, m = rnd.randint(2, 5), rnd.randint(2, 5)
        u = [rnd.randint(1, n) for i in range(m)]
        if sum(u) < n:
            u[0] = n
        f = [rnd.randint(0, 80) for i in u]
        d = distances(rnd.sample(range(90), n + m), bool(k % 2))
        optimize_fixture(n, u, f, d)
    for n in range(5, 9):
        u = [n - 1, n]
        d = [[int(i != j) for j in range(n + 2)] for i in range(n + 2)]
        optimize_fixture(n, u, [0, 500], d)
    # Selected success can be followed by a different frozen block's rejection.
    u = [2, 3]
    pt = list(map(Q, [1, "1/3"] + ["2/3"] * 3 + ["1/3"] * 3))
    d = distances(range(5))
    assert isinstance(run(3, u, [0, 1], d, pt), int)
    _, g = fill(range(3), [0], u, d, 3)
    assert test_block(3, u, range(3), [0], g, pt) is None
    assert dot((cut := fixture_cut(3, u, range(3), [0], g, pt))[0], pt) > cut[1]
    print("end-to-end", sorted(audit.items()), flush=True)


def optimize_fixture(n, u, f, d):
    # Optimize the box master on finitely many frozen cuts. Explicit
    # auxiliary empty-block assignments allow x to exceed those assignments.
    m = len(u)
    off = m * (n + 1)
    rows = [({i: 1}, 1) for i in range(off)]
    obj = {i: -f[i] for i in range(m)}
    for i in range(m):
        a = {i: -u[i]}
        for j in range(n):
            k = m + n * i + j
            obj[k] = -d[n + i][j]
            a[off + i * n + j] = 1
            rows.extend([({off + i * n + j: 1, i: -1}, 0), ({off + i * n + j: 1, k: -1}, 0)])
        rows.append((a, 0))
    for j in range(n):
        for v in [-1, 1]:
            rows.append(({off + i * n + j: v for i in range(m)}, v))
    opt = integral(n, u, f, d)
    for it in range(60):
        p, _ = simplex(off + m * n, rows, obj)
        assert p is not None
        bound = -dot(obj, p)
        assert bound <= opt
        result = run(n, u, f, d, p[:off])
        if isinstance(result, int):
            assert opt <= result <= K * bound
            audit["optimized"] += 1
            return
        rows.append(result)
        for z in product(range(m), repeat=n):
            if all(z.count(i) <= u[i] for i in range(m)):
                assert dot(result[0], point_of(u, [z])) <= result[1]
                audit["cut_checks"] += 1
    raise AssertionError("fixture iteration bound")


def stress():
    rnd = Random(9854)
    for trial in range(80):
        n = 3 + trial % 4
        m = 10 + trial % 3
        I = range(m)
        W = range(n)
        y = [A0 * Q(rnd.randint(60, 99), 100) for i in I]
        z = matrix(m, n)
        scale = {}
        d = distances(rnd.sample(range(150), m + n), trial % 5 == 0)
        price = {s: {} for s in W}
        save = {s: {} for s in W}
        base = {s: {} for s in W}
        for s in W:
            r = rnd.choice([ONE, (B + ONE) / 2, B + Q(1, pow(10, 10)), Q(7, 8), Q(93, 100)])
            left = r
            for i in rnd.sample(list(I), m):
                z[i][s] = min(y[i], left)
                left -= z[i][s]
                if z[i][s]:
                    h = ZERO if LIFT else d[n + i][s] * rnd.randint(0, 1)
                    base[s][i] = h
                    price[s][i] = d[n + i][s] + h
                    save[s][i] = price[s][i] * (Q(rnd.randint(0, 10), 10) if LIFT else ONE)
            assert left == 0
            scale[s] = ALPHA * (r - B) / (r - C0) * rnd.choice([ONE, ONE, Q(7, 10)])
        u = [max(1, -(-sum(z[i]) / y[i] // 1)) for i in I]
        old = scale.copy()
        f = [rnd.choice([0, 3, 300, 800000]) for _ in I]
        J, moves, extra, cap = transfer(n, u, f, y, d, I, z, price, save, base, scale, set())
        for i in I:
            assert sum(extra[i]) + sum(t * h for s, k, p, t, h in moves if p == i) <= u[
                i
            ] * int(i in J)
        for s in W:
            assert sum(extra[i][s] for i in I) + sum(
                t * h for a, k, p, t, h in moves if a == s
            ) == (old[s] * (sum(z[i][s] for i in I) - C0))
    assert all(audit[k] for k in ("up", "down", "scale_drop", "overlap", "bundles"))
    print("transfer stress", sorted(audit.items()), flush=True)


def subsets(L):
    for k in range(len(L) + 1):
        yield from combinations(L, k)


def full_lift():
    u, y, x = split_instance()
    point = y + sum(x, [])
    assert all(dot(a, point) <= b for a, b in natural_rows(7, u))

    # Within each pair order the two owners. Reflect the A,B groups as well.
    def reflect(g):
        return tuple(5 - i if i >= 2 else i for i in g)

    def canonical(g):
        return tuple(sum((sorted(g[i:j]) for i, j in [(0, 2), (2, 3), (3, 5), (5, 7)]), []))

    cases = set()
    for g in product(range(-1, 4), repeat=7):
        if any(g.count(i) > u[i] for i in range(4)):
            continue
        stats["internal_partials"] += 1
        cases.add(min(canonical(g), canonical(reflect(g[:3] + g[5:] + g[3:5]))))
    for g in sorted(cases, key=lambda p: (p.count(-1), p)):
        assert small_mfn(u, y, x, g), g
        stats["lift_representatives"] += 1
    assert (stats["internal_partials"], stats["lift_representatives"]) == (4817, 539)
    print(
        "MFN partials", stats["internal_partials"], stats["lift_representatives"], flush=True
    )


def completed_start():
    """Test a tight aggregate block in which an inactive start changes a grant."""
    n = 4
    u = [1, 1, 2, 2, 2, 1, 1, 1]
    y = [ONE] * 3 + [Q(1, 5)] * 5
    # Vertices 4, 5 are internal, 6 is the large exit and 7 is the shared exit.
    d = [[Q(int(a != b), 40) for a in range(12)] for b in range(12)]
    for t in (4, 5):
        for k in range(12):
            if k not in (4, 5):
                d[t][k] = d[k][t] = ONE if k == t - 4 else Q(41, 40)
    d[4][5] = d[5][4] = Q(2)
    assert all(d[i][j] <= d[i][k] + d[k][j] for i, j, k in product(range(12), repeat=3))
    paths = {
        (2, 4, 0, 7): Q(1, 5),
        (3, 4, 0, 5, 1, 7): Q(1, 20),
        (3, 4, 0, 5, 1, 6): Q(1, 4),
        (3, 6): Q(11, 20),
        (3, 8): Q(3, 20),
    }
    paths.update({(2, t): Q(1, 5) for t in range(8, 12)})
    x = matrix(len(u), n)
    for path, mass in paths.items():
        for j, t in zip(path[::2], path[1::2]):
            x[t - n][j] += mass
    x[0][0] = Q(1, 2)
    x[1][1] = Q(7, 10)
    pt = y + sum(x, [])
    assert all(dot(a, pt) <= b for a, b in natural_rows(n, u))
    R, T, _ = maxcut(n, u, x, [0, 1, 2], T0)
    assert (R, T) == (tuple(range(n)), (0, 1))
    assert fill(R, T, u, d, n)[1] == {0: 0, 1: 1}
    assert [sum(v for P, v in paths.items() if P[0] == s and P[-1] >= 7) for s in (2, 3)] == [
        ONE,
        Q(1, 5),
    ]
    pieces, total, clipping = block_pieces(n, y, paths)
    assert pieces.keys() == paths.keys()
    assert total[(4, 0), 3] == Q(1, 4) and clipping[(4, 0), 3] == Q(4, 5)
    excess = sum(d[a][b] * max(ZERO, v - y[i]) for ((a, b), i), v in total.items())
    assert excess == sum(x[i][j] * d[n + i][j] for i in range(2, 8) for j in R) == Q(1, 20)
    run(n, u, list(range(8)), d, pt, True, paths)
    assert audit["patterns"] == 32 and audit["completed_start_clip"] == 1
    print("all-path clipping: v = 1/4, k = 4/5, 32 patterns", flush=True)


def metric_b(uu, yy, xx, R, T, g):
    """Check the outside rectangle and both sides of the exact threshold."""
    m = len(uu)
    pt = yy + sum(xx, [])
    for eps in (Q(1, 100), Q(1, 9) - Q(1, 1000), Q(1, 9), Q(1, 9) + Q(1, 1000), Q(1, 8)):
        alt = [
            [int(i != j) * (1 if 7 <= i <= 10 or 7 <= j <= 10 else eps) for i in range(m + 7)]
            for j in range(m + 7)
        ]
        for j in R:
            for i in T:
                if g.get(j) != i:
                    alt[7 + i][j] = alt[j][7 + i] = 1 + eps
        assert all(
            alt[a][b] <= alt[a][k] + alt[k][b] for a, b, k in product(range(m + 7), repeat=3)
        )
        assert fill(R, T, uu, alt, 7)[1] == g
        allowance = sum(xx[i][j] * alt[7 + i][j] for i in range(4, m) for j in R)
        assert allowance == (4 + 6 + 4 + 4) * eps / 6 == 3 * eps
        witness = test_block(7, uu, R, T, g, pt, alt)
        assert (witness is not None) == (eps >= Q(1, 9))
        if eps == Q(1, 9):
            _, total, _ = block_pieces(7, yy, witness)
            excess = sum(alt[a][b] * max(ZERO, v - yy[i]) for ((a, b), i), v in total.items())
            assert excess == allowance == Q(1, 3)
        assert block(7, uu, R, T, g, pt, alt, True)[0] is not None
    print("Metric B: outside cost 3 eps, threshold 1/9, copies", (m - 4) // 4, flush=True)


def seven():
    u, y, x = split_instance()
    T = tuple(range(4))
    R = tuple(range(7))
    g = {0: 0, 1: 1, 2: 0, 4: 2, 6: 3}
    for copies in (1, 2):
        uu = u[:4] + u[4:] * copies
        yy = y[:4] + [v / copies for v in y[4:]] * copies
        xx = x[:4] + [[v / copies for v in row] for row in x[4:]] * copies
        m = len(uu)
        d = [[2 * int(i != j) for i in range(m + 7)] for j in range(m + 7)]
        for j, i in g.items():
            d[j][7 + i] = d[7 + i][j] = 1
        pt = yy + sum(xx, [])
        assert all(dot(a, pt) <= b for a, b in natural_rows(7, uu))
        assert fill(R, T, uu, d, 7)[1] == g
        assert test_block(7, uu, R, T, g, pt) is None
        metric_b(uu, yy, xx, R, T, g)
        if copies == 1:
            margins = []
            for T0a in subsets(T):
                for R0 in subsets(R):
                    if sum(u[i] for i in T0a) >= len(R0):
                        continue
                    G, gg = fill(R0, T0a, u, d, 7)
                    outside = sum(
                        x[i][j] * d[7 + i][j] for i in range(m) if i not in T0a for j in R0
                    )
                    margins.append(outside - Q(2, 3) * G)
                    assert test_block(7, u, R0, T0a, gg, pt, d) is not None, (R0, T0a, gg)
                    audit["aggregate_blocks"] += 1
            assert min(margins) == Q(2, 3)
        else:
            assert [i for i in range(m) if yy[i] >= A0] == list(T)
            assert maxcut(7, uu, xx, T, T0)[:2] == (R, T)
            paths = test_block(7, uu, R, T, g, pt, d)
            assert paths is not None
            value = run(7, uu, list(range(m)), d, pt, True, paths)
            assert audit["softened"] > 0
            print(
                "split seven, aggregate objective on openings",
                value,
                sorted(audit.items()),
                flush=True,
            )
    # All integral assignments in the unsplit instance. Test the injection
    # directly, with no assumption about optimal fees or opening of unused sites.
    for assignment in product(range(8), repeat=7):
        if any(assignment.count(i) > u[i] for i in range(4)):
            continue
        hit = set()
        visited = set()
        for P in direct_paths(range(7), range(4), g, assignment, 7):
            end = P[-1] - 7
            for t, j in zip(P[1:-1:2], P[2::2]):
                assert (
                    (t, j) not in visited and t - 7 in assignment and assignment[j] != t - 7
                )
                visited.add((t, j))
            for j in P[:-2:2]:
                assert assignment[j] != end and (j, end) not in hit
                hit.add((j, end))
        audit["seven_integrals"] += 1


def shared_bits():
    # Five clients. Four starts, a single common slot and a variable H mass.
    # Each start still sums to one unit. A private fraction goes directly to i.
    rnd = Random(549851)
    n, m = 5, 6
    I = list(range(2, m))
    W = range(4)
    for trial in range(4):
        d = distances(rnd.sample(range(60), n + m))
        y = [ONE, ONE] + [Q(1, 5)] * 4
        f = [rng.randrange(50) for i in y]
        v = Q(trial, 8)
        hit = Counter({(n, 4): v})
        paths = Counter()
        z = matrix(m, n)
        lengths = {}
        L = {s: {} for s in W}
        for s in W:
            r = rnd.choice([Q(1, 2), Q(3, 4), Q(4, 5)])
            for i in I:
                mass = (1 - v) / 16
                z[i][s] = r / 4
                P = (s, n, 4, n + i)
                paths[P] = mass
                lengths[P] = d[s][n], d[n][4], d[4][n + i]
                paths[(s, n + i)] = z[i][s] - mass
                lengths[(s, n + i)] = (0, 0, d[s][n + i])
                L[s][i] = (sum(lengths[P]) * mass + d[s][n + i] * (z[i][s] - mass)) / z[i][s]
        early_round(n, y, f, d, I, W, z, L, paths, lengths, hit, True)
    assert audit["patterns"] == 64 and audit["repeated_bit"] == 48
    print("mixed edge stress", sorted(audit.items()), flush=True)


def price_limit(k, pooled):
    # Necessary flat-column test for the *particular* scale-dependent proof.
    stack = [(1 / k, Q(1, 2), ZERO, k - 2, 0)]
    total = depth = 0
    floor = None
    while stack:
        p, q, l, h, level = stack.pop()
        h = min(h, k - 1 / q)
        if h < l:
            continue
        W = 1 / (1 - p)
        U = 1 / p - W
        F = max(Q(3, 2) - q, (Q(3, 2) + p + p * p - q * U / 2) / (1 + q))
        exp_low = sum(pow(-h, j) / factorial(j) for j in range(20))
        assert exp_low > 0
        if pooled:
            D = max(Q(3, 2), Q(3, 2) * (1 + p) - q * U * (Q(1, 2) + q))
            prob = max(Q(363, 1000), sum(pow(-l, j) / factorial(j) for j in range(13)))
            P = 1 - sum(pow(-l, j) / factorial(j + 1) for j in range(13))
            assert 0 <= prob <= 1 and 0 <= P <= 1 and D >= F
            F = prob * F + (1 - prob) * D
        else:
            P = ONE
        lower = W + 2 * (P + (W * F - P) * exp_low)
        if lower > k:
            total += 1
            depth = max(depth, level)
            floor = min(floor or lower, lower)
            continue
        assert level < 32, (k, p, q, l, h)
        if not pooled or 8 * (q - p) > h - l:
            mid = (p + q) / 2
            stack.extend([(p, mid, l, h, level + 1), (mid, q, l, h, level + 1)])
        else:
            mid = (l + h) / 2
            stack.extend([(p, q, l, mid, level + 1), (p, q, mid, h, level + 1)])
    print("flat price exclusion", k, total, depth, floor * pow(10, 9) // 1, flush=True)


if __name__ == "__main__":
    price_limit(Q(41, 10), False)
    price_limit(Q(189, 50), True)
    for mode in (False, True):
        setup(mode)
        audit.clear()
        certify()
        audit.clear()
        fixtures()
        assert audit["rounds"] == 131 and audit["optimized"] == 40 and audit["mixed"]
        audit.clear()
        stress()
    audit.clear()
    shared_bits()
    audit.clear()
    completed_start()
    full_lift()
    audit.clear()
    seven()
    assert audit["aggregate_blocks"] == 1234 and audit["seven_integrals"] == 860864
    print("integral assignments", audit["seven_integrals"])
    print("PASS. Ordinary and MFN 513/125, aggregate and labelled 383/100.")
