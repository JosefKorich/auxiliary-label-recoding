"""Exact check of the Section 3 example. Python 3, no data or training."""
from itertools import product
from collections import Counter

def check():
    p = 7
    rows = list(product(range(p), repeat=4))
    # Expand (a+b+b*x)*(c+d+d*x) directly with x^2 = 3.
    first = [((a+b)*(c+d)+3*b*d) % p for a,b,c,d in rows]
    target = [((a+b)*d+b*(c+d)) % p for a,b,c,d in rows]
    labels = [[(z-k*y) % p for z,y in zip(first,target)] for k in range(p)]
    changed = {i for i,y in enumerate(target) if y}
    assert len(rows) == 2401 and len(changed) == 2016
    assert {(3,1),(3,2)} <= set(zip(first,target))
    for k,aux in enumerate(labels):
        assert Counter(aux) == Counter(first)
        assert [(f+k*y) % p for f,y in zip(aux,target)] == first
        assert (aux == [(a*c+2*b*d) % p for a,b,c,d in rows]) == (k == 1)
        for earlier in labels[:k]:
            assert {i for i,(x,y) in enumerate(zip(aux,earlier)) if x != y} == changed
    print('All 21 coefficient pairs agree on 385 rows and differ on the same 2016 rows.')

if __name__ == '__main__':
    check()

def check_tie():
    """Equal-support comparison, with unsheared input coordinates."""
    p = 7
    rows = list(product(range(p), repeat=4))
    D = [(a*c+3*b*d)%p for a,b,c,d in rows]
    C = [(a*d+b*c)%p for a,b,c,d in rows]
    y = [(d-c)%p for d,c in zip(D,C)]
    z = [(d+c)%p for d,c in zip(D,C)]
    for k in range(p):
        f = [(a-k*b)%p for a,b in zip(z,y)]
        assert Counter(f) == Counter(z)
        assert [(u+k*v)%p for u,v in zip(f,y)] == z
        assert (f == [2*d%p for d in D]) == (k == 6)
        assert (f == [2*c%p for c in C]) == (k == 1)
        assert sum(v%p!=0 for v in [1-k,1+k,1+k,3*(1-k)]) == (2 if k in (1,6) else 4)
    print('Control verified for all 2401 inputs and 7 coefficients. Algebraic check only.')

if __name__ == '__main__':
    check_tie()

def check_three_terms():
    """Appendix E. Iterate over every nonsquare, nonzero shear and coefficient."""
    total = 0
    for p in (5, 7):
        squares = {x*x % p for x in range(p)}
        for r in set(range(1,p)) - squares:
            for t in range(1,p):
                counts = Counter()
                for k in range(p):
                    terms = [1, t-k, t-k, r+t*t-2*t*k]
                    count = sum(x % p != 0 for x in terms)
                    counts[count] += 1
                    assert (count == 3) == (terms[-1] % p == 0)
                    assert (count == 3) == (k == (r+t*t)*pow(2*t,-1,p) % p)
                    assert (count == 2) == (k == t)
                    assert 2*t % p != 0
                    total += 1
                assert counts == {2:1, 3:1, 4:p-2}
    print(f'Appendix E check passed for {total} coefficient choices.')

if __name__ == '__main__':
    check_three_terms()
