"""Effect of degenerate (equal-weight) matchings on the logical error rate of hard-decision MWPM.

For every sampled syndrome the minimum correction weight is computed separately in each of the two
logical classes, by adding the logical test vector as an extra check. A strictly lighter wrong class
is a failure of every exact matcher; a tie is decided by the implementation. This gives bounds that
any exact MWPM must respect, and a mean correction weight that does not depend on the tie rule.
"""
import csv, sys, time
import numpy as np, pymatching
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import csr_matrix
from pathlib import Path
from reference import code, q_eff
ROOT = Path(__file__).resolve().parents[1]
def point(a):
    d, s, N, seed = a; rng = np.random.default_rng([77, seed, d, round(s*1e4)]); HX, HZ, lx, lz = code(d); n = HX.shape[1]; q = float(q_eff(s))
    lo = np.zeros(N, bool); hi = np.zeros(N, bool); rnd = np.zeros(N, bool); ties = 0; wt = 0.
    for H, l in ((HZ, lx), (HX, lz)):
        E = (rng.random((N, n)) < q).astype(np.uint8); syn = E @ H.T % 2; act = E @ l % 2
        m = pymatching.Matching(csr_matrix(np.vstack([H, l]))); w = []
        for c in (0, 1): w.append(m.decode_batch(np.column_stack([syn, np.full(N, c, np.uint8)]).astype(np.uint8), return_weights=True)[1])
        w = np.round(np.array(w)).astype(int); right = w[act, np.arange(N)]; wrong = w[1-act, np.arange(N)]
        t = right == wrong; f = wrong < right; lo |= f; hi |= f | t; rnd |= f | (t & (rng.random(N) < .5)); ties += t.sum(); wt += w.min(0).sum()
    return dict(d=d, sigma=s, seed=seed, trials=N, lo=int(lo.sum()), hi=int(hi.sum()), rnd=int(rnd.sum()), ties=int(ties), weight=wt/N)
if __name__ == "__main__":
    J = [(d, s, 10000, k) for d in (3, 5, 7, 9, 11, 13) for s in (.3, .4, .45, .5, .51, .52, .53, .54, .55) for k in range(1, 21)]; t0 = time.time()
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(point, J))
    with open(ROOT/"data/ties.csv", "w", newline="") as f: w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
    print("done", len(R), round(time.time()-t0))
