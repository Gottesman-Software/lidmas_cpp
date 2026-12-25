"""Independent check of the paper_02 noise model and decoders (no LiDMaS+ code).

Own lattice, own sampler, PyMatching for matching, ldpc for BP and BP+OSD.
Decoders: hard MWPM (uniform weights), analog MWPM (weights from the GKP residual),
BP (sum-product, 80 iterations, matched prior) and BP+OSD-0.
"""
import csv, math, sys, time
import numpy as np, pymatching
from concurrent.futures import ProcessPoolExecutor
from ldpc import BpDecoder, BpOsdDecoder
from scipy.sparse import csr_matrix
from scipy.special import erfc
RP = math.sqrt(math.pi); PG = PI = PL = 0.005

def code(d):
    """Edges of a planar code: d rows of d horizontal, (d-1)x(d-1) vertical qubits."""
    n = d*d + (d-1)**2; h = lambda r, c: r*d + c; v = lambda r, c: d*d + r*(d-1) + c
    star = [[h(r, c), h(r, c+1)] + ([v(r-1, c)] if r else []) + ([v(r, c)] if r < d-1 else []) for r in range(d) for c in range(d-1)]
    plaq = [[h(r, c), h(r+1, c)] + ([v(r, c-1)] if c else []) + ([v(r, c)] if c < d-1 else []) for r in range(d-1) for c in range(d)]
    def mat(s):
        H = np.zeros((len(s), n), np.uint8)
        for i, q in enumerate(s): H[i, q] = 1
        return H
    HX, HZ = mat(star), mat(plaq); assert not ((HX.astype(int) @ HZ.T) % 2).any()
    lx = np.zeros(n, np.uint8); lx[[h(0, c) for c in range(d)]] = 1   # tests residual X errors, commutes with stars
    lz = np.zeros(n, np.uint8); lz[[h(r, 0) for r in range(d)]] = 1
    assert not ((HX.astype(int) @ lx) % 2).any() and not ((HZ.astype(int) @ lz) % 2).any()
    return HX, HZ, lx, lz

def conv(a, b): return a*(1-b) + b*(1-a)
def psig(s):
    a = RP/(2*math.sqrt(2)*s); return sum(erfc((4*k+1)*a) - erfc((4*k+3)*a) for k in range(30))
def q_eff(s): return (1-PL)*conv(conv(psig(s), PG), PI) + PL/2

def point(a):
    dec, d, s, N, seed = a
    rng = np.random.default_rng([seed, d, round(s*1e4)])
    HX, HZ, lx, lz = code(d); n = HX.shape[1]; q = float(q_eff(s))
    xi = rng.normal(0, s, (2, N, n)); k = np.rint(xi/RP); res = xi - k*RP
    e = (np.abs(k).astype(int) & 1).astype(np.uint8)
    for p in (PG, PI): e ^= (rng.random((2, N, n)) < p).astype(np.uint8)
    lost = rng.random((N, n)) < PL
    e = np.where(lost[None], rng.integers(0, 2, (2, N, n), dtype=np.uint8), e).astype(np.uint8)
    flip = float(e.mean()); bad = np.zeros(N, bool); inval = np.zeros(N, bool)
    for sec, (H, l) in enumerate(((HZ, lx), (HX, lz))):
        E = e[sec]; syn = (E @ H.T) % 2; act = (E @ l) % 2
        if dec == "mwpm":
            m = pymatching.Matching(csr_matrix(H)); C = m.decode_batch(syn)
        elif dec == "mwpm-analog":
            ms = np.arange(-6, 7); num = np.zeros((N, n)); den = np.zeros((N, n))
            for mm in ms:
                w = np.exp(-(res[sec] + mm*RP)**2/(2*s*s)); den += w; num += w*(mm & 1)
            pr = (1-PL)*conv(conv(num/den, PG), PI) + PL/2
            W = np.log((1-pr)/pr); C = np.zeros((N, n), np.uint8)
            for t in range(N):
                if syn[t].any(): C[t] = pymatching.Matching(csr_matrix(H), weights=W[t]).decode(syn[t])
        else:
            kw = dict(error_rate=q, max_iter=80, bp_method="product_sum")
            D = BpDecoder(csr_matrix(H), **kw) if dec == "bp" else BpOsdDecoder(csr_matrix(H), osd_method="osd_0", **kw)
            C = np.array([D.decode(x) for x in syn], np.uint8)
        iv = ((C @ H.T) % 2 != syn).any(1)
        inval |= iv; bad |= iv | (((C @ l) % 2) != act)
    return dict(decoder=dec, d=d, sigma=s, seed=seed, trials=N, fails=int(bad.sum()), invalid=int(inval.sum()), flip=flip, q=q)

if __name__ == "__main__":
    out, workers = sys.argv[1], int(sys.argv[2]); J = []
    for d in (3, 5, 7, 9, 11, 13):
        for s in (0.30, 0.40, 0.45, 0.50, 0.55): J += [("mwpm", d, s, 20000, k) for k in range(1, 6)]
    for d in (3, 5, 7, 9):
        for s in (0.20, 0.40, 0.50): J += [("bp", d, s, 10000, 1)]
        for s in (0.40, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56): J += [("bposd", d, s, 10000, 1)]
        for s in (0.50, 0.52, 0.54, 0.55, 0.56, 0.57, 0.58, 0.60, 0.62): J += [("mwpm-analog", d, s, 5000, k) for k in (1, 2, 3, 4)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex: R = list(ex.map(point, J))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
    print("done", len(R), round(time.time()-t0))
