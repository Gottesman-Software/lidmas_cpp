// Threshold estimate from a table of logical error rates, by the usual finite-size scaling fit:
// near the threshold the rate depends on distance and noise only through x = (σ − σ_th) d^(1/ν),
// and is fitted as p = A + B x + C x². Inputs are rows { d, s, k, n } (k failures in n trials).
// The quoted uncertainty is statistical only: the spread of σ_th over refits to tables redrawn
// from the binomial errors of the counts. It does not cover the choice of fit window or model.

// weighted least squares for A, B, C at fixed (σ_th, ν); returns chi²
function chi2(pts, sth, nu, out) {
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, t0 = 0, t1 = 0, t2 = 0;
  for (const p of pts) {
    const x = (p.s - sth) * Math.pow(p.d, 1 / nu), w = p.w, x2 = x * x;
    s0 += w; s1 += w * x; s2 += w * x2; s3 += w * x2 * x; s4 += w * x2 * x2;
    t0 += w * p.y; t1 += w * p.y * x; t2 += w * p.y * x2;
  }
  const det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s3 * s2) + s2 * (s1 * s3 - s2 * s2);
  if (!(Math.abs(det) > 1e-300)) return Infinity;
  const A = (t0 * (s2 * s4 - s3 * s3) - s1 * (t1 * s4 - s3 * t2) + s2 * (t1 * s3 - s2 * t2)) / det;
  const B = (s0 * (t1 * s4 - s3 * t2) - t0 * (s1 * s4 - s3 * s2) + s2 * (s1 * t2 - t1 * s2)) / det;
  const C = (s0 * (s2 * t2 - t1 * s3) - s1 * (s1 * t2 - t1 * s2) + t0 * (s1 * s3 - s2 * s2)) / det;
  let c = 0;
  for (const p of pts) { const x = (p.s - sth) * Math.pow(p.d, 1 / nu), r = p.y - (A + B * x + C * x * x); c += p.w * r * r; }
  if (out) { out.A = A; out.B = B; out.C = C; }
  return c;
}

// Nelder–Mead in (σ_th, ν), ν kept inside [0.4, 6]
function minimise(pts, s0, nu0, ds) {
  const f = (v) => (v[1] < 0.4 || v[1] > 6 ? Infinity : chi2(pts, v[0], v[1]));
  let S = [[s0, nu0], [s0 + ds, nu0], [s0, nu0 + 0.3]].map((v) => ({ v, f: f(v) }));
  for (let it = 0; it < 240; it++) {
    S.sort((a, b) => a.f - b.f);
    if (Math.abs(S[2].f - S[0].f) < 1e-10 * (1 + Math.abs(S[0].f)) && Math.abs(S[2].v[0] - S[0].v[0]) < 1e-8) break;
    const c = [(S[0].v[0] + S[1].v[0]) / 2, (S[0].v[1] + S[1].v[1]) / 2], at = (k) => [c[0] + k * (c[0] - S[2].v[0]), c[1] + k * (c[1] - S[2].v[1])];
    const r = at(1), fr = f(r);
    if (fr < S[0].f) { const e = at(2), fe = f(e); S[2] = fe < fr ? { v: e, f: fe } : { v: r, f: fr }; }
    else if (fr < S[1].f) S[2] = { v: r, f: fr };
    else {
      const k = at(fr < S[2].f ? 0.5 : -0.5), fk = f(k);
      if (fk < Math.min(fr, S[2].f)) S[2] = { v: k, f: fk };
      else for (const j of [1, 2]) { const v = [(S[0].v[0] + S[j].v[0]) / 2, (S[0].v[1] + S[j].v[1]) / 2]; S[j] = { v, f: f(v) }; }
    }
  }
  S.sort((a, b) => a.f - b.f);
  return { sth: S[0].v[0], nu: S[0].v[1], chi2: S[0].f };
}

const point = (r, k = r.k) => { const p = (k + 0.5) / (r.n + 1); return { d: r.d, s: r.s, y: k / r.n, w: r.n / (p * (1 - p)) }; };
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Returns null when the table does not bracket a crossing, else
// { sth, err, nu, chi2, dof, points, dmin, lo, hi } (lo, hi: the noise window fitted).
export function fitThreshold(rows, { boot = 200, seed = 20261209, width = 1.5 } = {}) {
  const ds = [...new Set(rows.map((r) => r.d))].sort((a, b) => a - b), ss = [...new Set(rows.map((r) => r.s))].sort((a, b) => a - b);
  if (ds.length < 3 || ss.length < 4) return null;
  const from5 = ds.filter((d) => d >= 5), dmin = from5.length >= 3 ? from5[0] : ds[0];   // d = 3 bends the crossing
  const step = (ss[ss.length - 1] - ss[0]) / (ss.length - 1);
  const use = rows.filter((r) => r.d >= dmin);
  // start: where the largest and the smallest fitted distance swap order
  const rate = (d, s) => { const r = use.find((q) => q.d === d && q.s === s); return r ? r.k / r.n : NaN; };
  const big = ds[ds.length - 1];
  let cross = null;
  for (let i = 0; i + 1 < ss.length; i++) {
    const a = rate(big, ss[i]) - rate(dmin, ss[i]), b = rate(big, ss[i + 1]) - rate(dmin, ss[i + 1]);
    if (a <= 0 && b > 0 && cross === null) cross = ss[i] + (step * -a) / (b - a || 1);
  }
  if (cross === null) return null;
  // near the crossing only, and not where a large code has saturated at one half
  const windowed = (c) => use.filter((r) => Math.abs(r.s - c) <= width * step + 1e-9 && r.k / r.n <= 0.4);
  let sel = windowed(cross), fit = minimise(sel.map((r) => point(r)), cross, 1.5, step / 4);
  sel = windowed(fit.sth);
  fit = minimise(sel.map((r) => point(r)), fit.sth, fit.nu, step / 4);
  if (!(fit.sth > ss[0] && fit.sth < ss[ss.length - 1]) || sel.length < 8) return null;
  // statistical spread: refit tables redrawn from the counts
  const u = rng(seed), gauss = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  const draws = [];
  for (let b = 0; b < boot; b++) {
    const pts = sel.map((r) => { const p = r.k / r.n; return point(r, Math.min(r.n, Math.max(0, Math.round(r.k + gauss() * Math.sqrt(r.n * p * (1 - p)))))); });
    draws.push(minimise(pts, fit.sth, fit.nu, step / 4).sth);
  }
  const mean = boot ? draws.reduce((a, v) => a + v, 0) / boot : fit.sth, err = !boot ? 0 : Math.sqrt(draws.reduce((a, v) => a + (v - mean) ** 2, 0) / Math.max(1, boot - 1));
  return { sth: fit.sth, err, nu: fit.nu, chi2: fit.chi2, dof: sel.length - 5, points: sel.length, dmin, lo: Math.min(...sel.map((r) => r.s)), hi: Math.max(...sel.map((r) => r.s)) };
}

// "0.4012 ± 0.0008" with the error to one significant digit
export function showThreshold(f) {
  const dec = Math.min(5, Math.max(3, 1 - Math.floor(Math.log10(Math.max(f.err, 1e-6)))));
  return `${f.sth.toFixed(dec)} ± ${f.err.toFixed(dec)}`;
}

// One threshold with its checks, from a table of thresholds.json:
// the fit over all distances, and the same fit without the smallest ones (how far the answer
// still moves with code size, which the statistical error does not cover).
export function estimate(table) {
  const rows = table.rows.map((r) => ({ d: r.d, s: r.s, k: r.fx + r.fz, n: 2 * table.shots }));
  const ds = [...new Set(rows.map((r) => r.d))].sort((a, b) => a - b);
  const fit = fitThreshold(rows, { width: 2.5 });
  if (!fit) return null;
  const drop = ds.slice(0, ds.length >= 7 ? 2 : 1), alt = fitThreshold(rows.filter((r) => !drop.includes(r.d)), { width: 2.5, boot: 0 });
  return { ...fit, model: table.model, decoder: table.decoder, trials: 2 * table.shots, ds, drop, alt: alt ? alt.sth : null };
}
export const thresholds = (doc) => Object.fromEntries(doc.tables.map((t) => [t.model + '|' + t.decoder, estimate(t)]).filter(([, e]) => e));

// The sentence shown with a threshold.
export function thresholdNote(e, symbol = 'σ') {
  const dec = Math.min(5, Math.max(3, 1 - Math.floor(Math.log10(Math.max(e.err, 1e-6))))), trim = (v) => String(+v.toFixed(5));
  const rough = e.chi2 / e.dof > 2;
  return `<b>Threshold: ${symbol} = ${showThreshold(e)}</b> (statistical error). Finite-size scaling fit to a finer native table: d = ${e.ds[0]} to ${e.ds[e.ds.length - 1]}, ${symbol} from ${trim(e.lo)} to ${trim(e.hi)}, ${e.trials.toLocaleString()} trials per point, χ²/dof = ${e.chi2.toFixed(1)}/${e.dof}.`
    + (e.alt === null ? '' : ` Without d = ${e.drop.join(' and ')} the fit gives ${e.alt.toFixed(dec)}${rough ? '; the crossing still moves with code size, so read the last digits with care' : ''}.`);
}

