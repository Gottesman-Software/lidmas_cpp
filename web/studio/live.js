// Bridge to the LiDMaS+ engine compiled to WebAssembly (engine/lidmas_engine.js, built by
// engine/build.sh from engine/lidmas_wasm.cpp).

// The page's own version tag (set at deploy time) is passed on to the engine files, so a browser
// never pairs this script with an older engine.
const V = new URL(import.meta.url).search;

export async function loadEngine() {
  const { default: create } = await import('./engine/lidmas_engine.js' + V);
  return create({ locateFile: (f) => new URL('./engine/' + f + V, import.meta.url).href });
}

// The engine's shot record (two sectors) as the app plays it.
function readShot(E, d, ptr) {
  const n = E._lg_modes(d), m = E._lg_checks(d), len = 5 * n + m + 2, base = ptr >> 3;
  const sector = (s) => {
    const o = Array.from(E.HEAPF64.subarray(base + s * len, base + (s + 1) * len));
    return {
      k: o.slice(0, n), res: o.slice(n, 2 * n), p: o.slice(2 * n, 3 * n),
      hard: o.slice(3 * n, 4 * n), analog: o.slice(4 * n, 5 * n), syn: o.slice(5 * n, 5 * n + m),
      fail_hard: o[5 * n + m], fail_analog: o[5 * n + m + 1],
    };
  };
  return { x: sector(0), z: sector(1) };
}

// One freshly sampled shot.
export function liveShot(E, d, sigma, seed) {
  const { x, z } = readShot(E, d, E._lg_shot(d, sigma, seed));
  const differs = (x.fail_hard || z.fail_hard) !== (x.fail_analog || z.fail_analog);
  return { seed, live: true, picked: false, differs, x, z };
}

// An error pattern drawn by the user (one 0/1 per data mode and sector), decoded by exact matching
// with uniform weights. A drawn pattern has no measured shifts, so there is no analog information.
export function decodeDrawn(E, d, xFlips, zFlips) {
  const n = E._lg_modes(d), p = E._lg_in(d) >> 3;
  E.HEAPF64.set(xFlips, p);
  E.HEAPF64.set(zFlips, p + n);
  return { seed: 'drawn', drawn: true, live: false, differs: false, ...readShot(E, d, E._lg_decode(d)) };
}

export const ALGOS = [['mwpm', 'MWPM (exact matching)'], ['uf', 'Union-find'], ['bp', 'Belief propagation'], ['bpm', 'BP + matching']];
const MODEL = { code_capacity: 0, phenomenological: 1, circuit_level: 2 };

// One block of shots of any noise model and algorithm, run by the native engine functions.
// Shots per sector in a block: 1024 (code capacity), 4096 (phenomenological), 256 (circuit level).
export function runBlock(E, { model, d, a, b = 0, rounds = 0, seed, block, analog, algo = 'mwpm' }) {
  const p = E._lg_run(MODEL[model], d, a, b, rounds, seed, block, analog ? 1 : 0, ALGOS.findIndex(([k]) => k === algo)) >> 3;
  const [fx, fz, nonconv, shots] = E.HEAPF64.subarray(p, p + 4);
  return { fx, fz, nonconv, shots };
}

// One block of 1024 code-capacity shots per sector (2048 trials) with each decoder, on the same samples.
export function liveTrials(E, d, sigma, seed, block, algo = 'mwpm') {
  const count = (analog) => { const r = runBlock(E, { model: 'code_capacity', d, a: sigma, seed, block, analog, algo }); return r.fx + r.fz; };
  return { hard: count(false), analog: count(true), trials: 2048 };
}

// One phenomenological shot with its whole history (see lg_phenom_shot in engine/lidmas_wasm.cpp).
// Per sector: flip[l][q], meas[l][c], det[l][c], cdat[l][q] (matched data edges), cmeas[l][c]
// (matched time edges between rounds l and l + 1), fail.
export function phenomShot(E, d, sigma, sigmaMeas, rounds, seed) {
  const n = E._lg_modes(d), m = E._lg_checks(d), R = rounds > 0 ? rounds : d, L = R + 1;
  const len = 2 * L * n + 2 * R * m + L * m + 1;
  const base = E._lg_phenom_shot(d, sigma, sigmaMeas, R, seed) >> 3;
  const sector = (s) => {
    const o = E.HEAPF64.subarray(base + s * len, base + (s + 1) * len);
    let at = 0;
    const take = (rows, w) => { const out = []; for (let r = 0; r < rows; r++) { out.push(Array.from(o.subarray(at, at + w))); at += w; } return out; };
    const flip = take(L, n), meas = take(R, m), det = take(L, m), cdat = take(L, n), cmeas = take(R, m);
    return { flip, meas, det, cdat, cmeas, fail: o[len - 1] };
  };
  return { d, sigma, sigmaMeas, rounds: R, layers: L, seed, x: sector(0), z: sector(1) };
}

// The other decoders on one code-capacity shot (see lg_compare in engine/lidmas_wasm.cpp).
// Returns { x: { corr, fail, nonconv }, z: ... } for one algorithm. `sigma` is the noise level of
// the shot; with hard weights it sets the uniform prior of belief propagation, as in the engine.
export function compareDecoder(E, d, shot, algo, analog, sigma) {
  const n = E._lg_modes(d), p = E._lg_in4(d) >> 3;
  for (const [i, s] of ['x', 'z'].entries()) {
    E.HEAPF64.set(shot[s].k.map((k) => Math.abs(k) % 2), p + i * n);
    E.HEAPF64.set(shot[s].p, p + (2 + i) * n);
  }
  const base = E._lg_compare(d, ALGOS.findIndex(([k]) => k === algo), analog ? 1 : 0, sigma) >> 3;
  const sector = (i) => { const o = Array.from(E.HEAPF64.subarray(base + i * (n + 2), base + (i + 1) * (n + 2))); return { corr: o.slice(0, n), fail: o[n], nonconv: o[n + 1] }; };
  return { x: sector(0), z: sector(1) };
}

