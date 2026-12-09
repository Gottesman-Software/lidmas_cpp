// Checks the lattice the page draws (../layout.js) against the engine: for every distance, the
// syndrome and the logical outcome recomputed from the drawn lattice must equal the engine's.
// Usage: node check_layout.mjs
import createEngine from './lidmas_engine.js';
import { liveShot } from '../live.js';
import { DISTANCES, planarLayout } from '../layout.js';

const E = await createEngine();
const odd = (k) => Math.abs(k) % 2;
let shots = 0;
for (const d of DISTANCES) {
  const L = planarLayout(d), checks = { x: L.z_checks, z: L.x_checks };
  // sector x is tested against the top row of horizontal modes, sector z against the left column
  const logical = { x: Array.from({ length: d }, (_, j) => j), z: Array.from({ length: d }, (_, y) => y * d) };
  for (let seed = 1; seed <= (d > 13 ? 6 : 20); seed++) {
    const shot = liveShot(E, d, 0.5, seed);
    for (const s of ['x', 'z']) {
      const flips = shot[s].k.map(odd);
      checks[s].forEach((c, n) => {
        if (c.support.reduce((p, q) => p ^ flips[q], 0) !== shot[s].syn[n]) throw new Error(`d=${d} seed=${seed} ${s}: syndrome ${n} differs`);
      });
      for (const dec of ['hard', 'analog']) {
        const left = flips.map((f, i) => f ^ shot[s][dec][i]);
        checks[s].forEach((c, n) => { if (c.support.reduce((p, q) => p ^ left[q], 0)) throw new Error(`d=${d} seed=${seed} ${s} ${dec}: check ${n} not cleared`); });
        if (logical[s].reduce((p, q) => p ^ left[q], 0) !== shot[s]['fail_' + dec]) throw new Error(`d=${d} seed=${seed} ${s} ${dec}: outcome differs`);
      }
    }
    shots++;
  }
}

// Phenomenological shots: the history the rounds view draws must be consistent on the drawn lattice.
// Detection events must follow from the flips and the flipped outcomes, the matching must explain
// every detection event, and the outcome must be the parity of error plus correction on the logical.
const { phenomShot } = await import('../live.js');
let pshots = 0;
for (const d of [3, 5, 7, 9, 21]) {
  const L = planarLayout(d), checks = { x: L.z_checks, z: L.x_checks };
  const logical = { x: Array.from({ length: d }, (_, j) => j), z: Array.from({ length: d }, (_, y) => y * d) };
  for (let seed = 1; seed <= 15; seed++) {
    const sh = phenomShot(E, d, 0.42, 0.42, 0, seed);
    for (const s of ['x', 'z']) {
      const S = sh[s], m = checks[s].length;
      for (let l = 0; l < sh.layers; l++) checks[s].forEach((c, k) => {
        const fromErr = c.support.reduce((p, q) => p ^ S.flip[l][q], 0) ^ (l < sh.rounds ? S.meas[l][k] : 0) ^ (l > 0 ? S.meas[l - 1][k] : 0);
        if (fromErr !== S.det[l][k]) throw new Error(`phenom d=${d} seed=${seed} ${s}: detection event (${l}, ${k}) differs`);
        const fromCorr = c.support.reduce((p, q) => p ^ S.cdat[l][q], 0) ^ (l < sh.rounds ? S.cmeas[l][k] : 0) ^ (l > 0 ? S.cmeas[l - 1][k] : 0);
        if (fromCorr !== S.det[l][k]) throw new Error(`phenom d=${d} seed=${seed} ${s}: matching does not explain event (${l}, ${k})`);
      });
      let par = 0;
      for (let l = 0; l < sh.layers; l++) for (const q of logical[s]) par ^= S.flip[l][q] ^ S.cdat[l][q];
      if (par !== S.fail) throw new Error(`phenom d=${d} seed=${seed} ${s}: outcome differs`);
      if (m !== S.det[0].length) throw new Error('check count differs');
    }
    pshots++;
  }
}
// What is left after the correction (../chains.js): it must be closed (no detector meets an odd
// number of leftover edges), and the number of pieces that cross the code must have the parity of
// the engine's verdict.
const { leftover } = await import('../chains.js');
let sectors = 0;
for (const d of [3, 5, 7, 9, 13, 21]) for (let seed = 1; seed <= (d > 9 ? 5 : 30); seed++) {
  const lay = planarLayout(d), sh = phenomShot(E, d, 0.42, 0.42, 0, seed);
  for (const s of ['x', 'z']) {
    const r = leftover(lay, sh, s), checks = s === 'x' ? lay.z_checks : lay.x_checks, m = checks.length, deg = new Uint8Array(sh.layers * m);
    checks.forEach((c, k) => c.support.forEach((q) => { for (let l = 0; l < sh.layers; l++) if (r.dat[l][q]) deg[l * m + k] ^= 1; }));
    for (let l = 0; l < sh.rounds; l++) for (let k = 0; k < m; k++) if (r.meas[l][k]) { deg[l * m + k] ^= 1; deg[(l + 1) * m + k] ^= 1; }
    if (deg.some((v) => v) || r.logical % 2 !== sh[s].fail) throw new Error(`leftover d=${d} seed=${seed} ${s}`);
    sectors++;
  }
}
console.log(`leftover pieces agree with the engine: ${sectors} sectors, d = 3 to 21`);

// The decoder comparison: a correction must explain the fired checks (unless belief propagation
// alone did not converge), and its verdict must be the parity of error plus correction on the logical.
const { compareDecoder, ALGOS } = await import('../live.js');
let compared = 0;
for (const d of [3, 5, 9, 13]) for (let seed = 1; seed <= 10; seed++) {
  const lay = planarLayout(d), sh = liveShot(E, d, 0.5, seed);
  for (const analog of [false, true]) for (const [algo] of ALGOS) {
    const r = compareDecoder(E, d, sh, algo, analog, 0.5);
    for (const s of ['x', 'z']) {
      const checks = s === 'x' ? lay.z_checks : lay.x_checks, flips = sh[s].k.map(odd), rest = flips.map((f, q) => f ^ r[s].corr[q]);
      const open = checks.some((c) => c.support.reduce((a, q) => a ^ rest[q], 0));
      const logical = lay.data.reduce((a, _, q) => a ^ ((s === 'x' ? q < d : q < d * d && q % d === 0) ? rest[q] : 0), 0);
      if ((open && !(algo === 'bp' && r[s].nonconv)) || logical !== r[s].fail) throw new Error(`comparison d=${d} seed=${seed} ${algo} ${analog ? 'analog' : 'hard'} ${s}`);
      compared++;
    }
  }
}
console.log(`decoder comparison is consistent on the lattice: ${compared} corrections, four algorithms`);

// The threshold fits (../threshold.js on ../data/thresholds.json) must land inside their tables
// and on the values the thesis states to two decimals.
const { thresholds } = await import('../threshold.js');
const { readFileSync } = await import('node:fs');
const thr = thresholds(JSON.parse(readFileSync(new URL('../data/thresholds.json', import.meta.url), 'utf8')));
for (const [key, want] of [['code_capacity|hard', 0.54], ['code_capacity|analog', 0.60], ['phenomenological|hard', 0.41]]) {
  const e = thr[key];
  if (!e || Math.abs(e.sth - want) > 0.005 || !(e.err > 0 && e.err < 0.002) || e.chi2 / e.dof > 2) throw new Error(`threshold ${key}`);
}
for (const key of ['circuit_level|hard', 'circuit_level|analog']) if (!thr[key] || !(thr[key].sth > thr[key].lo && thr[key].sth < thr[key].hi)) throw new Error(`threshold ${key}`);
console.log('thresholds: ' + Object.entries(thr).map(([k, e]) => `${k.replace('|', ' ')} ${e.sth.toFixed(4)}`).join(', '));
console.log(`rounds view agrees with the engine: ${pshots} phenomenological shots, d = 3 to 21`);
console.log(`lattice agrees with the engine: ${shots} shots, d = ${DISTANCES[0]} to ${DISTANCES[DISTANCES.length - 1]}`);
