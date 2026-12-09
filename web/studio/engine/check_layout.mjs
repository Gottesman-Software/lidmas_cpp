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
console.log(`rounds view agrees with the engine: ${pshots} phenomenological shots, d = 3 to 21`);
console.log(`lattice agrees with the engine: ${shots} shots, d = ${DISTANCES[0]} to ${DISTANCES[DISTANCES.length - 1]}`);
