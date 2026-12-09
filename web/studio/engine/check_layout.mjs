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
console.log(`lattice agrees with the engine: ${shots} shots, d = ${DISTANCES[0]} to ${DISTANCES[DISTANCES.length - 1]}`);
