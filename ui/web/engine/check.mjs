// Checks the WebAssembly engine. Run from ui/web/engine:  node check.mjs [native_binary] [lidmas_gkp_binary]
//   1. shot detail is self-consistent with the lattice layout the UI draws (data/shots.json)
//   2. (optional) bit-for-bit equal to a native build of lidmas_wasm.cpp
//   3. (optional) failure counts equal the native lidmas_gkp engine's
import { readFileSync, mkdtempSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import createEngine from './lidmas_engine.js';

const E = await createEngine();
const DOC = JSON.parse(readFileSync(new URL('../data/shots.json', import.meta.url)));
const [native, gkp] = process.argv.slice(2);
let bad = 0;
const fail = (msg) => { bad++; console.log('FAIL', msg); };

function shot(d, sigma, seed) {
  const n = E._lg_modes(d), m = E._lg_checks(d), len = 5 * n + m + 2;
  const p = E._lg_shot(d, sigma, seed) >> 3;
  return { n, m, raw: Array.from(E.HEAPF64.subarray(p, p + 2 * len)), len };
}
const stats = (d, sigma, seed, blocks, analog) => {
  const p = E._lg_stats(d, sigma, seed, 0, blocks, analog) >> 3;
  return [E.HEAPF64[p], E.HEAPF64[p + 1]];
};

// 1. consistency with the UI layout
let shots = 0;
for (const d of [3, 5, 7]) {
  const L = DOC.codes[d];
  const sectors = [[L.z_checks, L.z_logical ?? L.logical_z], [L.x_checks, L.x_logical ?? L.logical_x]];
  for (const sigma of [0.3, 0.5, 0.6]) for (let seed = 1; seed <= 200; seed++) {
    const { n, m, raw, len } = shot(d, sigma, seed);
    shots++;
    for (let s = 0; s < 2; s++) {
      const o = raw.slice(s * len, (s + 1) * len), checks = sectors[s][0];
      const k = o.slice(0, n), hard = o.slice(3 * n, 4 * n), analog = o.slice(4 * n, 5 * n), syn = o.slice(5 * n, 5 * n + m);
      const flip = k.map((v) => Math.abs(v) % 2);
      checks.forEach((c, i) => {
        const par = (a) => c.support.reduce((t, q) => t ^ a[q], 0);
        if (par(flip) !== syn[i]) fail(`syndrome d=${d} seed=${seed} sector=${s} check=${i}`);
        if (par(hard) !== syn[i] || par(analog) !== syn[i]) fail(`correction does not clear check d=${d} seed=${seed} sector=${s} check=${i}`);
      });
    }
  }
}
console.log(`1. ${shots} shots: syndromes match the UI layout and every correction clears every check`);

// 2. against the native build of the same file
if (native) {
  let same = 0;
  for (const [d, sigma, seed] of [[3, 0.4, 11], [5, 0.5, 12], [7, 0.55, 13], [7, 0.6, 99]]) {
    const out = execFileSync(native, [d, sigma, seed].map(String)).toString().trim().split('\n');
    const nat = JSON.parse(out[0]), { raw } = shot(d, sigma, seed);
    // Flips, syndromes, corrections and outcomes must be equal; residuals and flip probabilities may
    // differ in the last digits (the native compiler fuses multiply-adds, WebAssembly does not).
    const eq = nat.length === raw.length && nat.every((v, i) => (Number.isInteger(v) ? v === raw[i] : Math.abs(v - raw[i]) <= 1e-9 * Math.max(1e-6, Math.abs(v))));
    const h = stats(d, sigma, seed, 10, 0).join(' '), a = stats(d, sigma, seed, 10, 1).join(' ');
    if (!eq) fail(`shot differs from native d=${d}`);
    if (h !== out[1] || a !== out[2]) fail(`counts differ from native d=${d}: wasm ${h} | ${a}, native ${out[1]} | ${out[2]}`);
    else same++;
    console.log(`   d=${d} σ=${sigma}: 10240 shots/sector, failures x z: hard ${h}, analog ${a}`);
  }
  console.log(`2. ${same}/4 settings match the native build of lidmas_wasm.cpp (same flips, syndromes, corrections, outcomes and counts)`);
}

// 3. against the native engine binary
if (gkp) {
  const dir = mkdtempSync(join(tmpdir(), 'lg-'));
  let same = 0, n = 0;
  for (const [d, sigma] of [[3, 0.4], [5, 0.5], [7, 0.55]]) for (const dec of ['hard', 'analog']) {
    const out = join(dir, `o_${d}_${dec}.csv`);
    execFileSync(gkp, [`--d=${d}`, `--sigma=${sigma}`, '--shots=10240', `--decoder=${dec}`, '--seed=20261209', `--out=${out}`], { stdio: 'pipe' });
    const rows = readFileSync(out, 'utf8').trim().split('\n'), head = rows[0].split(','), row = rows[1].split(',');
    const ref = [row[head.indexOf('fail_x')], row[head.indexOf('fail_z')]].join(' ');
    const mine = stats(d, sigma, 20261209, 10, dec === 'analog' ? 1 : 0).join(' ');
    n++;
    if (ref === mine) same++; else fail(`lidmas_gkp d=${d} ${dec}: engine ${ref}, wasm ${mine}`);
  }
  console.log(`3. ${same}/${n} runs give the same failure counts as the native lidmas_gkp engine`);
}
console.log(bad ? `${bad} check(s) FAILED` : 'all checks passed');
process.exit(bad ? 1 : 0);
