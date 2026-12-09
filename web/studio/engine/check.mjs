// Checks the WebAssembly engine against native builds. Run from web/studio/engine:
//   node check.mjs <native build of lidmas_wasm.cpp> <lidmas_gkp binary>
//   1. same flips, syndromes, corrections, outcomes and counts as a native build of lidmas_wasm.cpp
//   2. same failure counts as the native lidmas_gkp engine
// (That the shot detail agrees with the lattice the Studio draws is tested in tests/engine.test.ts.)
import { readFileSync, mkdtempSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import createEngine from '../public/engine/lidmas_engine.js';

const E = await createEngine();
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

// 1. against the native build of the same file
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
  console.log(`1. ${same}/4 settings match the native build of lidmas_wasm.cpp (same flips, syndromes, corrections, outcomes and counts)`);
}

// 2. against the native engine binary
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
  console.log(`2. ${same}/${n} runs give the same failure counts as the native lidmas_gkp engine`);
}
console.log(bad ? `${bad} check(s) FAILED` : 'all checks passed');
process.exit(bad ? 1 : 0);
