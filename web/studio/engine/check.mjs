// Checks the WebAssembly engine against native builds. Run from web/studio/engine:
//   node check.mjs <native build of lidmas_wasm.cpp> <lidmas_gkp binary>
//   1. same flips, syndromes, corrections, outcomes and counts as a native build of lidmas_wasm.cpp
//   2. same failure counts as the native lidmas_gkp engine
// (That the shot detail agrees with the lattice the Studio draws is tested in tests/engine.test.ts.)
import { readFileSync, mkdtempSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import createEngine from './lidmas_engine.js';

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

// 3. the other noise models and decoding algorithms, against the native engine binary
if (gkp) {
  const dir = mkdtempSync(join(tmpdir(), 'lg-'));
  const ALGO = { mwpm: 0, uf: 1, bp: 2, bpm: 3 };
  const run = (model, d, a, b, rounds, seed, blocks, analog, algo) => {
    let fx = 0, fz = 0, shots = 0;
    for (let k = 0; k < blocks; k++) {
      const p = E._lg_run(model, d, a, b, rounds, seed, k, analog, ALGO[algo]) >> 3;
      fx += E.HEAPF64[p]; fz += E.HEAPF64[p + 1]; shots += E.HEAPF64[p + 3];
    }
    return { counts: `${fx} ${fz}`, shots };
  };
  const cases = [
    ['code capacity, union-find, hard', [0, 5, 0.5, 0, 0, 7, 4, 0, 'uf'], ['--d=5', '--sigma=0.5', '--decoder=hard', '--algo=uf']],
    ['code capacity, union-find, analog', [0, 5, 0.5, 0, 0, 7, 4, 1, 'uf'], ['--d=5', '--sigma=0.5', '--decoder=analog', '--algo=uf']],
    ['code capacity, BP, analog', [0, 5, 0.45, 0, 0, 7, 4, 1, 'bp'], ['--d=5', '--sigma=0.45', '--decoder=analog', '--algo=bp']],
    ['code capacity, BP + matching, hard', [0, 7, 0.5, 0, 0, 7, 4, 0, 'bpm'], ['--d=7', '--sigma=0.5', '--decoder=hard', '--algo=bpm']],
    ['phenomenological, d = 3', [1, 3, 0.42, 0.42, 0, 5, 2, 0, 'mwpm'], ['--noise=phenomenological', '--d=3', '--sigma=0.42']],
    ['phenomenological, d = 5, σ_meas, 3 rounds', [1, 5, 0.4, 0.3, 3, 5, 2, 0, 'mwpm'], ['--noise=phenomenological', '--d=5', '--sigma=0.4', '--sigma-meas=0.3', '--rounds=3']],
    ['phenomenological, d = 5, union-find', [1, 5, 0.4, 0.4, 0, 5, 1, 0, 'uf'], ['--noise=phenomenological', '--d=5', '--sigma=0.4', '--algo=uf']],
    ['circuit level, d = 3, analog', [2, 3, 0.15, 0.15, 0, 9, 4, 1, 'mwpm'], ['--noise=circuit_level', '--d=3', '--sigma-gkp=0.15', '--sigma=0.15', '--decoder=analog']],
    ['circuit level, d = 5, hard', [2, 5, 0.14, 0.1, 0, 9, 2, 0, 'mwpm'], ['--noise=circuit_level', '--d=5', '--sigma-gkp=0.14', '--sigma=0.1', '--decoder=hard']],
    ['circuit level, d = 3, analog, union-find', [2, 3, 0.16, 0, 0, 9, 4, 1, 'uf'], ['--noise=circuit_level', '--d=3', '--sigma-gkp=0.16', '--sigma=0', '--decoder=analog', '--algo=uf']],
  ];
  let same = 0;
  cases.forEach(([name, args, flags], i) => {
    const mine = run(...args), out = join(dir, `m_${i}.csv`);
    execFileSync(gkp, [...flags, `--shots=${mine.shots}`, `--seed=${args[5]}`, `--out=${out}`], { stdio: 'pipe' });
    const rows = readFileSync(out, 'utf8').trim().split('\n'), head = rows[0].split(','), row = rows[1].split(',');
    const ref = [row[head.indexOf('fail_x')], row[head.indexOf('fail_z')]].join(' ');
    if (ref === mine.counts) same++; else fail(`${name}: engine ${ref}, wasm ${mine.counts}`);
    console.log(`   ${name}: ${mine.shots} shots/sector, failures x z: ${mine.counts}`);
  });
  console.log(`3. ${same}/${cases.length} runs of the other noise models and algorithms match the native lidmas_gkp engine`);
}

// 4. single phenomenological shots (the rounds view), against the native engine with --shots=1
if (gkp) {
  const { phenomShot } = await import('../live.js');
  const dir = mkdtempSync(join(tmpdir(), 'lg-'));
  let same = 0, n = 0;
  for (const [d, sigma, sm, rounds] of [[3, 0.42, 0.42, 0], [3, 0.5, 0.5, 0], [5, 0.42, 0.42, 0], [5, 0.44, 0.3, 3], [7, 0.42, 0.42, 0], [9, 0.44, 0.44, 0], [13, 0.42, 0.42, 0]]) for (let seed = 1; seed <= 40; seed++) {
    const out = join(dir, `s_${d}_${seed}.csv`);
    execFileSync(gkp, ['--noise=phenomenological', `--d=${d}`, `--sigma=${sigma}`, `--sigma-meas=${sm}`, ...(rounds ? [`--rounds=${rounds}`] : []), '--shots=1', `--seed=${seed}`, `--out=${out}`], { stdio: 'pipe' });
    const rows = readFileSync(out, 'utf8').trim().split('\n'), head = rows[0].split(','), row = rows[1].split(',');
    const ref = [row[head.indexOf('fail_x')], row[head.indexOf('fail_z')]].join(' ');
    const sh = phenomShot(E, d, sigma, sm, rounds, seed), mine = `${sh.x.fail} ${sh.z.fail}`;
    n++;
    if (ref === mine) same++; else fail(`phenomenological shot d=${d} seed=${seed}: engine ${ref}, wasm ${mine}`);
  }
  console.log(`4. ${same}/${n} single phenomenological shots have the native engine's outcome`);
}

// 5. the reference tables of the other noise models (../data/rates_models.json, native runs):
//    a sample of their points must be reproduced by this engine, block by block.
{
  const refs = JSON.parse(readFileSync(new URL('../data/rates_models.json', import.meta.url), 'utf8'));
  const sum = (model, r, blocks, analog) => {
    let fx = 0, fz = 0;
    for (let k = 0; k < blocks; k++) { const p = E._lg_run(model, r.d, r.s, r.s, 0, refs.seed, k, analog, 0) >> 3; fx += E.HEAPF64[p]; fz += E.HEAPF64[p + 1]; }
    return `${fx} ${fz}`;
  };
  let same = 0, n = 0;
  const pick = (rows) => rows.filter((r, i) => r.d <= 7 && i % 3 === 0);
  for (const r of pick(refs.phenomenological.rows)) { n++; if (sum(1, r, refs.phenomenological.shots / 4096, 0) === `${r.fx} ${r.fz}`) same++; else fail(`reference table: phenomenological d=${r.d} sigma=${r.s}`); }
  for (const r of pick(refs.circuit_level.rows)) { n++; if (sum(2, r, refs.circuit_level.shots / 256, r.decoder === 'analog' ? 1 : 0) === `${r.fx} ${r.fz}`) same++; else fail(`reference table: circuit level d=${r.d} sigma_gkp=${r.s} ${r.decoder}`); }
  console.log(`5. ${same}/${n} sampled points of the reference tables are reproduced by this engine`);
}
// 6. the decoder comparison (lg_compare): each algorithm's verdict on one shot must be the native
//    engine's for a run of that one shot, and exact matching must return the shot's own correction.
if (gkp) {
  const { liveShot, compareDecoder, ALGOS } = await import('../live.js');
  const dir = mkdtempSync(join(tmpdir(), 'lg-'));
  let same = 0, n = 0;
  for (const d of [3, 5, 7, 9]) for (let seed = 1; seed <= 12; seed++) {
    const sh = liveShot(E, d, 0.5, seed);
    for (const dec of ['hard', 'analog']) for (const [algo] of ALGOS) {
      const out = join(dir, `c_${d}_${seed}_${dec}_${algo}.csv`);
      execFileSync(gkp, [`--d=${d}`, '--sigma=0.5', `--decoder=${dec}`, `--algo=${algo}`, '--shots=1', `--seed=${seed}`, `--out=${out}`], { stdio: 'pipe' });
      const rows = readFileSync(out, 'utf8').trim().split('\n'), head = rows[0].split(','), row = rows[1].split(',');
      const ref = [row[head.indexOf('fail_x')], row[head.indexOf('fail_z')]].join(' ');
      const r = compareDecoder(E, d, sh, algo, dec === 'analog', 0.5), mine = `${r.x.fail} ${r.z.fail}`;
      n++;
      const own = algo !== 'mwpm' || ['x', 'z'].every((s) => r[s].corr.every((v, i) => v === sh[s][dec][i]));
      if (ref === mine && own) same++; else fail(`decoder comparison d=${d} seed=${seed} ${dec} ${algo}: engine ${ref}, wasm ${mine}${own ? '' : ', correction differs from the shot'}`);
    }
  }
  console.log(`6. ${same}/${n} decoder-comparison verdicts equal the native engine's`);
}

// 7. the threshold tables (../data/thresholds.json, native runs): a sample is reproduced here.
{
  const doc = JSON.parse(readFileSync(new URL('../data/thresholds.json', import.meta.url), 'utf8'));
  let same = 0, n = 0;
  for (const t of doc.tables) {
    const small = Math.min(...t.rows.map((r) => r.d)), analog = t.decoder === 'analog' ? 1 : 0;
    for (const r of t.rows.filter((q) => q.d === small).filter((_, i) => i % 4 === 0)) {
      let got;
      if (t.model === 'code_capacity') got = stats(r.d, r.s, doc.seed, t.shots / 1024, analog).join(' ');
      else {
        const model = t.model === 'phenomenological' ? 1 : 2, blocks = t.shots / (model === 1 ? 4096 : 256);
        let fx = 0, fz = 0;
        for (let k = 0; k < blocks; k++) { const p = E._lg_run(model, r.d, r.s, r.s, 0, doc.seed, k, analog, 0) >> 3; fx += E.HEAPF64[p]; fz += E.HEAPF64[p + 1]; }
        got = `${fx} ${fz}`;
      }
      n++;
      if (got === `${r.fx} ${r.fz}`) same++; else fail(`threshold table: ${t.model} ${t.decoder} d=${r.d} s=${r.s}: table ${r.fx} ${r.fz}, wasm ${got}`);
    }
  }
  console.log(`7. ${same}/${n} sampled points of the threshold tables are reproduced by this engine`);
}
console.log(bad ? `${bad} check(s) FAILED` : 'all checks passed');
process.exit(bad ? 1 : 0);
