// Writes src/data/rates.json and src/data/examples.json with the WebAssembly engine itself
// (whose failure counts equal the native lidmas_gkp engine's; see engine/check.mjs).
//   npm run data
import { writeFileSync } from "node:fs";
import createEngine from "../public/engine/lidmas_engine.js";

const E = await createEngine();
const DISTANCES = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21];
const SIGMAS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6];
const SEED = 20261209, BLOCKS = 10;

const stats = (d, sigma, analog) => {
  const p = E._lg_stats(d, sigma, SEED, 0, BLOCKS, analog) >> 3;
  return E.HEAPF64[p] + E.HEAPF64[p + 1];
};
const rows = [];
for (const d of DISTANCES) for (const sigma of SIGMAS) {
  const t0 = performance.now();
  rows.push({ d, sigma, hard: stats(d, sigma, 0), analog: stats(d, sigma, 1) });
  console.error(`d=${d} sigma=${sigma} ${JSON.stringify(rows.at(-1))} ${((performance.now() - t0) / 1000).toFixed(1)}s`);
}
writeFileSync(new URL("../src/data/rates.json", import.meta.url), JSON.stringify({
  engine: "lidmas_gkp (WebAssembly build), PyMatching 2.2.2 sparse blossom",
  noise: "code capacity", seed: SEED, trials: BLOCKS * 2048, rows,
}) + "\n");

// Examples: the first seeds with a given outcome pattern.
const outcome = (d, sigma, seed) => {
  const n = E._lg_modes(d), m = E._lg_checks(d), len = 5 * n + m + 2, p = E._lg_shot(d, sigma, seed) >> 3;
  const f = (s, k) => E.HEAPF64[p + s * len + 5 * n + m + k];
  return [f(0, 0) || f(1, 0) ? 1 : 0, f(0, 1) || f(1, 1) ? 1 : 0];           // [hard failed, analog failed]
};
const find = (d, sigma, hard, analog) => {
  for (let seed = 1; seed < 200000; seed++) { const o = outcome(d, sigma, seed); if (o[0] === hard && o[1] === analog) return seed; }
  return null;
};
const examples = [
  { name: "d = 5 · analog recovers, hard fails", d: 5, sigma: 0.5, dec: "both", seed: find(5, 0.5, 1, 0) },
  { name: "d = 9 · analog recovers, hard fails", d: 9, sigma: 0.5, dec: "both", seed: find(9, 0.5, 1, 0) },
  { name: "d = 13 · analog recovers, hard fails", d: 13, sigma: 0.52, dec: "both", seed: find(13, 0.52, 1, 0) },
  { name: "d = 21 · analog recovers, hard fails", d: 21, sigma: 0.54, dec: "both", seed: find(21, 0.54, 1, 0) },
  { name: "d = 7 · both recover", d: 7, sigma: 0.45, dec: "both", seed: find(7, 0.45, 0, 0) },
  { name: "d = 5 · both fail", d: 5, sigma: 0.6, dec: "both", seed: find(5, 0.6, 1, 1) },
  { name: "d = 7 · hard recovers, analog fails (rare)", d: 7, sigma: 0.55, dec: "both", seed: find(7, 0.55, 0, 1) },
  { name: "d = 3 · quiet shot, analog decoding", d: 3, sigma: 0.35, dec: "analog", seed: find(3, 0.35, 0, 0) },
].filter((e) => e.seed !== null);
writeFileSync(new URL("../src/data/examples.json", import.meta.url), JSON.stringify(examples, null, 1) + "\n");
console.error(`${rows.length} rate rows, ${examples.length} examples`);
