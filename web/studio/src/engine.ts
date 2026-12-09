// Bridge to the LiDMaS+ engine compiled to WebAssembly (public/engine/lidmas_engine.js, built by
// engine/build.sh from engine/lidmas_wasm.cpp).

export interface Engine {
  _lg_modes(d: number): number;
  _lg_checks(d: number): number;
  _lg_shot(d: number, sigma: number, seed: number): number;
  _lg_stats(d: number, sigma: number, seed: number, block0: number, nblocks: number, analog: number): number;
  HEAPF64: Float64Array;
}

export type DecoderName = "hard" | "analog";
export type SectorName = "x" | "z";

export interface Sector {
  k: number[];          // lattice shift of each mode, in units of sqrt(pi); odd = flip
  res: number[];        // residual shift after rounding
  p: number[];          // flip probability the analog decoder assigns
  hard: number[];       // correction of the hard decoder (1 = mode corrected)
  analog: number[];
  syn: number[];        // fired checks
  fail_hard: number;
  fail_analog: number;
}
export interface Shot { d: number; sigma: number; seed: number; x: Sector; z: Sector }

export const BLOCK_SHOTS = 1024;                   // shots per sector in one engine block
export const TRIALS_PER_BLOCK = 2 * BLOCK_SHOTS;   // a trial is one sector of one shot

export const engineUrl = () => new URL("engine/lidmas_engine.js", document.baseURI).href;

export async function loadEngine(url: string): Promise<Engine> {
  const mod = await import(/* @vite-ignore */ url);
  return mod.default() as Promise<Engine>;
}

export function takeShot(E: Engine, d: number, sigma: number, seed: number): Shot {
  const n = E._lg_modes(d), m = E._lg_checks(d), len = 5 * n + m + 2;
  const base = E._lg_shot(d, sigma, seed) >> 3;
  const sector = (s: number): Sector => {
    const o = Array.from(E.HEAPF64.subarray(base + s * len, base + (s + 1) * len));
    return {
      k: o.slice(0, n), res: o.slice(n, 2 * n), p: o.slice(2 * n, 3 * n),
      hard: o.slice(3 * n, 4 * n), analog: o.slice(4 * n, 5 * n), syn: o.slice(5 * n, 5 * n + m),
      fail_hard: o[5 * n + m], fail_analog: o[5 * n + m + 1],
    };
  };
  return { d, sigma, seed, x: sector(0), z: sector(1) };
}

/** Failures of one block (1024 shots per sector) for each decoder, on the same samples. */
export function trialBlock(E: Engine, d: number, sigma: number, seed: number, block: number) {
  const count = (analog: number) => {
    const p = E._lg_stats(d, sigma, seed, block, 1, analog) >> 3;
    return E.HEAPF64[p] + E.HEAPF64[p + 1];
  };
  return { hard: count(0), analog: count(1), trials: TRIALS_PER_BLOCK };
}

export const failed = (shot: Shot, dec: DecoderName) => Boolean(shot.x[`fail_${dec}`] || shot.z[`fail_${dec}`]);
export const failedSectors = (shot: Shot, dec: DecoderName) =>
  (["x", "z"] as const).filter((s) => shot[s][`fail_${dec}`]).map((s) => s.toUpperCase()).join(" and ");
export const disagree = (shot: Shot) => failed(shot, "hard") !== failed(shot, "analog");
export const odd = (k: number) => Math.abs(k) % 2;
export const count = (a: number[]) => a.reduce((t, v) => t + odd(v), 0);

export function wilson(k: number, n: number): [number, number] {
  const z = 1.959963984540054, p = k / n, den = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / den;
  const hw = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [Math.max(0, c - hw), Math.min(1, c + hw)];
}

export const pct = (v: number) =>
  (v >= 0.1 ? (100 * v).toFixed(1) : v >= 0.01 ? (100 * v).toFixed(2) : (100 * v).toPrecision(2)) + " %";
