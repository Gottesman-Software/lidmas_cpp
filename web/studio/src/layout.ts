// Planar surface code [[d^2 + (d-1)^2, 1, d]], indexed exactly as buildPlanarCode() in
// src/gkp_engine/gkp_planar.h, so mode and check numbers here are the engine's.
// Positions are on the doubled grid (side 2d - 1): data modes and checks alternate.

export interface Check { g: [number, number]; support: number[] }
export interface Layout {
  d: number;
  n: number;                                  // data modes
  m: number;                                  // checks per sector
  data: [number, number][];
  /** sector "x": X flips (q shifts), detected by Z plaquettes; sector "z": Z flips, detected by X stars */
  checks: { x: Check[]; z: Check[] };
  logical: { x: number[]; z: number[] };      // support of the logical each sector is tested against
}

export const DISTANCES = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21];

export function planarLayout(d: number): Layout {
  const h = (j: number, y: number) => y * d + j;
  const v = (x: number, y: number) => d * d + y * (d - 1) + x;
  const n = d * d + (d - 1) * (d - 1);
  const data: [number, number][] = new Array(n);
  for (let y = 0; y < d; y++) for (let j = 0; j < d; j++) data[h(j, y)] = [2 * j, 2 * y];
  for (let y = 0; y < d - 1; y++) for (let x = 0; x < d - 1; x++) data[v(x, y)] = [2 * x + 1, 2 * y + 1];

  const stars: Check[] = [], plaqs: Check[] = [];
  for (let y = 0; y < d; y++) for (let x = 0; x < d - 1; x++) {
    const s = [h(x, y), h(x + 1, y)];
    if (y >= 1) s.push(v(x, y - 1));
    if (y <= d - 2) s.push(v(x, y));
    stars.push({ g: [2 * x + 1, 2 * y], support: s });
  }
  for (let y = 0; y < d - 1; y++) for (let j = 0; j < d; j++) {
    const p = [h(j, y), h(j, y + 1)];
    if (j >= 1) p.push(v(j - 1, y));
    if (j <= d - 2) p.push(v(j, y));
    plaqs.push({ g: [2 * j, 2 * y + 1], support: p });
  }
  const row: number[] = [], col: number[] = [];
  for (let j = 0; j < d; j++) row.push(h(j, 0));
  for (let y = 0; y < d; y++) col.push(h(0, y));
  return { d, n, m: d * (d - 1), data, checks: { x: plaqs, z: stars }, logical: { x: row, z: col } };
}

export const SQRT_PI = Math.sqrt(Math.PI);
export const dbFromSigma = (sigma: number) => -10 * Math.log10(2 * sigma * sigma);
