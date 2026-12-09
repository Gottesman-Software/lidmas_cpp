// Planar surface code [[d^2 + (d-1)^2, 1, d]], indexed exactly as buildPlanarCode() in
// src/gkp_engine/gkp_planar.h. Positions are on the doubled grid (side 2d - 1).
// z_checks (plaquettes) detect X flips; x_checks (stars) detect Z flips.
export const DISTANCES = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21];

export function planarLayout(d) {
  const h = (j, y) => y * d + j;
  const v = (x, y) => d * d + y * (d - 1) + x;
  const data = new Array(d * d + (d - 1) * (d - 1));
  for (let y = 0; y < d; y++) for (let j = 0; j < d; j++) data[h(j, y)] = [2 * j, 2 * y];
  for (let y = 0; y < d - 1; y++) for (let x = 0; x < d - 1; x++) data[v(x, y)] = [2 * x + 1, 2 * y + 1];
  const x_checks = [], z_checks = [];
  for (let y = 0; y < d; y++) for (let x = 0; x < d - 1; x++) {
    const s = [h(x, y), h(x + 1, y)];
    if (y >= 1) s.push(v(x, y - 1));
    if (y <= d - 2) s.push(v(x, y));
    x_checks.push({ g: [2 * x + 1, 2 * y], support: s });
  }
  for (let y = 0; y < d - 1; y++) for (let j = 0; j < d; j++) {
    const p = [h(j, y), h(j, y + 1)];
    if (j >= 1) p.push(v(j - 1, y));
    if (j <= d - 2) p.push(v(j, y));
    z_checks.push({ g: [2 * j, 2 * y + 1], support: p });
  }
  return { d, data, x_checks, z_checks };
}
