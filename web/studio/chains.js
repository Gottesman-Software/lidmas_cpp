// What is left of a phenomenological shot after the correction: the real faults and the decoder's
// inferred ones, added together. The sum has no detection events, so it falls apart into closed
// pieces: loops, and chains that run from one edge of the code to the opposite one. A piece that
// meets the logical operator an odd number of times is a logical error; the others are harmless.
// The engine's verdict for the sector is the parity of the number of such pieces.
//
// Returns { dat[l][q], meas[l][c] } with 0 = not left over, 1 = harmless piece, 2 = logical piece,
// and the counts { harmless, logical }.
export function leftover(layout, shot, s) {
  const S = shot[s], L = shot.layers, R = shot.rounds, d = layout.d;
  const checks = s === 'x' ? layout.z_checks : layout.x_checks, m = checks.length, n = layout.data.length;
  // the logical operator the engine tests against: top row for X flips, left column for Z flips
  const onLogical = (q) => (s === 'x' ? q < d : q < d * d && q % d === 0);
  const ends = layout.data.map(() => []);
  checks.forEach((c, k) => c.support.forEach((q) => ends[q].push(k)));
  const parent = new Int32Array(L * m).map((_, i) => i);
  const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  const join = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[a] = b; };
  const edges = [];                                  // [kind, layer, index, node]
  for (let l = 0; l < L; l++) {
    for (let q = 0; q < n; q++) if (S.flip[l][q] !== S.cdat[l][q]) { const e = ends[q]; if (e.length > 1) join(l * m + e[0], l * m + e[1]); edges.push([0, l, q, l * m + e[0]]); }
    if (l < R) for (let k = 0; k < m; k++) if (S.meas[l][k] !== S.cmeas[l][k]) { join(l * m + k, (l + 1) * m + k); edges.push([1, l, k, l * m + k]); }
  }
  const parity = new Map();
  for (const [kind, , q, node] of edges) { const r = find(node); parity.set(r, (parity.get(r) || 0) ^ (kind === 0 && onLogical(q) ? 1 : 0)); }
  const dat = S.flip.map((row) => row.map(() => 0)), meas = S.meas.map((row) => row.map(() => 0));
  for (const [kind, l, q, node] of edges) (kind ? meas : dat)[l][q] = parity.get(find(node)) ? 2 : 1;
  let logical = 0;
  for (const p of parity.values()) logical += p;
  return { dat, meas, harmless: parity.size - logical, logical };
}
