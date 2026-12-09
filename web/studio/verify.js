// Checks of the code on screen that a reader can follow, computed in the browser on the lattice
// the page draws (layout.js) and with the engine's decoder. None of this is a new result for the
// surface code; it shows that what the page draws and runs is the code it claims to be.

// Rank of a binary matrix given as rows of mode indices.
function rank(rows, n) {
  const W = Math.ceil(n / 32), m = rows.map((r) => { const b = new Uint32Array(W); r.forEach((q) => { b[q >> 5] ^= 1 << (q & 31); }); return b; });
  let rk = 0;
  for (let c = 0; c < n && rk < m.length; c++) {
    const w = c >> 5, bit = 1 << (c & 31);
    let p = -1;
    for (let i = rk; i < m.length; i++) if (m[i][w] & bit) { p = i; break; }
    if (p < 0) continue;
    [m[rk], m[p]] = [m[p], m[rk]];
    for (let i = 0; i < m.length; i++) if (i !== rk && (m[i][w] & bit)) for (let k = 0; k < W; k++) m[i][k] ^= m[rk][k];
    rk++;
  }
  return rk;
}
const overlap = (a, set) => a.reduce((k, q) => k + (set.has(q) ? 1 : 0), 0);

// The lightest undetectable error that flips the logical, found exactly. In one sector every data
// mode touches at most two checks, so an error is a set of edges of a graph (checks as nodes, one
// extra node for the open boundary). It is undetectable when every check has even degree, i.e. it
// is a union of cycles, and it flips the logical when it meets the logical operator an odd number
// of times. The lightest such error is the shortest cycle of odd parity, which a breadth-first
// search on the graph doubled by parity finds: from (v, even) to (v, odd), minimised over v.
function minLogicalWeight(n, checks, logical) {
  const B = checks.length, ends = Array.from({ length: n }, () => []);
  checks.forEach((c, i) => c.support.forEach((q) => ends[q].push(i)));
  const adj = Array.from({ length: B + 1 }, () => []);
  ends.forEach((e, q) => { const a = e[0], b = e.length > 1 ? e[1] : B, p = logical.has(q) ? 1 : 0; adj[a].push([b, p]); adj[b].push([a, p]); });
  let best = Infinity;
  for (let v = 0; v <= B; v++) {
    const dist = new Int32Array(2 * (B + 1)).fill(-1);
    let queue = [2 * v];
    dist[2 * v] = 0;
    while (queue.length && dist[2 * v + 1] < 0) {
      const next = [];
      for (const s of queue) for (const [b, p] of adj[s >> 1]) { const t = 2 * b + ((s & 1) ^ p); if (dist[t] < 0) { dist[t] = dist[s] + 1; next.push(t); } }
      queue = next;
    }
    if (dist[2 * v + 1] > 0) best = Math.min(best, dist[2 * v + 1]);
  }
  return best;
}

export function structureChecks(layout) {
  const d = layout.d, n = layout.data.length, X = layout.x_checks.map((c) => c.support), Z = layout.z_checks.map((c) => c.support);
  const rx = rank(X, n), rz = rank(Z, n), k = n - rx - rz;
  let pairs = 0, odd = 0;
  for (const a of X) { const A = new Set(a); for (const b of Z) { pairs++; if (overlap(b, A) % 2) odd++; } }
  // the logical operators the engine tests against: Z along the top row, X down the left column
  const zRow = new Set(Array.from({ length: d }, (_, j) => j)), xCol = new Set(Array.from({ length: d }, (_, y) => y * d));
  const zOk = X.every((s) => overlap(s, zRow) % 2 === 0), xOk = Z.every((s) => overlap(s, xCol) % 2 === 0);
  const anti = [...zRow].filter((q) => xCol.has(q)).length % 2 === 1;
  const dx = minLogicalWeight(n, layout.z_checks, zRow), dz = minLogicalWeight(n, layout.x_checks, xCol);
  return [
    { ok: n === d * d + (d - 1) * (d - 1) && k === 1, title: `Parameters [[${n}, ${k}, ${Math.min(dx, dz)}]]`, text: `${n} GKP modes. ${X.length} X checks of rank ${rx} and ${Z.length} Z checks of rank ${rz} leave ${n} − ${rx} − ${rz} = ${k} logical qubit.` },
    { ok: odd === 0, title: 'The checks commute', text: `All ${pairs.toLocaleString()} pairs of one X check and one Z check share an even number of modes${odd ? ` except ${odd}` : ''}.` },
    { ok: zOk && xOk && anti, title: 'The logical operators are valid', text: `Logical Z (top row) and logical X (left column) each have weight ${d}, commute with every check, and share one mode, so they anticommute.` },
    { ok: dx === d && dz === d, title: `The distance is ${Math.min(dx, dz)}`, text: `The lightest undetectable error that flips the logical has weight ${dx} for X flips and ${dz} for Z flips, found exactly by a shortest-odd-cycle search on each sector's graph.` },
  ];
}

// Every error of weight up to t = (d - 1) / 2 must be corrected. Exhaustive while that is at most
// `cap` patterns, otherwise `cap` random patterns of weight t. decode(flips) returns the hard
// decoder's failure in each sector for the same pattern used as X flips and as Z flips.
export function decoderPatterns(n, t, cap = 1200) {
  let total = 0, c = 1;
  for (let w = 1; w <= t; w++) { c = (c * (n - w + 1)) / w; total += c; }
  const out = [];
  if (total <= cap) {
    const rec = (start, left, cur) => { if (cur.length) out.push(cur.slice()); if (!left) return; for (let q = start; q < n; q++) { cur.push(q); rec(q + 1, left - 1, cur); cur.pop(); } };
    rec(0, t, []);
    return { patterns: out, total, exhaustive: true };
  }
  let seed = 12345;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  while (out.length < cap) { const s = new Set(); while (s.size < t) s.add(Math.floor(rnd() * n)); out.push([...s]); }
  return { patterns: out, total, exhaustive: false };
}
