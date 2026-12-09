// The 2D view: the same shot drawn flat, as the usual surface-code diagram. One board per
// decoder on show. It reads the same shot and the same timeline as the 3D view.
const COL = { x: '#ff6a1a', z: '#2f7dff', xIdle: '#5a2c14', zIdle: '#16306e', xPath: '#ffb27a', zPath: '#8fbcff', bad: '#ff3048' };
const TILE = [58, 68, 84], GLOW = [255, 233, 168];
const clamp01 = (v) => Math.min(1, Math.max(0, v));
const ease = (v) => { v = clamp01(v); return v * v * (3 - 2 * v); };
const lerp = (a, b, k) => a + (b - a) * k;
const odd = (k) => Math.abs(k) % 2;

// Checks of each sector that touch each data mode (for drawing corrections); cached per lattice.
function touching(layout) {
  if (!layout.touch) {
    layout.touch = { x: layout.data.map(() => []), z: layout.data.map(() => []) };
    layout.z_checks.forEach((c) => c.support.forEach((q) => layout.touch.x[q].push(c)));
    layout.x_checks.forEach((c) => c.support.forEach((q) => layout.touch.z[q].push(c)));
  }
  return layout.touch;
}

// The data mode under a point of the canvas (CSS pixels), or -1. `geom` is what draw2d last returned.
export function modeAt(layout, geom, x, y) {
  if (!geom) return -1;
  for (const b of geom.boards) {
    const gx = (x - b.cx) / geom.u + geom.C, gy = (y - b.cy) / geom.u + geom.C;
    const i = layout.data.findIndex((g) => Math.abs(g[0] - gx) <= 0.5 && Math.abs(g[1] - gy) <= 0.5);
    if (i >= 0) return i;
  }
  return -1;
}

// Draws every board and returns where each board's name tag goes: [{ x, y }] in CSS pixels.
export function draw2d(cv, { layout, shot, decs, t, sqrtPi, zoom = 1, pan = [0, 0] }) {
  const dpr = Math.min(devicePixelRatio || 1, 2), w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#070a0f';
  ctx.fillRect(0, 0, w, h);
  const N = 2 * layout.d - 1, C = (N - 1) / 2, nb = decs.length, tall = nb > 1 && w < h;
  const top = 64, bottom = Math.min(124, h * 0.2), side = 20, gap = nb > 1 ? 28 : 0;
  const aw = tall ? w - 2 * side : (w - 2 * side - gap * (nb - 1)) / nb;
  const ah = tall ? (h - top - bottom - (gap + 40) * (nb - 1)) / nb : h - top - bottom;
  const u = Math.max(2, Math.min(aw, ah) / (N + 1.3)) * zoom;
  const midX = w / 2, midY = top + (h - top - bottom) / 2;
  const e = [0, 1, 2, 3, 4].map((k) => ease(t - k));
  const pulse = 0.75 + 0.25 * Math.sin(performance.now() / 180);
  const touch = touching(layout);
  const tags = [], geom = { u, C, boards: [] };       // geom: where each board sits, for hit-testing

  decs.forEach((dec, k) => {
    const off = nb > 1 ? k - 0.5 : 0;
    const cx = midX + (tall ? 0 : off * (aw + gap)) * zoom + pan[0], cy = midY + (tall ? off * (ah + gap + 40) : 0) * zoom + pan[1];
    const X = (g) => cx + (g[0] - C) * u, Y = (g) => cy + (g[1] - C) * u;
    const half = ((N + 1.3) * u) / 2;
    tags.push({ x: cx, y: Math.max(zoom > 1 ? 104 : 40, cy - half - 6) });
    geom.boards.push({ cx, cy });
    ctx.fillStyle = '#131924';
    ctx.strokeStyle = '#232c3b';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(cx - half, cy - half, 2 * half, 2 * half, Math.min(10, u * 0.5));
    ctx.fill();
    ctx.stroke();

    // lattice: each check joined to the modes it measures
    ctx.strokeStyle = 'rgba(108, 119, 137, 0.38)';
    ctx.lineWidth = Math.max(0.5, u * 0.03);
    ctx.beginPath();
    for (const list of [layout.z_checks, layout.x_checks]) for (const c of list) for (const q of c.support) { ctx.moveTo(X(c.g), Y(c.g)); ctx.lineTo(X(layout.data[q]), Y(layout.data[q])); }
    ctx.stroke();

    // checks: Z checks (sector x) and X checks (sector z); bright with a ring when fired
    const on = shot ? e[2] * (1 - e[4]) : 0, cs = u * 0.5;
    for (const [s, list] of [['x', layout.z_checks], ['z', layout.x_checks]]) {
      ctx.fillStyle = COL[s + 'Idle'];
      list.forEach((c, n) => { if (!(shot && shot[s].syn[n] && on > 0.01)) ctx.fillRect(X(c.g) - cs / 2, Y(c.g) - cs / 2, cs, cs); });
      if (on > 0.01) {
        ctx.fillStyle = COL[s];
        ctx.strokeStyle = COL[s];
        ctx.lineWidth = Math.max(1, u * 0.07);
        list.forEach((c, n) => {
          if (!shot[s].syn[n]) return;
          const g = cs * (1 + 0.25 * on);
          ctx.globalAlpha = 0.35 + 0.65 * on;
          ctx.fillRect(X(c.g) - g / 2, Y(c.g) - g / 2, g, g);
          ctx.globalAlpha = 0.5 * on;
          ctx.strokeRect(X(c.g) - g * 0.8, Y(c.g) - g * 0.8, g * 1.6, g * 1.6);
        });
        ctx.globalAlpha = 1;
      }
    }

    // data modes: one GKP cell each; the analog decoder's least trusted modes turn pale gold
    const ts = u * 0.74, glowK = dec === 'analog' && shot ? 0.85 * e[3] * (1 - 0.6 * e[4]) : 0;
    layout.data.forEach((g, i) => {
      const doubt = glowK ? clamp01((2 * Math.max(shot.x.p[i], shot.z.p[i]) - 0.3) / 0.7) * glowK : 0;
      ctx.fillStyle = `rgb(${TILE.map((c, j) => Math.round(lerp(c, GLOW[j], doubt))).join(',')})`;
      ctx.fillRect(X(g) - ts / 2, Y(g) - ts / 2, ts, ts);
    });
    if (!shot) return;

    // the decoder's correction: a mode joins the two checks that share it, or runs off the edge
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(1.2, u * 0.13);
    if (e[3] > 0.001) for (const s of ['x', 'z']) {
      ctx.strokeStyle = COL[s + 'Path'];
      ctx.beginPath();
      shot[s][dec].forEach((corr, i) => {
        if (!corr) return;
        const g = layout.data[i], ends = touch[s][i].map((c) => c.g);
        const a = ends[0], b = ends.length > 1 ? ends[1] : [2 * g[0] - a[0], 2 * g[1] - a[1]];
        ctx.moveTo(X(a), Y(a));
        ctx.lineTo(lerp(X(a), X(b), e[3]), lerp(Y(a), Y(b), e[3]));
      });
      ctx.stroke();
    }

    // shifts (white beads) and flips (orange X, blue Z; red when left in a failing chain)
    const scale = (u * 0.74) / sqrtPi, br = Math.max(0.8, u * 0.055);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    layout.data.forEach((g, i) => {
      const q = lerp(lerp(0, shot.x.k[i] * sqrtPi + shot.x.res[i], e[0]), shot.x.res[i], e[1]) * scale;
      const p = lerp(lerp(0, shot.z.k[i] * sqrtPi + shot.z.res[i], e[0]), shot.z.res[i], e[1]) * scale;
      ctx.moveTo(X(g) + q + br, Y(g) + p);
      ctx.arc(X(g) + q, Y(g) + p, br, 0, 2 * Math.PI);
    });
    ctx.fill();
    layout.data.forEach((g, i) => {
      const both = ['x', 'z'].every((s) => odd(shot[s].k[i]) || shot[s][dec][i]);
      for (const s of ['x', 'z']) {
        const flip = odd(shot[s].k[i]), left = flip ^ shot[s][dec][i];
        const r = lerp(flip * e[1], left, e[4]) * u * 0.24;
        if (r < 0.3) continue;
        const failed = shot[s]['fail_' + dec] && left && e[4] > 0.5;
        ctx.globalAlpha = failed ? pulse : 1;
        ctx.fillStyle = failed ? COL.bad : COL[s];
        ctx.beginPath();
        ctx.arc(X(g) + (both ? (s === 'x' ? -0.18 : 0.18) * u : 0), Y(g), r, 0, 2 * Math.PI);
        ctx.fill();
      }
    });
    ctx.globalAlpha = 1;
  });
  tags.geom = geom;
  return tags;
}
