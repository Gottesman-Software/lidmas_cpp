import { thresholdNote } from './threshold.js';
// Analysis report for the LiDMaS+ live decoder: plots and tables built from the shot on screen
// and the reference rates, shown in an overlay and printable to PDF.

const pct = (v) => (v >= 0.1 ? (100 * v).toFixed(1) : v >= 0.01 ? (100 * v).toFixed(2) : (100 * v).toPrecision(2)) + ' %';
const odd = (k) => Math.abs(k) % 2;
const sum = (a) => a.reduce((n, v) => n + v, 0);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const DECS = ['hard', 'analog'];
const SECTORS = [['x', 'X flips (q shifts)', 'Z checks'], ['z', 'Z flips (p shifts)', 'X checks']];

// ------------------------------------------------------------------ logical error rate vs noise
function rateChart(DOC, set) {
  // Three panels: this distance and its neighbours.
  const all = Object.keys(DOC.codes).map(Number), at = Math.min(all.length - 2, Math.max(1, all.indexOf(set.d)));
  const ds = all.slice(at - 1, at + 2);
  const W = 880, H = 290, top = 34, bottom = 44, left = 64, gap = 22;
  const pw = (W - left - 8 - gap * (ds.length - 1)) / ds.length, ph = H - top - bottom;
  const lo = Math.log10(3e-5), hi = Math.log10(0.6);
  const y = (v) => top + ph * (1 - (Math.log10(Math.min(0.6, Math.max(3e-5, v))) - lo) / (hi - lo));
  const sigmas = [...new Set(DOC.sets.filter((s) => !s.custom).map((s) => s.sigma))].sort((a, b) => a - b);
  const shown = DOC.sets.filter((q) => ds.includes(q.d)).map((q) => q.sigma);          // custom noise levels widen the axis
  const s0 = Math.min(...shown) - 0.025, s1 = Math.max(...shown) + 0.025;
  let out = '';
  ds.forEach((d, k) => {
    const x0 = left + k * (pw + gap);
    const x = (s) => x0 + pw * ((s - s0) / (s1 - s0));
    const cur = d === set.d;
    out += `<rect class="panel" x="${x0}" y="${top}" width="${pw}" height="${ph}"/>`;
    if (cur) out += `<rect class="band" x="${x(set.sigma) - 11}" y="${top}" width="22" height="${ph}"/>`;
    for (const t of [1e-4, 1e-3, 1e-2, 1e-1]) {
      out += `<line class="grid" x1="${x0}" x2="${x0 + pw}" y1="${y(t)}" y2="${y(t)}"/>`;
      if (k === 0) out += `<text class="tick" x="${x0 - 7}" y="${y(t) + 3.5}" text-anchor="end">${t * 100} %</text>`;
    }
    sigmas.forEach((s) => { out += `<text class="tick" x="${x(s)}" y="${top + ph + 15}" text-anchor="middle">${s.toFixed(2).slice(1)}</text>`; });
    DOC.sets.filter((q) => q.d === d && q.custom).forEach((q) => { out += `<text class="tick" x="${x(q.sigma)}" y="${top + ph + 15}" text-anchor="middle">${String(+q.sigma.toFixed(3)).replace(/^0/, '')}</text>`; });
    out += `<text class="ptitle${cur ? ' cur' : ''}" x="${x0}" y="${top - 9}">d = ${d}${cur ? '  (this run)' : ''}</text>`;
    for (const dec of DECS) {
      const pts = DOC.sets.filter((q) => q.d === d).map((q) => ({ s: q.sigma, st: q.stats[dec] }));
      let path = '', pen = false;
      pts.forEach(({ s, st }) => {
        if (!st.failures) { pen = false; return; }
        path += `${pen ? 'L' : 'M'}${x(s).toFixed(1)} ${y(st.rate).toFixed(1)}`;
        pen = true;
      });
      out += `<path class="ln ${dec}" d="${path}"/>`;
      pts.forEach(({ s, st }) => {
        const here = cur && s === set.sigma ? ' here' : '';
        if (st.failures) {
          const tip = `d = ${d}, σ = ${+s.toFixed(3)}, ${dec}: ${pct(st.rate)} (95%: ${pct(st.lo)} to ${pct(st.hi)}), ${st.failures} of ${st.trials.toLocaleString()} trials`;
          out += `<line class="whisk ${dec}" x1="${x(s)}" x2="${x(s)}" y1="${y(Math.max(st.lo, 3e-5))}" y2="${y(st.hi)}"/>`;
          out += `<circle class="pt ${dec}${here}" cx="${x(s)}" cy="${y(st.rate)}" r="4.5" data-tip="${esc(tip)}"/>`;
        } else {
          const cx = x(s), cy = y(st.hi);
          const tip = `d = ${d}, σ = ${+s.toFixed(3)}, ${dec}: no failure in ${st.trials.toLocaleString()} trials, so below ${pct(st.hi)} (95%)`;
          out += `<path class="bound ${dec}${here}" d="M${cx - 5} ${cy - 4}h10l-5 8z" data-tip="${esc(tip)}"/>`;
        }
      });
      const mid = pts.find((p) => p.s === 0.5) || pts[2];
      if (mid.st.failures) {
        out += dec === 'hard'
          ? `<text class="dlabel" x="${x(mid.s) - 8}" y="${y(mid.st.rate) - 8}" text-anchor="end">hard</text>`
          : `<text class="dlabel" x="${x(mid.s) + 8}" y="${y(mid.st.rate) + 15}">analog</text>`;
      }
    }
  });
  out += `<text class="axis" x="${left + (W - left - 8) / 2}" y="${H - 6}" text-anchor="middle">GKP noise σ</text>`;
  out += `<text class="axis" transform="translate(11 ${top + ph / 2}) rotate(-90)" text-anchor="middle">Logical error rate</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Logical error rate against GKP noise for each code distance">${out}</svg>`;
}

// ------------------------------------------------------------- all distances together
// One panel per decoder, one line per code distance (faint = small, strong = large). Below the
// threshold the larger codes sit lower; above it they sit higher; the lines cross in between.
function thresholdChart(DOC, set) {
  const ds = Object.keys(DOC.codes).map(Number);
  const W = 880, H = 300, top = 34, bottom = 44, left = 64, gap = 26;
  const pw = (W - left - 8 - gap) / 2, ph = H - top - bottom;
  const lo = Math.log10(3e-5), hi = Math.log10(0.6);
  const y = (v) => top + ph * (1 - (Math.log10(Math.min(0.6, Math.max(3e-5, v))) - lo) / (hi - lo));
  const sigmas = [...new Set(DOC.sets.filter((q) => !q.custom).map((q) => q.sigma))].sort((a, b) => a - b);
  const s0 = sigmas[0] - 0.02, s1 = sigmas[sigmas.length - 1] + 0.045;
  let out = '';
  DECS.forEach((dec, k) => {
    const x0 = left + k * (pw + gap), x = (s) => x0 + pw * ((s - s0) / (s1 - s0));
    out += `<rect class="panel" x="${x0}" y="${top}" width="${pw}" height="${ph}"/>`;
    for (const t of [1e-4, 1e-3, 1e-2, 1e-1]) {
      out += `<line class="grid" x1="${x0}" x2="${x0 + pw}" y1="${y(t)}" y2="${y(t)}"/>`;
      if (k === 0) out += `<text class="tick" x="${x0 - 7}" y="${y(t) + 3.5}" text-anchor="end">${t * 100} %</text>`;
    }
    sigmas.forEach((s) => { out += `<text class="tick" x="${x(s)}" y="${top + ph + 15}" text-anchor="middle">${s.toFixed(2).slice(1)}</text>`; });
    out += `<text class="ptitle cur" x="${x0}" y="${top - 9}">MWPM, ${dec}</text>`;
    ds.forEach((d, j) => {
      const op = (0.22 + 0.78 * (j / (ds.length - 1))).toFixed(2), cur = d === set.d;
      const pts = DOC.sets.filter((q) => q.d === d && !q.custom && q.stats[dec].failures).map((q) => ({ s: q.sigma, st: q.stats[dec] }));
      if (!pts.length) return;
      out += `<path class="ln ${dec}" style="opacity:${cur ? 1 : op};stroke-width:${cur ? 3 : 1.6}" d="${pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.s).toFixed(1)} ${y(p.st.rate).toFixed(1)}`).join('')}"/>`;
      pts.forEach((p) => {
        const tip = `d = ${d}, σ = ${p.s.toFixed(2)}, ${dec}: ${pct(p.st.rate)} (95%: ${pct(p.st.lo)} to ${pct(p.st.hi)})`;
        out += `<circle class="pt ${dec}" style="opacity:${cur ? 1 : op}" cx="${x(p.s)}" cy="${y(p.st.rate)}" r="${cur ? 4 : 3}" data-tip="${esc(tip)}"/>`;
      });
      if (j === 0 || j === ds.length - 1 || cur) { const e = pts[0]; out += `<text class="dlabel" x="${x(e.s)}" y="${y(e.st.rate) + (j === 0 ? -9 : 17)}" text-anchor="middle">d = ${d}</text>`; }
    });
  });
  out += `<text class="axis" x="${left + (W - left - 8) / 2}" y="${H - 6}" text-anchor="middle">GKP noise σ</text>`;
  out += `<text class="axis" transform="translate(11 ${top + ph / 2}) rotate(-90)" text-anchor="middle">Logical error rate</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Logical error rate against GKP noise, all code distances overlaid, one panel per decoder">${out}</svg>`;
}

// Runs of the other noise models made in this session.
function labTable(rows) {
  const body = rows.map((r) => {
    const n = 2 * r.shots, k = r.fx + r.fz;
    return `<tr><td>${esc(r.name)}</td><td>${esc(r.setting)}</td><td>${esc(r.decoder)}, ${esc(r.algo)}</td><td class="num">${n.toLocaleString()}</td><td class="num">${k.toLocaleString()}</td><td class="num">${k ? `${pct(k / n)} <small>(${pct(r.lo)} to ${pct(r.hi)})</small>` : `&lt; ${pct(r.hi)}`}</td><td class="num">${r.seed}</td></tr>`;
  }).join('');
  return `<table><thead><tr><th>Noise model</th><th>Setting</th><th>Decoder</th><th>Trials</th><th>Failures</th><th>Logical error rate (95% interval)</th><th>Seed</th></tr></thead><tbody>${body}</tbody></table>`;
}

// ---------------------------------------------------------------- where this shot's shifts landed
function shiftChart(DOC, set, shot, s) {
  const W = 430, H = 210, top = 14, bottom = 40, left = 34, right = 8;
  const pw = W - left - right, ph = H - top - bottom, nb = 24, lim = 1.5, bw = (2 * lim) / nb;
  const bins = Array.from({ length: nb }, () => [0, 0]);
  shot[s].k.forEach((k, i) => {
    const u = k + shot[s].res[i] / DOC.sqrt_pi;                       // raw shift in units of sqrt(pi)
    const b = Math.min(nb - 1, Math.max(0, Math.floor((u + lim) / bw)));
    bins[b][odd(k)] += 1;
  });
  const n = shot[s].k.length, sg = set.sigma / DOC.sqrt_pi;
  const expect = (u) => (n * bw * Math.exp(-(u * u) / (2 * sg * sg))) / (sg * Math.sqrt(2 * Math.PI));
  const max = Math.max(expect(0), ...bins.map((b) => b[0] + b[1])) * 1.12;
  const x = (u) => left + pw * ((u + lim) / (2 * lim)), y = (c) => top + ph * (1 - c / max);
  let out = '';
  const step = max > 16 ? 5 : max > 6 ? 2 : 1;
  for (let c = 0; c <= max; c += step) {
    out += `<line class="grid" x1="${left}" x2="${left + pw}" y1="${y(c)}" y2="${y(c)}"/><text class="tick" x="${left - 6}" y="${y(c) + 3.5}" text-anchor="end">${c}</text>`;
  }
  bins.forEach(([keep, flip], b) => {
    if (!keep && !flip) return;
    const x0 = x(-lim + b * bw) + 1, w = pw / nb - 2;
    const tip = `Shift ${(-lim + b * bw).toFixed(2)} to ${(-lim + (b + 1) * bw).toFixed(2)} √π: ${keep + flip} mode${keep + flip > 1 ? 's' : ''}, ${flip} flipped`;
    if (keep) out += `<rect class="bar keep" x="${x0}" y="${y(keep)}" width="${w}" height="${y(0) - y(keep)}" rx="2" data-tip="${esc(tip)}"/>`;
    if (flip) out += `<rect class="bar flip ${s}" x="${x0}" y="${y(keep + flip)}" width="${w}" height="${y(keep) - y(keep + flip) - (keep ? 2 : 0)}" rx="2" data-tip="${esc(tip)}"/>`;
  });
  let curve = '';
  for (let u = -lim; u <= lim + 1e-9; u += 0.03) curve += `${curve ? 'L' : 'M'}${x(u).toFixed(1)} ${y(expect(u)).toFixed(1)}`;
  out += `<path class="expect" d="${curve}"/>`;
  for (const u of [-0.5, 0.5]) out += `<line class="cut" x1="${x(u)}" x2="${x(u)}" y1="${top}" y2="${top + ph}"/>`;
  for (let u = -1.5; u <= 1.5; u += 0.5) out += `<text class="tick" x="${x(u)}" y="${top + ph + 15}" text-anchor="middle">${u === 0 ? '0' : u.toFixed(1)}</text>`;
  out += `<text class="axis" x="${left + pw / 2}" y="${H - 5}" text-anchor="middle">${s === 'x' ? 'q' : 'p'} shift, in units of √π</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of the ${s === 'x' ? 'q' : 'p'} shifts in this shot">${out}</svg>`;
}

// ------------------------------------------------------- the modes the analog decoder trusted least
function trustChart(shot, s, top = 14) {
  const W = 430, H = 190, t = 14, bottom = 40, left = 34, right = 8;
  const pw = W - left - right, ph = H - t - bottom;
  const order = shot[s].p.map((p, i) => ({ p, i, flip: odd(shot[s].k[i]) })).sort((a, b) => b.p - a.p).slice(0, top);
  const y = (p) => t + ph * (1 - p / 0.5), slot = pw / top;
  let out = '';
  for (const p of [0, 0.25, 0.5]) {
    out += `<line class="grid" x1="${left}" x2="${left + pw}" y1="${y(p)}" y2="${y(p)}"/><text class="tick" x="${left - 6}" y="${y(p) + 3.5}" text-anchor="end">${p * 100} %</text>`;
  }
  order.forEach((m, k) => {
    const x0 = left + k * slot + 2, h = Math.max(1.5, y(0) - y(m.p));
    const tip = `Mode ${m.i}: ${(100 * m.p).toFixed(1)} % flip probability, ${m.flip ? 'really flipped' : 'did not flip'}`;
    out += `<rect class="bar ${m.flip ? 'flip ' + s : 'keep'}" x="${x0}" y="${y(0) - h}" width="${slot - 4}" height="${h}" rx="2" data-tip="${esc(tip)}"/>`;
    out += `<text class="tick" x="${x0 + (slot - 4) / 2}" y="${t + ph + 14}" text-anchor="middle">${m.i}</text>`;
  });
  out += `<text class="axis" x="${left + pw / 2}" y="${H - 5}" text-anchor="middle">Data mode (index), most doubtful first</text>`;
  const flips = sum(shot[s].k.map(odd)), caught = order.filter((m) => m.flip).length;
  return { svg: `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Flip probability of the least trusted modes">${out}</svg>`, flips, caught, top: order.length };
}

// ------------------------------------------------------------------------------------- tables
function shotTable(shot) {
  const rows = SECTORS.map(([s, name, checks]) => {
    const flips = shot[s].k.map(odd);
    const cells = DECS.map((dec) => {
      const corr = shot[s][dec], left = sum(flips.map((f, i) => f ^ corr[i])), bad = shot[s]['fail_' + dec];
      return `<td class="num">${sum(corr)}</td><td class="num">${left}</td><td class="${bad ? 'bad' : 'ok'}">${bad ? 'Logical error' : 'Recovered'}</td>`;
    }).join('');
    return `<tr><th>${name}</th><td class="num">${sum(flips)}</td><td class="num">${sum(shot[s].syn)} ${checks}</td>${cells}</tr>`;
  }).join('');
  return `<table><thead><tr><th rowspan="2">Sector</th><th rowspan="2">Flips</th><th rowspan="2">Checks fired</th><th colspan="3">MWPM, hard</th><th colspan="3">MWPM, analog</th></tr>
    <tr><th>Corrected modes</th><th>Left over</th><th>Outcome</th><th>Corrected modes</th><th>Left over</th><th>Outcome</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function rateTable(DOC, set) {
  const cell = (st) => (st.failures ? `${pct(st.rate)} <small>(${pct(st.lo)} to ${pct(st.hi)})</small>` : `&lt; ${pct(st.hi)} <small>(no failures)</small>`);
  const rows = DOC.sets.filter((q) => q.d === set.d).map((q) => {
    const h = q.stats.hard, a = q.stats.analog;
    const gain = h.failures && a.failures ? (h.rate / a.rate).toFixed(1) + '×' : 'n/a';
    return `<tr class="${q === set ? 'cur' : ''}"><td class="num">${q.d}</td><td class="num">${+q.sigma.toFixed(3)}${q.custom ? " (custom)" : ""}</td><td class="num">${q.squeezing_db.toFixed(1)}</td><td class="num">${cell(h)}</td><td class="num">${cell(a)}</td><td class="num">${gain}</td></tr>`;
  }).join('');
  return `<table><thead><tr><th>d</th><th>σ</th><th>dB</th><th>Hard: rate (95% interval)</th><th>Analog: rate (95% interval)</th><th>Hard ÷ analog</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ------------------------------------------------------------------------------------- report
// The other two noise models: their reference charts with the fitted thresholds, and the
// phenomenological shot on screen when the report was opened.
function modelSections(models, labRows) {
  if (!models) return '';
  const sym = (m) => (m === 'phenomenological' ? 'σ' : 'σ_gkp');
  let n = 7, out = '';
  if (models.figures.length) {
    out += `<section>
    <h2>${n++}. Other noise models: reference rates and thresholds</h2>
    <p class="lead">Logical error rate against noise for the phenomenological model (data and measurement noise equal, d noisy rounds) and the circuit-level model (gate noise equal to σ_gkp), from native engine runs. Lines are code distances, fainter for small codes. The dashed line is the fitted threshold.</p>
    ${models.figures.map((f) => { const e = models.thr[f.m + '|' + f.dec]; return `<h3>${esc(f.name)}, ${f.dec} weights <small>(${models.trials[f.m].toLocaleString()} trials per point)</small></h3>${f.svg}${e ? `<p class="note">${thresholdNote(e, sym(f.m))}</p>` : ''}`; }).join('')}
  </section>`;
  }
  if (models.rounds) {
    const { shot: sh, chains, image } = models.rounds;
    const res = (s) => (sh[s].fail ? '<b class="bad">Logical error</b>' : '<b class="ok">Recovered</b>');
    const cell = (s) => `<tr><td>${s.toUpperCase()} sector</td><td>${res(s)}</td><td class="num">${chains[s].harmless}</td><td class="num">${chains[s].logical}</td></tr>`;
    out += `<section>
    <h2>${n++}. Phenomenological shot: the rounds view</h2>
    <p class="lead">One shot at d = ${sh.d}, σ = ${sh.sigma}, σ_meas = ${sh.sigmaMeas}, ${sh.rounds} noisy rounds and one perfect round, seed ${sh.seed}. Each plane is a round; the thick lines are the matching through space and time. “Left over” is what remains when the correction is added to the real errors: closed loops do nothing, a chain from one edge of the code to the opposite one is a logical error.</p>
    ${image ? `<figure class="tall"><img src="${image}" alt="Rounds view of the phenomenological shot"></figure>` : ''}
    <table><thead><tr><th>Sector</th><th>Outcome</th><th>Left over: harmless loops</th><th>Left over: chains across the code</th></tr></thead><tbody>${cell('x')}${cell('z')}</tbody></table>
    <p class="note">Natively: <code>lidmas_gkp --noise=phenomenological --d=${sh.d} --sigma=${sh.sigma} --sigma-meas=${sh.sigmaMeas}${sh.rounds !== sh.d ? ` --rounds=${sh.rounds}` : ''} --shots=1 --seed=${sh.seed} --out=run.csv</code></p>
  </section>`;
  }
  if (labRows.length) out += `<section>
    <h2>${n++}. Other noise models, run in this session</h2>
    <p class="lead">Phenomenological and circuit-level runs made on this page. Each can be repeated in the native engine with the same seed.</p>
    ${labTable(labRows)}
  </section>`;
  return out;
}

export function buildAnalysis({ DOC, set, shot, shotIndex, snapshot, stepName, labRows = [], models = null }) {
  const h = set.stats.hard, a = set.stats.analog;
  const val = (st) => (st.failures ? pct(st.rate) : '< ' + pct(st.hi));
  const gain = h.failures && a.failures ? (h.rate / a.rate).toFixed(1) + '×' : 'n/a';
  const outcome = (dec) => {
    const where = ['x', 'z'].filter((s) => shot[s]['fail_' + dec]).map((s) => s.toUpperCase()).join(' and ');
    return where ? `<b class="bad">Logical ${where} error</b>` : '<b class="ok">Recovered</b>';
  };
  const trust = { x: trustChart(shot, 'x'), z: trustChart(shot, 'z') };
  const trustNote = (s) => `${trust[s].caught} of this shot's ${trust[s].flips} real ${s.toUpperCase()} flips are among these ${trust[s].top} modes.`;
  const when = new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
  return `
  <header class="a-head">
    <div><h1>LiDMaS+ analysis report</h1>
    <p>Planar surface code, d = ${set.d} (${shot.x.k.length} GKP modes) · code-capacity noise, σ = ${set.sigma.toFixed(set.custom ? 3 : 2)} (${set.squeezing_db.toFixed(1)} dB) · shot seed ${shot.seed}</p></div>
    <div class="a-actions"><button id="a-pdf" class="primary">Export PDF</button><button id="a-close">Close</button></div>
  </header>

  <section class="tiles">
    <div class="a-tile"><small>Hard decoding</small><b>${val(h)}</b><span>logical error rate</span></div>
    <div class="a-tile"><small>Analog decoding</small><b>${val(a)}</b><span>logical error rate</span></div>
    <div class="a-tile"><small>Analog advantage</small><b>${gain}</b><span>fewer logical errors</span></div>
    <div class="a-tile"><small>This shot</small><span>Hard: ${outcome('hard')}</span><span>Analog: ${outcome('analog')}</span></div>
  </section>

  <section>
    <h2>1. Logical error rate against noise</h2>
    <p class="lead">One panel per code distance. Lower is better. Each point is ${h.trials.toLocaleString()} trials; the bars are 95% intervals. A triangle means no failure was seen, so only an upper bound is known.</p>
    <div class="legend-row"><span><i class="sw hard"></i>MWPM, hard</span><span><i class="sw analog"></i>MWPM, analog</span><span><i class="sw tri"></i>upper bound only</span><span><i class="sw band"></i>this run</span></div>
    ${rateChart(DOC, set)}
  </section>

  <section>
    <h2>2. All distances together: the threshold</h2>
    <p class="lead">Every code distance on one plot, fainter for small codes and stronger for large ones; the thick line is this run's distance. Where the noise is low, larger codes make fewer logical errors; where it is high, they make more. The lines cross near the threshold. Points with no failure in ${h.trials.toLocaleString()} trials are left out.</p>
    ${thresholdChart(DOC, set)}
    ${models ? ['hard', 'analog'].map((dec) => (models.thr['code_capacity|' + dec] ? `<p class="note">MWPM, ${dec}. ${thresholdNote(models.thr['code_capacity|' + dec])}</p>` : '')).join('') : ''}
  </section>

  <section>
    <h2>3. This shot: what each decoder did</h2>
    <p class="lead">Both decoders received the same fired checks. “Left over” counts the modes still wrong after the correction; a logical error means that leftover forms a chain across the code, otherwise it is a harmless closed loop.</p>
    ${shotTable(shot)}
    ${snapshot ? `<figure><img src="${snapshot}" alt="Lattice view of this shot"><figcaption>Lattice view at the “${esc(stepName)}” step.</figcaption></figure>` : ''}
  </section>

  <section>
    <h2>4. This shot: where the shifts landed</h2>
    <p class="lead">Each mode's raw shift before rounding. Shifts past the dashed lines (half a cell) come back one grid point off and become flips. The curve is the count expected from the noise level.</p>
    <div class="legend-row"><span><i class="sw keep"></i>no flip</span><span><i class="sw x"></i>X flip</span><span><i class="sw z"></i>Z flip</span><span><i class="sw curve"></i>expected</span><span><i class="sw cut"></i>rounding boundary</span></div>
    <div class="pair"><div><h3>Position q</h3>${shiftChart(DOC, set, shot, 'x')}</div><div><h3>Momentum p</h3>${shiftChart(DOC, set, shot, 'z')}</div></div>
  </section>

  <section>
    <h2>5. This shot: the modes the analog decoder trusted least</h2>
    <p class="lead">The flip probability the analog decoder gives each mode, from how close its shift sat to the cell edge. Coloured bars really did flip. The hard decoder sees none of this.</p>
    <div class="pair">
      <div><h3>X sector</h3>${trust.x.svg}<p class="note">${trustNote('x')}</p></div>
      <div><h3>Z sector</h3>${trust.z.svg}<p class="note">${trustNote('z')}</p></div>
    </div>
  </section>

  <section>
    <h2>6. All noise levels at this distance</h2>
    ${rateTable(DOC, set)}
  </section>

  ${modelSections(models, labRows)}

  <footer class="a-foot">Shots and error rates: the LiDMaS+ C++ engine compiled to WebAssembly (<code>${esc(DOC.engine)}</code>); its failure counts equal the native engine's for the same seed. Error rates: ${h.trials.toLocaleString()} trials per decoder and setting, statistics seed ${esc(DOC.stat_seed)}, Wilson 95% intervals. Report generated ${when}.</footer>`;
}

export function wireTooltips(root) {
  const tip = document.createElement('div');
  tip.className = 'a-tip';
  tip.hidden = true;
  root.appendChild(tip);
  root.addEventListener('mousemove', (e) => {
    const el = e.target.closest && e.target.closest('[data-tip]');
    tip.hidden = !el;
    if (!el) return;
    tip.textContent = el.dataset.tip;
    const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
    tip.style.transform = `translate(${x}px, ${e.clientY + 16}px)`;
  });
  root.addEventListener('mouseleave', () => { tip.hidden = true; });
}
