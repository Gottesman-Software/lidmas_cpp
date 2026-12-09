// Statistics for the noise models that decode over many measurement rounds (phenomenological and
// circuit level). These run the native engine functions in the browser, block by block; there is
// no shot animation for them.
import { ALGOS, runBlock, phenomShot } from './live.js';
import { thresholdNote } from './threshold.js';
import { createStack } from './stack.js';
import { onTheme } from './theme.js';

const $ = (id) => document.getElementById(id);
const pct = (v) => (v >= 0.1 ? (100 * v).toFixed(1) : v >= 0.01 ? (100 * v).toFixed(2) : (100 * v).toPrecision(2)) + ' %';
const dB = (s) => -10 * Math.log10(2 * s * s);
export function wilson(k, n) {
  const z = 1.959963984540054, p = k / n, den = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / den, hw = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / den;
  return [Math.max(0, c - hw), Math.min(1, c + hw)];
}

export const MODELS = {
  phenomenological: {
    name: 'Phenomenological noise',
    code: (d) => `Planar surface code, d = ${d} (${d * d + (d - 1) * (d - 1)} GKP modes)`,
    text: 'Before every syndrome measurement each data mode flips with the single-mode GKP error probability at σ, and each measured outcome flips with the probability at σ_meas. The noisy rounds are followed by one perfect round, and the whole history is decoded at once on the space-time graph. The native engine decodes this model with hard (uniform) weights only.',
    blocks: 3,                                       // 3 x 4096 shots per sector
    fields: [['a', 'Data noise σ', 0.4, 0.05, 1], ['b', 'Measurement noise σ_meas', 0.4, 0.05, 1], ['rounds', 'Noisy rounds (0 = d)', 0, 0, 60]],
    decoders: ['hard'],
  },
  circuit_level: {
    name: 'Circuit-level noise',
    code: (d) => `Rotated surface code, d = ${d} (${d * d} data GKP modes)`,
    text: 'The model of Noh and Chamberland, Phys. Rev. A 101, 012316 (2020), App. B. Fresh GKP states carry noise σ_gkp; every gate, idle step and homodyne measurement adds noise σ. Each round runs the GKP stabilizer steps and the surface-code gates; d noisy rounds are followed by one ideal round. Analog decoding weights every edge by the value that was actually measured.',
    blocks: 40,                                      // 40 x 256 shots per sector
    fields: [['a', 'GKP state noise σ_gkp', 0.16, 0.01, 1], ['b', 'Gate and measurement noise σ', 0, 0, 1]],
    decoders: ['analog', 'hard'],
  },
};

export function nativeLabCmd(r) {
  const tail = `${r.algo === 'mwpm' ? '' : ` --algo=${r.algo}`} --shots=${r.shots} --seed=${r.seed} --out=run.csv`;
  return r.model === 'phenomenological'
    ? `lidmas_gkp --noise=phenomenological --d=${r.d} --sigma=${r.a} --sigma-meas=${r.b}${r.rounds ? ` --rounds=${r.rounds}` : ''}${tail}`
    : `lidmas_gkp --noise=circuit_level --d=${r.d} --sigma-gkp=${r.a} --sigma=${r.b} --decoder=${r.decoder}${tail}`;
}
export function labSetting(r) {
  return r.model === 'phenomenological'
    ? `d = ${r.d}, σ = ${r.a}, σ_meas = ${r.b}, ${r.rounds || r.d} rounds`
    : `d = ${r.d}, σ_gkp = ${r.a} (${dB(r.a).toFixed(1)} dB), σ = ${r.b}`;
}

// Reference rates of a model as a threshold plot: one line per distance (faint = small), the
// current distance thick. `rows` are { d, s, k, n } with k failures in n trials.
function refChart(rows, d0, s0, color, xlabel, sth = null) {
  const W = 560, H = 230, top = 12, bottom = 40, left = 52, right = 46, pw = W - left - right, ph = H - top - bottom;
  const ds = [...new Set(rows.map((r) => r.d))].sort((a, b) => a - b), ss = [...new Set(rows.map((r) => r.s))].sort((a, b) => a - b);
  const step = ss[1] - ss[0], x = (v) => left + pw * ((v - ss[0] + step / 2) / (ss[ss.length - 1] - ss[0] + step));
  const lo = Math.log10(3e-5), hi = Math.log10(0.6), y = (v) => top + ph * (1 - (Math.log10(Math.min(0.6, Math.max(3e-5, v))) - lo) / (hi - lo));
  let out = `<rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="var(--chart-bg)"/>`;
  for (const t of [1e-4, 1e-3, 1e-2, 1e-1]) out += `<line x1="${left}" x2="${left + pw}" y1="${y(t)}" y2="${y(t)}" stroke="var(--chart-grid)"/><text x="${left - 7}" y="${y(t) + 3.5}" text-anchor="end" class="rt">${t * 100} %</text>`;
  for (const v of ss) out += `<text x="${x(v)}" y="${top + ph + 15}" text-anchor="middle" class="rt">${String(+v.toFixed(3)).replace(/^0/, '')}</text>`;
  if (ss.includes(s0)) out += `<rect x="${x(s0) - 9}" y="${top}" width="18" height="${ph}" fill="var(--text)" opacity=".07"/>`;
  if (sth !== null && sth > ss[0] - step / 2 && sth < ss[ss.length - 1] + step / 2) out += `<line x1="${x(sth)}" x2="${x(sth)}" y1="${top}" y2="${top + ph}" stroke="var(--text)" stroke-dasharray="3 3" opacity=".55"><title>Fitted threshold: ${xlabel} = ${sth.toFixed(4)}</title></line><text x="${x(sth) - 5}" y="${top + ph - 6}" text-anchor="end" class="rl">threshold</text>`;
  const labels = [];
  ds.forEach((d, j) => {
    const cur = d === d0, op = cur ? 1 : (0.22 + 0.78 * (j / Math.max(1, ds.length - 1))).toFixed(2);
    const pts = rows.filter((r) => r.d === d && r.k > 0).sort((a, b) => a.s - b.s);
    if (!pts.length) return;
    out += `<path d="${pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.s).toFixed(1)} ${y(p.k / p.n).toFixed(1)}`).join('')}" fill="none" stroke="${color}" stroke-width="${cur ? 3 : 1.5}" opacity="${op}" stroke-linejoin="round"/>`;
    for (const p of pts) out += `<circle cx="${x(p.s)}" cy="${y(p.k / p.n)}" r="${cur ? 3.6 : 2.4}" fill="${color}" opacity="${op}"><title>d = ${d}, ${xlabel} = ${p.s}: ${pct(p.k / p.n)} (${p.k} of ${p.n.toLocaleString()} trials)</title></circle>`;
    if (j === 0 || j === ds.length - 1 || cur) labels.push({ d, first: pts[0], last: pts[pts.length - 1] });
  });
  // Name the smallest, the largest and the current distance at the end of the lines where they are
  // furthest apart, and push the names apart where they would still touch.
  const gap = (k) => { const ys = labels.map((l) => y(l[k].k / l[k].n)).sort((a, b) => a - b); return ys.length > 1 ? Math.min(...ys.slice(1).map((v, i) => v - ys[i])) : 99; };
  const end = gap('last') > gap('first') ? 'last' : 'first';
  const placed = labels.map((l) => ({ d: l.d, px: x(l[end].s), py: y(l[end].k / l[end].n) })).sort((a, b) => a.py - b.py);
  for (let i = 1; i < placed.length; i++) placed[i].py = Math.max(placed[i].py, placed[i - 1].py + 13);
  for (const l of placed) out += end === 'last' ? `<text x="${l.px + 8}" y="${l.py + 4}" class="rl">d = ${l.d}</text>` : `<text x="${l.px - 8}" y="${l.py + 4}" text-anchor="end" class="rl rl-bg">d = ${l.d}</text>`;
  out += `<text x="${left + pw / 2}" y="${H - 5}" text-anchor="middle" class="ra">${xlabel}</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" class="refchart" role="img" aria-label="Reference logical error rates against noise, one line per code distance">${out}</svg>`;
}

export function createLab({ engine, distances, root, side, layoutOf, refs, thr = {} }) {
  const results = [];                               // newest first
  let model = 'phenomenological', job = null;
  root.innerHTML = `<div class="lab-grid" id="lab-grid">
    <div class="lab-view" id="lab-view">
      <canvas id="stack"></canvas>
      <div class="stage-tools"><div class="viewseg"><button id="st-x" class="on" title="Show the X-flip sector">X</button><button id="st-z" class="on" title="Show the Z-flip sector">Z</button><button id="st-err" class="on" title="Show what really happened: the flips and wrong outcomes the decoder cannot see">Hidden errors</button><button id="st-rest" title="After decoding, show only what is left when the correction is added to the real errors: harmless loops (thin) and chains across the code (thick, red)">Leftover only</button></div><div class="viewseg slice"><button id="st-slice" title="Show three rounds at a time, to see inside a tall stack">Slice</button><input type="range" id="st-slice-at" min="0" max="1" step="1" value="0" aria-label="Round shown" hidden></div><div class="viewseg zoom"><button id="st-out" aria-label="Zoom out">−</button><button id="st-in" aria-label="Zoom in">+</button></div></div>
      <div class="caption" id="stack-caption"></div>
      <div class="stack-bar"><button id="st-play" class="primary">Play</button><input type="range" id="st-scrub" min="0" max="1" step="0.01" value="0" aria-label="Rounds"><button id="st-new" class="live">New shot</button></div>
    </div>
    <div id="lab-form"></div>
  </div>`;
  const formRoot = root.querySelector('#lab-form');
  const stack = createStack(root.querySelector('#stack'));
  const view = { shot: null, t: 0, playing: false, last: 0, slice: false, rest: false };
  onTheme(() => stack.retheme());
  const tEnd = () => (view.shot ? view.shot.layers + 1 : 1);

  function stackCaption() {
    const sh = view.shot, L = sh.layers, t = view.t;
    const sum = (rows) => rows.reduce((n, r) => n + r.reduce((a, v) => a + v, 0), 0);
    let title, text;
    const piece = (k, one, many) => `${k} ${k === 1 ? one : many}`;
    const rest = () => { const c = stack.chains(); return ['x', 'z'].map((s) => `${s.toUpperCase()}: ${piece(c[s].harmless, 'harmless loop', 'harmless loops')}, ${piece(c[s].logical, 'chain', 'chains')} across the code`).join(' · '); };
    if (view.slice) {
      const at = +$('st-slice-at').value, a = Math.max(0, at - 1) + 1, b = Math.min(L - 1, at + 1) + 1;
      title = `Rounds ${a} to ${b} of ${L}`;
      text = view.rest ? `What is left in these rounds when the correction is added to the real errors. ${rest()} in the whole shot.` : 'Three rounds of the stack with their part of the matching. Move the slider beside “Slice” to walk through the rounds.';
    } else if (t >= L && view.rest) {
      const bad = ['x', 'z'].filter((s) => sh[s].fail).map((s) => s.toUpperCase()).join(' and ');
      title = bad ? `Logical ${bad} error` : 'Recovered';
      text = `Only what is left when the correction is added to the real errors. Thin pieces are closed loops and do nothing; a thick red piece runs from one edge of the code to the opposite one and flips the logical. ${rest()}.`;
    } else if (t < L) {
      const l = Math.min(L, Math.floor(t) + 1);
      title = `Round ${l} of ${L}${l === L ? ' (the final, perfect round)' : ''}`;
      text = 'Each plane is one round of syndrome measurement. A check lights up when its outcome differs from the round before: a detection event. Discs are the data flips that happened; white bars are outcomes that were read wrongly. The decoder sees only the lit checks.';
    } else {
      const bad = ['x', 'z'].filter((s) => sh[s].fail).map((s) => s.toUpperCase()).join(' and ');
      title = bad ? `Logical ${bad} error` : 'Recovered';
      text = `The decoder pairs up the detection events through space and time (thick lines): a line inside a plane is a data flip it infers, a vertical line is a wrong outcome it infers. ${bad ? 'Here its inferred flips and the real ones together cross the code (red).' : 'Its inferred flips undo the real ones up to harmless loops.'}`;
    }
    const n = (k) => sum(sh.x[k]) + sum(sh.z[k]);
    $('stack-caption').innerHTML = `<b>${title}</b><span>${text}</span><span class="stack-counts">${n('det')} detection events · ${n('flip')} data flips · ${n('meas')} wrong outcomes · seed ${sh.seed}</span>`;
    $('st-scrub').value = t;
    $('st-play').textContent = view.playing ? 'Pause' : t >= tEnd() ? 'Replay' : 'Play';
  }
  function showShot(seed, play = true) {
    const v = values.phenomenological;
    view.shot = phenomShot(engine, v.d, v.a, v.b, v.rounds, seed);
    stack.build(layoutOf(v.d), view.shot);
    view.t = 0; view.playing = play;
    $('st-scrub').max = tEnd();
    $('st-slice-at').max = view.shot.layers - 1;
    if (+$('st-slice-at').value > view.shot.layers - 1) $('st-slice-at').value = view.shot.layers - 1;
    stack.setSlice(view.slice, +$('st-slice-at').value);
    stackCaption();
    renderResults();
  }
  function frame(now) {
    const dt = Math.min(0.1, (now - view.last) / 1000);
    view.last = now;
    if (!root.hidden && model === 'phenomenological' && view.shot) {
      if (view.playing) { view.t = Math.min(tEnd(), view.t + dt * 1.6); if (view.t >= tEnd()) view.playing = false; stackCaption(); }
      stack.render(view.t);
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  $('st-play').onclick = () => { if (view.t >= tEnd()) view.t = 0; view.playing = !view.playing; stackCaption(); };
  $('st-scrub').oninput = (e) => { view.playing = false; view.t = +e.target.value; stackCaption(); };
  $('st-new').onclick = () => { if ($('lab-shot')) $('lab-shot').click(); };
  $('st-rest').onclick = (e) => { view.rest = !view.rest; e.currentTarget.classList.toggle('on', view.rest); stack.setShow('leftover', view.rest); if (view.rest && !view.slice && view.t < view.shot.layers) { view.playing = false; view.t = tEnd(); } stackCaption(); };
  $('st-slice').onclick = (e) => { view.slice = !view.slice; e.currentTarget.classList.toggle('on', view.slice); $('st-slice-at').hidden = !view.slice; view.playing = false; stack.setSlice(view.slice, +$('st-slice-at').value); stackCaption(); };
  $('st-slice-at').oninput = (e) => { stack.setSlice(true, +e.target.value); stackCaption(); };
  for (const [id, k] of [['st-x', 'x'], ['st-z', 'z'], ['st-err', 'errors']]) $(id).onclick = (e) => { const on = !e.currentTarget.classList.contains('on'); e.currentTarget.classList.toggle('on', on); stack.setShow(k, on); };
  $('st-in').onclick = () => stack.zoom(1.25);
  $('st-out').onclick = () => stack.zoom(1 / 1.25);
  // Keep the rounds view on the code and noise the form shows.
  function follow() {
    if (model !== 'phenomenological') return;
    const v = values.phenomenological, sh = view.shot, R = v.rounds > 0 ? v.rounds : v.d;
    if (!sh || sh.d !== v.d || sh.sigma !== v.a || sh.sigmaMeas !== v.b || sh.rounds !== R) showShot(sh ? sh.seed : 3);
  }
  const values = { phenomenological: { d: 5, a: 0.4, b: 0.4, rounds: 0, decoder: 'hard', algo: 'mwpm' }, circuit_level: { d: 5, a: 0.16, b: 0, rounds: 0, decoder: 'analog', algo: 'mwpm' } };

  function renderForm() {
    const M = MODELS[model], v = values[model], busy = job && !job.done;
    $('lab-grid').classList.toggle('with-view', model === 'phenomenological');
    formRoot.innerHTML = `<div class="lab-card">
      <h2>${M.name}</h2>
      <p class="lab-code" id="lab-code">${M.code(v.d)}</p>
      <p class="note">${M.text}</p>
      <p class="note">${model === 'phenomenological' ? 'The view on the left draws one shot as a stack of rounds, with the matching running through space and time. Trials' : 'This model decodes a whole circuit history, so the page runs its statistics and does not animate a single shot. Trials'} use the native engine code, in blocks, and can be repeated natively from the command shown with the result.</p>
      <form id="lab-form" novalidate>
        <label>Code distance d<select id="lab-d">${distances.map((d) => `<option value="${d}" ${d === v.d ? 'selected' : ''}>${d}</option>`).join('')}</select></label>
        ${M.fields.map(([k, label, , min, max]) => `<label>${label}<input id="lab-${k}" type="number" min="${min}" max="${max}" step="${k === 'rounds' ? 1 : 0.001}" value="${v[k]}"></label>`).join('')}
        <label>Decoder weights<select id="lab-decoder">${M.decoders.map((k) => `<option value="${k}" ${k === v.decoder ? 'selected' : ''}>${k === 'analog' ? 'Analog' : 'Hard'}</option>`).join('')}</select></label>
        <label>Algorithm<select id="lab-algo">${ALGOS.map(([k, n]) => `<option value="${k}" ${k === v.algo ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
        <p class="c-error" id="lab-error" role="alert" hidden></p>
        <div class="lab-actions"><button type="submit" class="primary" id="lab-run" ${busy ? 'disabled' : ''}>${busy ? 'Running…' : 'Run trials'}</button>${model === 'phenomenological' ? '<button type="button" id="lab-shot">Show a shot with these settings</button>' : ''}<span class="note" id="lab-progress"></span></div>
      </form>
      ${refBlock()}
    </div>`;
    if ($('lab-shot')) $('lab-shot').onclick = () => {
      const err = read();
      $('lab-error').hidden = !err;
      if (err) { $('lab-error').textContent = err; return; }
      showShot(1 + Math.floor(Math.random() * 999999999));
    };
    if ($('lab-refdec')) $('lab-refdec').onchange = (e) => { v.decoder = e.target.value; renderForm(); };
    $('lab-d').onchange = (e) => { read(); v.d = +e.target.value; renderForm(); if (!read()) follow(); };
    formRoot.querySelectorAll('input').forEach((el) => el.addEventListener('change', () => { if (!read()) follow(); }));
    $('lab-decoder').onchange = (e) => { read(); v.decoder = e.target.value; renderForm(); };
    $('lab-form').onsubmit = (e) => { e.preventDefault(); start(); };
  }

  // The reference table of the model on show, as a threshold plot.
  function refBlock() {
    const R = refs && refs[model], v = values[model];
    if (!R) return '';
    const rows = R.rows.filter((r) => !r.decoder || r.decoder === v.decoder).map((r) => ({ d: r.d, s: r.s, k: r.fx + r.fz, n: 2 * R.shots }));
    const here = rows.find((r) => r.d === v.d && r.s === v.a && (model === 'circuit_level' ? v.b === v.a : v.b === v.a && (!v.rounds || v.rounds === v.d)));
    const [lo, hi] = here ? wilson(here.k, here.n) : [0, 0];
    const est = thr[model + '|' + (model === 'phenomenological' ? 'hard' : v.decoder)], sym = model === 'phenomenological' ? 'σ' : 'σ_gkp';
    const what = model === 'phenomenological' ? 'σ_meas = σ and d noisy rounds, hard weights' : `gate noise σ = σ_gkp, ${v.decoder} weights`;
    return `<div class="lab-ref">
      <h3>Reference rates (native engine)</h3>
      <p class="note">${what}, exact matching. ${(2 * R.shots).toLocaleString()} trials per point, seed ${refs.seed}. Lines are code distances, fainter for small codes; they cross near the threshold. Points with no failure are left out.</p>
      ${refChart(rows, v.d, v.a, model === 'circuit_level' && v.decoder === 'analog' ? 'var(--analog)' : 'var(--hard)', model === 'phenomenological' ? 'σ' : 'σ_gkp', est ? est.sth : null)}
      ${est ? `<p class="note thr">${thresholdNote(est, sym)}</p>` : ''}
      <p class="note">${here ? `At this setting: ${here.k ? `${pct(here.k / here.n)} (${pct(lo)} to ${pct(hi)})` : `no failure, below ${pct(hi)}`}.` : 'Your current setting is not a point of this table; run trials to measure it.'}${rows.some((r) => r.d === v.d) ? '' : ` The table stops at d = ${Math.max(...rows.map((r) => r.d))}.`}</p>
    </div>`;
  }

  function read() {
    const M = MODELS[model], v = values[model];
    v.d = +$('lab-d').value; v.decoder = $('lab-decoder').value; v.algo = $('lab-algo').value;
    for (const [k, label, , min, max] of M.fields) {
      const x = k === 'rounds' ? Math.round(+$('lab-' + k).value) : Math.round(+$('lab-' + k).value * 1000) / 1000;
      if (!(x >= min && x <= max)) return `${label}: enter a value from ${min} to ${max}.`;
      v[k] = x;
    }
    return null;
  }

  function start() {
    const err = read(), box = $('lab-error');
    box.hidden = !err;
    if (err) { box.textContent = err; return; }
    follow();
    const v = values[model], key = [model, v.d, v.a, v.b, v.rounds, v.decoder, v.algo].join('|');
    // The same setting again continues its run with further blocks, so the total still equals one native run.
    let r = results.find((q) => q.key === key);
    if (!r) {
      r = { key, model, ...v, seed: 1 + Math.floor(Math.random() * 999999999), shots: 0, fx: 0, fz: 0, nonconv: 0, seconds: 0, blocks: 0, done: false };
      results.unshift(r);
    }
    r.done = false;
    const mine = (job = { done: false }), until = r.blocks + MODELS[model].blocks;
    const step = () => {
      if (job !== mine) return;
      const t0 = performance.now();
      const c = runBlock(engine, { model: r.model, d: r.d, a: r.a, b: r.b, rounds: r.rounds, seed: r.seed, block: r.blocks, analog: r.decoder === 'analog', algo: r.algo });
      r.fx += c.fx; r.fz += c.fz; r.nonconv += c.nonconv; r.shots += c.shots; r.blocks++;
      r.seconds += (performance.now() - t0) / 1000;
      if (r.blocks >= until) r.done = mine.done = true;
      renderResults();
      if ($('lab-progress')) $('lab-progress').textContent = mine.done ? '' : `${(2 * r.shots).toLocaleString()} trials so far…`;
      if (mine.done) renderForm(); else setTimeout(step, 0);
    };
    renderForm();
    renderResults();
    setTimeout(step, 20);
  }
  start.error = () => { const err = read(); $('lab-error').hidden = !err; if (err) $('lab-error').textContent = err; };

  function renderResults() {
    let head = '';
    if (model === 'phenomenological' && view.shot) {
      const sh = view.shot, cmd = `lidmas_gkp --noise=phenomenological --d=${sh.d} --sigma=${sh.sigma} --sigma-meas=${sh.sigmaMeas}${sh.rounds !== sh.d ? ` --rounds=${sh.rounds}` : ''} --shots=1 --seed=${sh.seed} --out=run.csv`;
      const res = (s) => (sh[s].fail ? '<b class="bad">Logical error</b>' : '<b class="ok">Recovered</b>');
      head = `<h2>This shot</h2><div class="outcomes"><div class="outcome sel"><small>X sector</small>${res('x')}</div><div class="outcome sel"><small>Z sector</small>${res('z')}</div></div>
        <p class="note" style="margin-top:10px">d = ${sh.d}, σ = ${sh.sigma}, σ_meas = ${sh.sigmaMeas}, ${sh.rounds} noisy rounds + 1 perfect. The same seed gives the same outcome natively:</p><pre class="cmd" id="lab-cmd-shot">${cmd}</pre><div class="row-actions"><button data-copy="lab-cmd-shot">Copy command</button></div><div class="lab-sep"></div>`;
    }
    head += '<h2>Results in this session</h2>';
    side.innerHTML = head + (!results.length ? '<p class="note">No runs yet. Set the model up and press “Run trials”. Running the same setting again adds more trials to it.</p>' : '') + results.map((r, i) => {
      const n = 2 * r.shots, k = r.fx + r.fz, [lo, hi] = n ? wilson(k, n) : [0, 1];
      return `<div class="lab-result">
        <div class="lab-title">${MODELS[r.model].name}</div>
        <p class="note">${labSetting(r)} · ${r.decoder} weights · ${ALGOS.find(([a]) => a === r.algo)[1]}</p>
        <div class="stat sel"><div class="row"><span>Logical error rate</span><span class="val">${!n ? '…' : k ? pct(k / n) : '< ' + pct(hi)}</span></div>
        <div class="ci">${!n ? '' : k ? pct(lo) + ' – ' + pct(hi) : 'no failures seen'} · ${k.toLocaleString()} failures (X ${r.fx}, Z ${r.fz}) in ${n.toLocaleString()} trials${r.done ? '' : ' so far…'}</div></div>
        ${r.nonconv ? `<p class="note">Belief propagation did not converge on ${r.nonconv.toLocaleString()} trials.</p>` : ''}
        ${r.done ? `<p class="note">${r.seconds > 0.05 ? `${r.seconds.toFixed(1)} s in the browser. ` : ''}Natively:</p><pre class="cmd" id="lab-cmd-${i}">${nativeLabCmd(r)}</pre><div class="row-actions"><button data-copy="lab-cmd-${i}">Copy command</button></div>` : ''}
      </div>`;
    }).join('');
    side.querySelectorAll('[data-copy]').forEach((b) => { b.onclick = () => navigator.clipboard.writeText($(b.dataset.copy).textContent).then(() => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy command'; }, 1200); }, () => {}); });
  }

  return {
    results,
    // the reference chart of a model, for the report
    refFigure(m, decoder) { const R = refs && refs[m]; if (!R) return ''; const rows = R.rows.filter((r) => !r.decoder || r.decoder === decoder).map((r) => ({ d: r.d, s: r.s, k: r.fx + r.fz, n: 2 * R.shots })), e = thr[m + '|' + decoder], v = values[m]; return refChart(rows, v.d, v.a, decoder === 'analog' ? 'var(--analog)' : 'var(--hard)', m === 'phenomenological' ? 'σ' : 'σ_gkp', e ? e.sth : null); },
    refTrials: (m) => (refs && refs[m] ? 2 * refs[m].shots : 0),
    shot: () => view.shot,
    chains: () => stack.chains(),
    show(m, seed) { model = m; renderForm(); if (m === 'phenomenological' && (!view.shot || seed)) showShot(seed || 3, !!seed); renderResults(); },
    view, setT(t) { view.playing = false; view.t = Math.min(tEnd(), Math.max(0, t)); stackCaption(); },
    snapshot: () => (model === 'phenomenological' && view.shot ? stack.snapshot(view.t) : null),
    // leftover-only and slice, for shared links
    replay() { if (view.shot) { view.t = 0; view.playing = true; stackCaption(); } },
    setRest(on) { if (view.rest !== !!on) $('st-rest').click(); },
    setSlice(at) { if (!view.slice) $('st-slice').click(); $('st-slice-at').value = at; $('st-slice-at').oninput({ target: $('st-slice-at') }); },
    sliceAt: () => (view.slice ? +$('st-slice-at').value : null),
    stop() { job = null; },
    run: start,
  };
}
