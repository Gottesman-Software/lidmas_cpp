// Statistics for the noise models that decode over many measurement rounds (phenomenological and
// circuit level). These run the native engine functions in the browser, block by block; there is
// no shot animation for them.
import { ALGOS, runBlock } from './live.js';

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

export function createLab({ engine, distances, root, side }) {
  const results = [];                               // newest first
  let model = 'phenomenological', job = null;
  const values = { phenomenological: { d: 5, a: 0.4, b: 0.4, rounds: 0, decoder: 'hard', algo: 'mwpm' }, circuit_level: { d: 5, a: 0.16, b: 0, rounds: 0, decoder: 'analog', algo: 'mwpm' } };

  function renderForm() {
    const M = MODELS[model], v = values[model], busy = job && !job.done;
    root.innerHTML = `<div class="lab-card">
      <h2>${M.name}</h2>
      <p class="lab-code" id="lab-code">${M.code(v.d)}</p>
      <p class="note">${M.text}</p>
      <p class="note">This model decodes a stack of measurement rounds, so the page runs its statistics and does not animate a single shot. Each run uses the native engine code, in blocks, and can be repeated natively from the command shown with the result.</p>
      <form id="lab-form" novalidate>
        <label>Code distance d<select id="lab-d">${distances.map((d) => `<option value="${d}" ${d === v.d ? 'selected' : ''}>${d}</option>`).join('')}</select></label>
        ${M.fields.map(([k, label, , min, max]) => `<label>${label}<input id="lab-${k}" type="number" min="${min}" max="${max}" step="${k === 'rounds' ? 1 : 0.001}" value="${v[k]}"></label>`).join('')}
        <label>Decoder weights<select id="lab-decoder">${M.decoders.map((k) => `<option value="${k}" ${k === v.decoder ? 'selected' : ''}>${k === 'analog' ? 'Analog' : 'Hard'}</option>`).join('')}</select></label>
        <label>Algorithm<select id="lab-algo">${ALGOS.map(([k, n]) => `<option value="${k}" ${k === v.algo ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
        <p class="c-error" id="lab-error" role="alert" hidden></p>
        <div class="lab-actions"><button type="submit" class="primary" id="lab-run" ${busy ? 'disabled' : ''}>${busy ? 'Running…' : 'Run trials'}</button><span class="note" id="lab-progress"></span></div>
      </form>
    </div>`;
    $('lab-d').onchange = (e) => { v.d = +e.target.value; $('lab-code').textContent = M.code(v.d); };
    $('lab-form').onsubmit = (e) => { e.preventDefault(); start(); };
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

  function renderResults() {
    const head = '<h2>Results in this session</h2>';
    if (!results.length) { side.innerHTML = head + '<p class="note">No runs yet. Set the model up and press “Run trials”. Running the same setting again adds more trials to it.</p>'; return; }
    side.innerHTML = head + results.map((r, i) => {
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
    show(m) { model = m; renderForm(); renderResults(); },
    stop() { job = null; },
    run: start,
  };
}
