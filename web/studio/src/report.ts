// Analysis report: a white page over the app that prints to PDF, as in SchroSIM Studio.
// Built as an HTML string from the shot on screen, the reference rates and any live trials.
import { DISTANCES, SQRT_PI, dbFromSigma } from "./layout";
import { count, failedSectors, odd, pct, wilson, type DecoderName, type SectorName, type Shot } from "./engine";
import rates from "./data/rates.json";

export interface LiveTrials { d: number; sigma: number; seed: number; hard: number; analog: number; trials: number; done: boolean; seconds: number }

const DECS: DecoderName[] = ["hard", "analog"];
const SECTORS: [SectorName, string, string][] = [["x", "X flips (q shifts)", "Z checks"], ["z", "Z flips (p shifts)", "X checks"]];
const esc = (s: unknown) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const sum = (a: number[]) => a.reduce((t, v) => t + v, 0);
export const SIGMAS = [...new Set(rates.rows.map((r) => r.sigma))].sort((a, b) => a - b);
export const nearestSigma = (sigma: number) => SIGMAS.reduce((best, s) => (Math.abs(s - sigma) < Math.abs(best - sigma) ? s : best), SIGMAS[0]);
export const rateRow = (d: number, sigma: number) => rates.rows.find((r) => r.d === d && r.sigma === sigma);
export const RATE_TRIALS = rates.trials;

// One hue, light to dark with distance; the distance on screen is drawn in ink.
const ramp = (d: number) => {
  const k = DISTANCES.indexOf(d) / (DISTANCES.length - 1);
  return `hsl(212 ${70 + 12 * k}% ${78 - 46 * k}%)`;
};

function rateChart(d0: number, sigma0: number): string {
  const W = 860, H = 300, top = 30, bottom = 44, left = 62, gap = 34;
  const pw = (W - left - 44 - gap) / 2, ph = H - top - bottom;
  const lo = Math.log10(3e-5), hi = Math.log10(0.6);
  const y = (v: number) => top + ph * (1 - (Math.log10(v) - lo) / (hi - lo));
  const s0 = SIGMAS[0] - 0.02, s1 = SIGMAS[SIGMAS.length - 1] + 0.02;
  let out = "";
  DECS.forEach((dec, k) => {
    const x0 = left + k * (pw + gap);
    const x = (s: number) => x0 + pw * ((s - s0) / (s1 - s0));
    out += `<rect class="rp-panel" x="${x0}" y="${top}" width="${pw}" height="${ph}"/>`;
    out += `<rect class="rp-band" x="${x(nearestSigma(sigma0)) - 9}" y="${top}" width="18" height="${ph}"/>`;
    for (const t of [1e-4, 1e-3, 1e-2, 1e-1]) {
      out += `<line class="rp-grid" x1="${x0}" x2="${x0 + pw}" y1="${y(t)}" y2="${y(t)}"/>`;
      if (k === 0) out += `<text class="rp-tick" x="${x0 - 7}" y="${y(t) + 3.5}" text-anchor="end">${t * 100} %</text>`;
    }
    for (const s of SIGMAS) out += `<text class="rp-tick" x="${x(s)}" y="${top + ph + 15}" text-anchor="middle">${s.toFixed(2)}</text>`;
    out += `<text class="rp-title" x="${x0}" y="${top - 9}">MWPM, ${dec}</text>`;
    const draw = (d: number) => {
      const cur = d === d0, color = cur ? "#0f1828" : ramp(d);
      const pts = SIGMAS.map((s) => ({ s, f: rateRow(d, s)![dec] })).filter((p) => p.f > 0);
      if (!pts.length) return;
      const path = pts.map((p, i) => `${i ? "L" : "M"}${x(p.s).toFixed(1)} ${y(p.f / rates.trials).toFixed(1)}`).join("");
      out += `<path d="${path}" fill="none" stroke="${color}" stroke-width="${cur ? 2.6 : 1.6}" stroke-linejoin="round"/>`;
      for (const p of pts) {
        const [l, h] = wilson(p.f, rates.trials);
        const tip = `d = ${d}, σ = ${p.s.toFixed(2)}, ${dec}: ${pct(p.f / rates.trials)} (95%: ${pct(l)} to ${pct(h)}), ${p.f} of ${rates.trials.toLocaleString()} trials`;
        out += `<circle cx="${x(p.s)}" cy="${y(p.f / rates.trials)}" r="${cur ? 4.2 : 3}" fill="${color}" stroke="#fff" stroke-width="1.5" data-tip="${esc(tip)}"/>`;
      }
      // Label each line at its first drawn point, where the lines are well apart.
      if (cur || d === DISTANCES[0] || d === DISTANCES[DISTANCES.length - 1]) {
        out += `<text class="rp-label${cur ? " cur" : ""}" x="${x(pts[0].s) - 7}" y="${y(pts[0].f / rates.trials) - 7}" text-anchor="end">d = ${d}</text>`;
      }
    };
    for (const d of DISTANCES) if (d !== d0) draw(d);
    draw(d0);
  });
  out += `<text class="rp-axis" x="${left + (W - left - 44) / 2}" y="${H - 6}" text-anchor="middle">GKP noise σ</text>`;
  out += `<text class="rp-axis" transform="translate(13 ${top + ph / 2}) rotate(-90)" text-anchor="middle">Logical error rate</text>`;
  return `<svg class="report-plan" viewBox="0 0 ${W} ${H}" role="img" aria-label="Logical error rate against GKP noise for each code distance">${out}</svg>`;
}

function shiftChart(shot: Shot, s: SectorName): string {
  const W = 420, H = 200, top = 12, bottom = 38, left = 34, right = 8;
  const pw = W - left - right, ph = H - top - bottom, nb = 24, lim = 1.5, bw = (2 * lim) / nb;
  const bins = Array.from({ length: nb }, () => [0, 0]);
  shot[s].k.forEach((k, i) => {
    const u = k + shot[s].res[i] / SQRT_PI;
    bins[Math.min(nb - 1, Math.max(0, Math.floor((u + lim) / bw)))][odd(k)] += 1;
  });
  const n = shot[s].k.length, sg = shot.sigma / SQRT_PI;
  const expect = (u: number) => (n * bw * Math.exp(-(u * u) / (2 * sg * sg))) / (sg * Math.sqrt(2 * Math.PI));
  const max = Math.max(expect(0), ...bins.map((b) => b[0] + b[1])) * 1.12;
  const x = (u: number) => left + pw * ((u + lim) / (2 * lim)), y = (c: number) => top + ph * (1 - c / max);
  let out = "";
  const step = Math.max(1, Math.round(max / 5 / (max > 60 ? 20 : max > 25 ? 10 : max > 12 ? 5 : max > 6 ? 2 : 1)) * (max > 60 ? 20 : max > 25 ? 10 : max > 12 ? 5 : max > 6 ? 2 : 1));
  for (let c = 0; c <= max; c += step) out += `<line class="rp-grid" x1="${left}" x2="${left + pw}" y1="${y(c)}" y2="${y(c)}"/><text class="rp-tick" x="${left - 6}" y="${y(c) + 3.5}" text-anchor="end">${c}</text>`;
  bins.forEach(([keep, flip], b) => {
    if (!keep && !flip) return;
    const x0 = x(-lim + b * bw) + 1, w = pw / nb - 2;
    const tip = `Shift ${(-lim + b * bw).toFixed(2)} to ${(-lim + (b + 1) * bw).toFixed(2)} √π: ${keep + flip} mode${keep + flip > 1 ? "s" : ""}, ${flip} flipped`;
    if (keep) out += `<rect class="rp-keep" x="${x0}" y="${y(keep)}" width="${w}" height="${y(0) - y(keep)}" rx="2" data-tip="${esc(tip)}"/>`;
    if (flip) out += `<rect class="rp-${s}" x="${x0}" y="${y(keep + flip)}" width="${w}" height="${Math.max(1, y(keep) - y(keep + flip) - (keep ? 2 : 0))}" rx="2" data-tip="${esc(tip)}"/>`;
  });
  let curve = "";
  for (let u = -lim; u <= lim + 1e-9; u += 0.03) curve += `${curve ? "L" : "M"}${x(u).toFixed(1)} ${y(expect(u)).toFixed(1)}`;
  out += `<path class="rp-expect" d="${curve}"/>`;
  for (const u of [-0.5, 0.5]) out += `<line class="rp-cut" x1="${x(u)}" x2="${x(u)}" y1="${top}" y2="${top + ph}"/>`;
  for (let u = -1.5; u <= 1.5; u += 0.5) out += `<text class="rp-tick" x="${x(u)}" y="${top + ph + 15}" text-anchor="middle">${u === 0 ? "0" : u.toFixed(1)}</text>`;
  out += `<text class="rp-axis" x="${left + pw / 2}" y="${H - 5}" text-anchor="middle">${s === "x" ? "q" : "p"} shift, in units of √π</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of the ${s === "x" ? "q" : "p"} shifts in this shot">${out}</svg>`;
}

function trustChart(shot: Shot, s: SectorName, top = 14) {
  const W = 420, H = 180, t = 12, bottom = 38, left = 34, right = 8;
  const pw = W - left - right, ph = H - t - bottom;
  const order = shot[s].p.map((p, i) => ({ p, i, flip: odd(shot[s].k[i]) })).sort((a, b) => b.p - a.p).slice(0, top);
  const y = (p: number) => t + ph * (1 - p / 0.5), slot = pw / top;
  let out = "";
  for (const p of [0, 0.25, 0.5]) out += `<line class="rp-grid" x1="${left}" x2="${left + pw}" y1="${y(p)}" y2="${y(p)}"/><text class="rp-tick" x="${left - 6}" y="${y(p) + 3.5}" text-anchor="end">${p * 100} %</text>`;
  order.forEach((m, k) => {
    const x0 = left + k * slot + 2, h = Math.max(1.5, y(0) - y(m.p));
    const tip = `Mode ${m.i}: ${(100 * m.p).toFixed(1)} % flip probability, ${m.flip ? "really flipped" : "did not flip"}`;
    out += `<rect class="${m.flip ? "rp-" + s : "rp-keep"}" x="${x0}" y="${y(0) - h}" width="${slot - 4}" height="${h}" rx="2" data-tip="${esc(tip)}"/>`;
    out += `<text class="rp-tick" x="${x0 + (slot - 4) / 2}" y="${t + ph + 14}" text-anchor="middle">${m.i}</text>`;
  });
  out += `<text class="rp-axis" x="${left + pw / 2}" y="${H - 5}" text-anchor="middle">Data mode (index), most doubtful first</text>`;
  const svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Flip probability of the least trusted modes">${out}</svg>`;
  return { svg, flips: count(shot[s].k), caught: order.filter((m) => m.flip).length, top: order.length };
}

function shotTable(shot: Shot): string {
  const rows = SECTORS.map(([s, name, checks]) => {
    const flips = shot[s].k.map(odd);
    const cells = DECS.map((dec) => {
      const corr = shot[s][dec], left = sum(flips.map((f, i) => f ^ corr[i])), bad = shot[s][`fail_${dec}`];
      return `<td>${sum(corr)}</td><td>${left}</td><td class="${bad ? "rp-bad" : "rp-ok"}">${bad ? "Logical error" : "Recovered"}</td>`;
    }).join("");
    return `<tr><td>${name}</td><td>${sum(flips)}</td><td>${sum(shot[s].syn)} ${checks}</td>${cells}</tr>`;
  }).join("");
  return `<table class="report-keep"><thead><tr><th rowspan="2">Sector</th><th rowspan="2">Flips</th><th rowspan="2">Checks fired</th><th colspan="3">MWPM, hard</th><th colspan="3">MWPM, analog</th></tr>
    <tr><th>Corrected modes</th><th>Left over</th><th>Outcome</th><th>Corrected modes</th><th>Left over</th><th>Outcome</th></tr></thead><tbody>${rows}</tbody></table>`;
}

const rateCell = (k: number, n: number) => {
  const [lo, hi] = wilson(k, n);
  return k ? `${pct(k / n)} <small>(${pct(lo)} to ${pct(hi)})</small>` : `&lt; ${pct(hi)} <small>(no failures)</small>`;
};

function rateTable(d: number, sigma: number): string {
  const near = nearestSigma(sigma);
  const rows = SIGMAS.map((s) => {
    const r = rateRow(d, s)!;
    const gain = r.hard && r.analog ? (r.hard / r.analog).toFixed(1) + "×" : "n/a";
    return `<tr class="${s === near ? "report-total" : ""}"><td>${s.toFixed(2)}</td><td>${dbFromSigma(s).toFixed(1)}</td><td>${rateCell(r.hard, rates.trials)}</td><td>${rateCell(r.analog, rates.trials)}</td><td>${gain}</td></tr>`;
  }).join("");
  return `<table class="report-keep"><thead><tr><th>σ</th><th>dB</th><th>Hard: rate (95% interval)</th><th>Analog: rate (95% interval)</th><th>Hard ÷ analog</th></tr></thead><tbody>${rows}</tbody></table>`;
}

export function buildReport(shot: Shot, snapshot: string, stepName: string, live: LiveTrials | null): string {
  const fh = failedSectors(shot, "hard"), fa = failedSectors(shot, "analog");
  const say = (dec: string, where: string) => (where ? `${dec} decoding made a logical ${where} error` : `${dec} decoding recovered the logical qubit`);
  const headline = !fh && !fa ? "Both decoders recovered the logical qubit on this shot."
    : fh && fa ? `Both decoders failed on this shot: ${say("hard", fh)}, ${say("analog", fa)}.`
    : `${say(fa ? "Hard" : "Analog", "")}; ${say(fa ? "analog" : "hard", fa || fh)}.`;
  const tone = !fh && !fa ? "report-ok" : fh && fa ? "report-fail" : "report-open";
  const trust = { x: trustChart(shot, "x"), z: trustChart(shot, "z") };
  const trustNote = (s: SectorName) => `${trust[s].caught} of this shot's ${trust[s].flips} real ${s.toUpperCase()} flips are among these ${trust[s].top} modes.`;
  const when = new Date().toISOString().slice(0, 16).replace("T", " ") + " UTC";
  const liveHere = live && live.d === shot.d && Math.abs(live.sigma - shot.sigma) < 1e-9 && live.trials > 0 ? live : null;
  return `
  <div class="report-brand">LiDMaS+</div>
  <div class="report-kicker">LiDMaS+ Studio · analysis report</div>
  <h1>Surface-GKP decoding, d = ${shot.d}</h1>
  <p class="report-meta">Planar surface code [[${shot.x.k.length}, 1, ${shot.d}]] · code-capacity noise, σ = ${shot.sigma.toFixed(2)} (${dbFromSigma(shot.sigma).toFixed(1)} dB) · shot seed ${shot.seed} · ${when}</p>
  <p class="report-headline ${tone}">${headline}</p>

  <h2>1. This shot: what each decoder did</h2>
  <p class="report-note">Both decoders received the same fired checks. “Left over” counts the modes still wrong after the correction; a logical error means that leftover forms a chain across the code, otherwise it is a harmless closed loop.</p>
  ${shotTable(shot)}
  <figure class="report-keep rp-figure"><img src="${snapshot}" alt="Lattice view of this shot"><figcaption class="report-detail">Lattice view at the “${esc(stepName)}” step.</figcaption></figure>

  <h2>2. Logical error rate against noise</h2>
  <p class="report-note">One line per code distance, from d = 3 (light) to d = 21 (dark); d = ${shot.d} is drawn in black. Each point is ${rates.trials.toLocaleString()} trials. Points with no failure in that many trials are not drawn. The grey band marks the reference noise level nearest this shot.</p>
  <div class="report-keep">${rateChart(shot.d, shot.sigma)}</div>
  ${rateTable(shot.d, shot.sigma)}
  ${liveHere ? `<h2>Live trials in this browser</h2>
  <table class="report-keep"><thead><tr><th>Decoder</th><th>Rate (95% interval)</th><th>Failures</th><th>Trials</th></tr></thead><tbody>
  ${DECS.map((dec) => `<tr><td>MWPM, ${dec}</td><td>${rateCell(liveHere[dec], liveHere.trials)}</td><td>${liveHere[dec].toLocaleString()}</td><td>${liveHere.trials.toLocaleString()}</td></tr>`).join("")}
  </tbody></table><p class="report-detail">Seed ${liveHere.seed}, σ = ${liveHere.sigma.toFixed(2)}${liveHere.done ? "" : " (run not finished)"}.</p>` : ""}

  <h2>3. This shot: where the shifts landed</h2>
  <p class="report-note">Each mode's raw shift before rounding. Shifts past the dashed lines (half a cell) come back one grid point off and become flips. The curve is the count expected from the noise level.</p>
  <div class="rp-legend"><span><i class="rp-sw keep"></i>no flip</span><span><i class="rp-sw x"></i>X flip</span><span><i class="rp-sw z"></i>Z flip</span><span><i class="rp-sw curve"></i>expected</span><span><i class="rp-sw cut"></i>rounding boundary</span></div>
  <div class="rp-pair report-keep"><div><h3>Position q</h3>${shiftChart(shot, "x")}</div><div><h3>Momentum p</h3>${shiftChart(shot, "z")}</div></div>

  <h2>4. This shot: the modes the analog decoder trusted least</h2>
  <p class="report-note">The flip probability the analog decoder gives each mode, from how close its shift sat to the cell edge. Coloured bars really did flip. The hard decoder sees none of this.</p>
  <div class="rp-pair report-keep">
    <div><h3>X sector</h3>${trust.x.svg}<p class="report-detail">${trustNote("x")}</p></div>
    <div><h3>Z sector</h3>${trust.z.svg}<p class="report-detail">${trustNote("z")}</p></div>
  </div>

  <h2>Provenance</h2>
  <ul class="report-limits">
    <li>Engine: ${esc(rates.engine)}, running in this browser. Its failure counts equal the native lidmas_gkp engine's for the same seed.</li>
    <li>Reference rates: ${rates.trials.toLocaleString()} trials per decoder and setting, seed ${rates.seed}, Wilson 95% intervals. A trial is one sector (X or Z) of one shot.</li>
    <li>Noise model: code capacity (independent Gaussian shifts on the data modes, ideal syndrome measurement).</li>
  </ul>
  <div class="report-foot">Generated by LiDMaS+ Studio (web)</div>`;
}
