// The 3D lattice view. Drawn in the manner of SchroSIM Studio's chip view: a matte die on a dark
// stage, thin lines, flat marks, no glow. One board per decoder on show.
//
// A shot plays over t in [0, 5]: noise, GKP rounding, syndrome, decoding, verdict.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { planarLayout, SQRT_PI, type Layout } from "./layout";
import { odd, type DecoderName, type SectorName, type Shot } from "./engine";

export interface ViewOptions { labels: boolean; beads: boolean; links: boolean }
export interface StudioScene {
  setBoards(d: number, decoders: DecoderName[]): void;
  setShot(shot: Shot | null): void;
  setTime(t: number): void;
  setOptions(o: ViewOptions): void;
  setView(view: "3d" | "top"): void;
  zoom(factor: number): void;
  select(mode: number | null): void;
  snapshot(): string;
  dispose(): void;
}

const COLOR = {
  stage: 0x05070d, die: 0x274472, link: 0x7dd3fc, pad: 0x152238, doubt: 0xe5b64f, bead: 0xf8fafc,
  x: 0xe76624, z: 0x338ced, xIdle: 0x4d2d1e, zIdle: 0x0e1a36, xPath: 0xffa36b, zPath: 0x86c1ff,
  fail: 0xff453a, select: 0x0a84ff,
};
const SECTORS: SectorName[] = ["x", "z"];
const CELL = 0.62;                                   // drawn width of one GKP cell (sqrt(pi) in shift units)
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const ease = (v: number) => { v = clamp01(v); return v * v * (3 - 2 * v); };
const lerp = (a: number, b: number, k: number) => a + (b - a) * k;

interface Board {
  dec: DecoderName;
  group: THREE.Group;
  links: THREE.LineSegments;
  pads: THREE.InstancedMesh;
  beads: THREE.InstancedMesh;
  flips: THREE.InstancedMesh;
  checks: THREE.InstancedMesh;
  paths: THREE.InstancedMesh | null;
  segments: { s: SectorName; a: THREE.Vector3; v: THREE.Vector3 }[];
  ring: THREE.LineLoop;
  tag: HTMLDivElement;
}

export function createScene(canvas: HTMLCanvasElement, host: HTMLElement, onSelect: (mode: number | null) => void): StudioScene {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLOR.stage);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 600);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.48;
  let moved = false;
  controls.addEventListener("start", () => { moved = true; });
  scene.add(new THREE.HemisphereLight(0xbcd4ff, 0x0b0f18, 1.1));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-6, 14, 9);
  scene.add(sun);

  const geo = {
    box: new THREE.BoxGeometry(1, 1, 1),
    sphere: new THREE.SphereGeometry(1, 14, 10),
    disc: new THREE.CylinderGeometry(1, 1, 1, 24),
  };
  const mat = {
    die: new THREE.MeshStandardMaterial({ color: COLOR.die, roughness: 0.7, metalness: 0.1 }),
    link: new THREE.LineBasicMaterial({ color: COLOR.link, transparent: true, opacity: 0.45 }),
    pad: new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, metalness: 0.2 }),
    bead: new THREE.MeshBasicMaterial({ color: COLOR.bead }),
    flat: new THREE.MeshBasicMaterial({ color: 0xffffff }),
    ring: new THREE.LineBasicMaterial({ color: COLOR.select }),
  };

  let layout: Layout = planarLayout(3);
  let boards: Board[] = [];
  let shot: Shot | null = null;
  let time = 0, dirty = true, vertical = false, selected: number | null = null;
  let options: ViewOptions = { labels: true, beads: true, links: true };
  let checksOf: Record<SectorName, number[][]> = { x: [], z: [] };
  let side = 1, centre = 0;                           // grid side (2d - 1) and its centre coordinate

  const P = (g: [number, number], y = 0) => new THREE.Vector3(g[0] - centre, y, g[1] - centre);
  const dummy = new THREE.Object3D(), tint = new THREE.Color(), tintB = new THREE.Color();
  const place = (mesh: THREE.InstancedMesh, i: number, x: number, y: number, z: number, sx: number, sy: number, sz: number, ry = 0) => {
    dummy.position.set(x, y, z);
    dummy.scale.set(sx, sy, sz);
    dummy.rotation.set(0, ry, 0);
    dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
  };
  const paint = (mesh: THREE.InstancedMesh, i: number, hex: number) => mesh.setColorAt(i, tint.setHex(hex));

  function disposeBoard(b: Board) {
    scene.remove(b.group);
    b.links.geometry.dispose();
    b.ring.geometry.dispose();
    for (const m of [b.pads, b.beads, b.flips, b.checks, b.paths]) m?.dispose();
    b.tag.remove();
  }

  function buildBoard(dec: DecoderName): Board {
    const { n, m } = layout;
    const group = new THREE.Group();
    scene.add(group);
    const die = new THREE.Mesh(geo.box, mat.die);
    die.scale.set(side + 1.6, 0.16, side + 1.6);
    die.position.y = -0.08;
    group.add(die);

    const pts: number[] = [];
    for (const s of SECTORS) for (const c of layout.checks[s]) for (const q of c.support) {
      const a = P(c.g, 0.004), b = P(layout.data[q], 0.004);
      pts.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
    const linkGeo = new THREE.BufferGeometry();
    linkGeo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    const links = new THREE.LineSegments(linkGeo, mat.link);
    group.add(links);

    const pads = new THREE.InstancedMesh(geo.box, mat.pad, n);
    const beads = new THREE.InstancedMesh(geo.sphere, mat.bead, n);
    const flips = new THREE.InstancedMesh(geo.disc, mat.flat, 2 * n);
    const checks = new THREE.InstancedMesh(geo.box, mat.flat, 2 * m);
    layout.data.forEach((g, i) => {
      const p = P(g);
      place(pads, i, p.x, 0.02, p.z, CELL, 0.04, CELL);
      paint(pads, i, COLOR.pad);
      for (let s = 0; s < 2; s++) { place(flips, s * n + i, p.x, 0.07, p.z, 0, 0, 0); paint(flips, s * n + i, s ? COLOR.z : COLOR.x); }
    });
    SECTORS.forEach((s, k) => layout.checks[s].forEach((c, i) => {
      const p = P(c.g);
      place(checks, k * m + i, p.x, 0.015, p.z, 0.4, 0.03, 0.4);
      paint(checks, k * m + i, k ? COLOR.zIdle : COLOR.xIdle);
    }));
    for (const mesh of [pads, beads, flips, checks]) { mesh.frustumCulled = false; group.add(mesh); }

    const r = CELL / 2 + 0.06;
    const ringGeo = new THREE.BufferGeometry().setFromPoints([[-r, -r], [r, -r], [r, r], [-r, r]].map(([x, z]) => new THREE.Vector3(x, 0.05, z)));
    const ring = new THREE.LineLoop(ringGeo, mat.ring);
    ring.visible = false;
    group.add(ring);

    const tag = document.createElement("div");
    tag.className = "board-tag";
    host.appendChild(tag);
    return { dec, group, links, pads, beads, flips, checks, paths: null, segments: [], ring, tag };
  }

  // A correction on a data mode joins the two checks of the detecting type that share it; on a
  // boundary there is only one and the path runs off the edge of the code.
  function buildPaths(b: Board) {
    if (b.paths) { b.group.remove(b.paths); b.paths.dispose(); b.paths = null; }
    b.segments = [];
    if (!shot) return;
    for (const s of SECTORS) {
      const y = s === "x" ? 0.1 : 0.14;
      shot[s][b.dec].forEach((on, i) => {
        if (!on) return;
        const here = P(layout.data[i], y);
        const ends = checksOf[s][i].map((c) => P(layout.checks[s][c].g, y));
        if (ends.length === 1) ends.push(here.clone().multiplyScalar(2).sub(ends[0]));
        b.segments.push({ s, a: ends[0], v: ends[1].clone().sub(ends[0]) });
      });
    }
    if (!b.segments.length) return;
    b.paths = new THREE.InstancedMesh(geo.box, mat.flat, b.segments.length);
    b.paths.frustumCulled = false;
    b.segments.forEach((seg, i) => paint(b.paths!, i, seg.s === "x" ? COLOR.xPath : COLOR.zPath));
    b.group.add(b.paths);
  }

  function frameBoards() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    const two = boards.length > 1;
    vertical = two && w < h;
    const step = side + (vertical ? 4.2 : 2.6);
    boards.forEach((b, k) => {
      const off = two ? (k - 0.5) * step : 0;
      b.group.position.set(vertical ? 0 : off, 0, vertical ? off : 0);
    });
    const r = side * 1.12;
    if (!two) {
      controls.target.set(0, 0, 0);
      camera.position.set(-r * 0.5, r * 1.15, r * 1.15);
    } else if (!vertical) {
      const half = Math.atan(Math.tan((38 * Math.PI) / 360) * Math.max(1, w / h));
      const dist = Math.max(r * 1.9, ((step + side + 1.6) / 2 / Math.tan(half)) * 1.48);
      controls.target.set(0, 0, -side * 0.05);
      camera.position.set(0, dist * 0.7, dist * 0.72);
    } else {
      controls.target.set(0, 0, side * 0.25);
      camera.position.set(0, r * 3.1, r * 2.2);
    }
    controls.minDistance = side * 0.4;
    controls.maxDistance = side * (two ? 8 : 5);
    controls.update();
  }

  function update() {
    const { n, m } = layout;
    const e = [0, 1, 2, 3, 4].map((k) => ease(time - k));
    const pulse = 0.6 + 0.4 * Math.sin(performance.now() / 170);
    const scale = CELL / SQRT_PI;
    const beadSize = options.beads ? 0.05 : 0;
    for (const b of boards) {
      b.links.visible = options.links;
      b.tag.style.display = boards.length > 1 && options.labels ? "" : "none";
      b.ring.visible = selected !== null && selected < n;
      if (b.ring.visible) { const p = P(layout.data[selected!]); b.ring.position.set(p.x, 0, p.z); }
      for (let i = 0; i < n; i++) {
        const g = layout.data[i], px = g[0] - centre, pz = g[1] - centre;
        if (!shot) {
          place(b.beads, i, px, 0.06, pz, beadSize, beadSize, beadSize);
          for (let s = 0; s < 2; s++) place(b.flips, s * n + i, px, 0.07, pz, 0, 0, 0);
          paint(b.pads, i, COLOR.pad);
          continue;
        }
        const raw = [shot.x.k[i] * SQRT_PI + shot.x.res[i], shot.z.k[i] * SQRT_PI + shot.z.res[i]];
        const q = lerp(lerp(0, raw[0], e[0]), shot.x.res[i], e[1]) * scale;
        const p = lerp(lerp(0, raw[1], e[0]), shot.z.res[i], e[1]) * scale;
        place(b.beads, i, px + q, 0.06, pz + p, beadSize, beadSize, beadSize);
        const both = SECTORS.every((s) => odd(shot![s].k[i]) || shot![s][b.dec][i]);
        SECTORS.forEach((s, k) => {
          const flip = odd(shot![s].k[i]), left = flip ^ shot![s][b.dec][i];   // left: still wrong after the correction
          const size = lerp(flip * e[1], left, e[4]) * 0.19;
          const bad = Boolean(shot![s][`fail_${b.dec}`]) && left === 1 && e[4] > 0.5;
          place(b.flips, k * n + i, px + (both ? (k ? 0.15 : -0.15) : 0), 0.075, pz, size, 0.05, size);
          if (bad) b.flips.setColorAt(k * n + i, tint.setHex(COLOR.fail).multiplyScalar(0.55 + 0.45 * pulse));
          else paint(b.flips, k * n + i, k ? COLOR.z : COLOR.x);
        });
        // Flip probability the analog decoder assigns; only clearly doubtful modes are tinted.
        const doubt = b.dec === "analog" ? clamp01((2 * Math.max(shot.x.p[i], shot.z.p[i]) - 0.3) / 0.7) * e[3] * (1 - 0.5 * e[4]) : 0;
        b.pads.setColorAt(i, tint.setHex(COLOR.pad).lerp(tintB.setHex(COLOR.doubt), doubt * 0.85));
      }
      SECTORS.forEach((s, k) => layout.checks[s].forEach((c, i) => {
        const on = shot ? shot[s].syn[i] * e[2] * (1 - e[4]) : 0;                 // the correction clears every check
        const height = 0.03 + on * 0.42;
        place(b.checks, k * m + i, c.g[0] - centre, height / 2, c.g[1] - centre, 0.4, height, 0.4);
        b.checks.setColorAt(k * m + i, tint.setHex(k ? COLOR.zIdle : COLOR.xIdle).lerp(tintB.setHex(k ? COLOR.z : COLOR.x), on));
      }));
      if (b.paths) {
        b.paths.visible = e[3] > 0.001;
        b.segments.forEach((seg, i) => {
          const len = seg.v.length() * e[3];
          place(b.paths!, i, seg.a.x + seg.v.x * 0.5 * e[3], seg.a.y, seg.a.z + seg.v.z * 0.5 * e[3], Math.max(0.001, len), 0.045, 0.1, -Math.atan2(seg.v.z, seg.v.x));
        });
        b.paths.instanceMatrix.needsUpdate = true;
      }
      for (const mesh of [b.pads, b.beads, b.flips, b.checks]) {
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      }
    }
  }

  const tagPos = new THREE.Vector3();
  function placeTags() {
    if (boards.length < 2) return;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    for (const b of boards) {
      tagPos.set(b.group.position.x, 0.3, b.group.position.z - side / 2 - 1.1).project(camera);
      b.tag.style.transform = `translate(-50%, -100%) translate(${((tagPos.x + 1) / 2) * w}px, ${((1 - tagPos.y) / 2) * h}px)`;
    }
  }
  function writeTags() {
    const shown = shot !== null && time >= 4.5;
    for (const b of boards) {
      const where = shot ? SECTORS.filter((s) => shot![s][`fail_${b.dec}`]).map((s) => s.toUpperCase()).join(" and ") : "";
      b.tag.className = "board-tag" + (shown ? (where ? " bad" : " ok") : "");
      b.tag.innerHTML = `<small>MWPM, ${b.dec}</small>${shown ? `<b>${where ? `Logical ${where} error` : "Recovered"}</b>` : ""}`;
    }
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w < h ? Math.min(75, 38 * (h / w) * 0.9) : 38;
    camera.updateProjectionMatrix();
    // Keep the boards framed as the pane changes shape, until the user takes the camera.
    if (boards.length && (!moved || (boards.length > 1 && (w < h) !== vertical))) frameBoards();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);

  // Click (not drag) a mode to select it.
  const raycaster = new THREE.Raycaster(), pointer = new THREE.Vector2();
  let downAt: [number, number] | null = null;
  const onDown = (ev: PointerEvent) => { downAt = [ev.clientX, ev.clientY]; };
  const onUp = (ev: PointerEvent) => {
    if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 4) return;
    const rect = canvas.getBoundingClientRect();
    pointer.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(boards.map((b) => b.pads), false)[0];
    onSelect(hit && hit.instanceId !== undefined ? hit.instanceId : null);
  };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointerup", onUp);

  let raf = 0;
  const frame = () => {
    const pulsing = shot !== null && time > 4.5 && (shot.x.fail_hard || shot.x.fail_analog || shot.z.fail_hard || shot.z.fail_analog);
    if (dirty || pulsing) { update(); dirty = false; }
    controls.update();
    renderer.render(scene, camera);
    placeTags();
    raf = requestAnimationFrame(frame);
  };
  raf = requestAnimationFrame(frame);

  return {
    setBoards(d, decoders) {
      const same = layout.d === d && boards.length === decoders.length && boards.every((b, i) => b.dec === decoders[i]);
      const reframe = layout.d !== d || boards.length !== decoders.length;
      if (!same) {
        boards.forEach(disposeBoard);
        layout = planarLayout(d);
        side = 2 * d - 1;
        centre = d - 1;
        checksOf = { x: layout.data.map(() => []), z: layout.data.map(() => []) };
        for (const s of SECTORS) layout.checks[s].forEach((c, ci) => c.support.forEach((q) => checksOf[s][q].push(ci)));
        if (shot && shot.d !== d) shot = null;
        boards = decoders.map(buildBoard);
        boards.forEach(buildPaths);
        resize();
        if (reframe) { moved = false; frameBoards(); }
        writeTags();
      }
      dirty = true;
    },
    setShot(next) {
      shot = next && next.d === layout.d ? next : null;
      boards.forEach(buildPaths);
      writeTags();
      dirty = true;
    },
    setTime(t) {
      const crossed = (time >= 4.5) !== (t >= 4.5);
      time = t;
      if (crossed) writeTags();
      dirty = true;
    },
    setOptions(o) { options = o; dirty = true; },
    setView(view) {
      const dist = camera.position.distanceTo(controls.target);
      if (view === "top") camera.position.set(controls.target.x, dist, controls.target.z + 0.001);
      else { moved = false; frameBoards(); }
      controls.update();
    },
    zoom(factor) {
      const offset = camera.position.clone().sub(controls.target).multiplyScalar(factor);
      const len = Math.min(controls.maxDistance, Math.max(controls.minDistance, offset.length()));
      camera.position.copy(controls.target).add(offset.setLength(len));
      controls.update();
    },
    select(mode) { selected = mode; dirty = true; },
    snapshot() {
      update();
      renderer.render(scene, camera);
      return canvas.toDataURL("image/jpeg", 0.92);
    },
    dispose() {
      cancelAnimationFrame(raf);
      observer.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointerup", onUp);
      boards.forEach(disposeBoard);
      controls.dispose();
      renderer.dispose();
      Object.values(geo).forEach((g) => g.dispose());
      Object.values(mat).forEach((m) => m.dispose());
    },
  };
}
