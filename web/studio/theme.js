// Dark and light themes. The page chrome follows CSS tokens (style.css, :root[data-theme]); the
// canvases cannot read CSS, so their colours live here and the views redraw when the theme changes.
const KEY = 'lidmas-theme';
const PAL = {
  dark: {
    bloom: true,
    scene: 0x070a0f, slab: 0x161c27, line: 0x6c7789, tile: 0x3a4454, plateX: 0x6b3214, plateZ: 0x16337a, bead: 0xffffff,
    stack: { bg: 0x070a0f, slab: 0x18202e, slabOpacity: 0.55, xIdle: 0x4a2412, zIdle: 0x13285c, xPath: 0xffb27a, zPath: 0x8fbcff, meas: 0xffffff },
    flat: { bg: '#070a0f', board: '#131924', boardLine: '#232c3b', lattice: 'rgba(108, 119, 137, 0.38)', xIdle: '#5a2c14', zIdle: '#16306e', xPath: '#ffb27a', zPath: '#8fbcff', tile: [58, 68, 84], bead: '#ffffff' },
  },
  light: {
    bloom: false,
    scene: 0xf3f5f8, slab: 0xd3d9e3, line: 0x6f7a8c, tile: 0x9aa5b8, plateX: 0xe89f6e, plateZ: 0x7fa3ec, bead: 0x111827,
    stack: { bg: 0xf3f5f8, slab: 0xc3ccda, slabOpacity: 0.45, xIdle: 0xf0c3a5, zIdle: 0xb5caf4, xPath: 0xb84a0c, zPath: 0x1d4fb0, meas: 0x111827 },
    flat: { bg: '#f3f5f8', board: '#ffffff', boardLine: '#d5dbe5', lattice: 'rgba(91, 102, 120, 0.35)', xIdle: '#f2c4a6', zIdle: '#b3c9f5', xPath: '#b84a0c', zPath: '#1d4fb0', tile: [196, 204, 217], bead: '#111827' },
  },
};
let name = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
const subs = [];
export const theme = () => PAL[name];
export const themeName = () => name;
export const onTheme = (f) => { subs.push(f); };
export function setTheme(next, save = true) {
  name = next === 'light' ? 'light' : 'dark';
  document.documentElement.dataset.theme = name;
  if (save) try { localStorage.setItem(KEY, name); } catch { /* private window: the choice lasts for this visit */ }
  subs.forEach((f) => f(PAL[name], name));
}
