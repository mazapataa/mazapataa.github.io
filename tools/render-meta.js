// Favicon and Open Graph plate, both from the same run as the page background (see render-still.js).
//   node tools/render-meta.js <outdir>
// Writes <outdir>/favicon.svg: the particles of the densest halo at redshift 0, nothing invented.
// Writes <outdir>/og-plate.png: a 1200 x 630 window of the present-day plate (light plate).
// The name is set on top in tools/og.html, screenshotted at 1200 x 630, saved as assets/img/og.jpg.
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const NBody = require('../assets/js/nbody.js');
const out = process.argv[2];
if (!out) { console.error('usage: node tools/render-meta.js <outdir>'); process.exit(1); }

const run = { np: 256, ng: 512, seed: 20260905, amp: 1.05, tilt: -0.9, steps: 40, a0: 0.05 };
let X, Y;
NBody.simulate({ ...run, onStep(a, x, y, i) { if (i === run.steps) { X = Float32Array.from(x); Y = Float32Array.from(y); } } });
const N = X.length, L = run.ng;
fs.mkdirSync(out, { recursive: true });

// Favicon: count particles on a 128^2 grid, take the fullest cell, then everything within R of the
// halo's centre of mass (periodic box). Keep at most 90 grains, every k-th, so the icon stays light.
const G = 128, cnt = new Uint32Array(G * G);
for (let k = 0; k < N; k++) cnt[(Math.floor(Y[k] / L * G) % G) * G + (Math.floor(X[k] / L * G) % G)]++;
let best = 0; for (let i = 1; i < G * G; i++) if (cnt[i] > cnt[best]) best = i;
let cx = (best % G + 0.5) * L / G, cy = (Math.floor(best / G) + 0.5) * L / G;
const wrap = d => d - L * Math.round(d / L), R = 5;
for (let it = 0; it < 4; it++) {          // recentre on the centre of mass of what lies within R
  let sx = 0, sy = 0, n = 0;
  for (let k = 0; k < N; k++) { const dx = wrap(X[k] - cx), dy = wrap(Y[k] - cy); if (dx * dx + dy * dy < R * R) { sx += dx; sy += dy; n++; } }
  cx += sx / n; cy += sy / n;
}
const pts = [];
for (let k = 0; k < N; k++) { const dx = wrap(X[k] - cx), dy = wrap(Y[k] - cy); if (dx * dx + dy * dy < R * R) pts.push([dx, dy]); }
const step = Math.max(1, Math.ceil(pts.length / 90)), dots = pts.filter((_, i) => i % step === 0);
const s = 15 / R, f = v => (16 + v * s).toFixed(1);
fs.writeFileSync(path.join(out, 'favicon.svg'),
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">' +
  '<style>circle{fill:#15171a}@media (prefers-color-scheme:dark){circle{fill:#eceeea}}</style>' +
  dots.map(([x, y]) => `<circle cx="${f(x)}" cy="${f(y)}" r="1.1"/>`).join('') + '</svg>\n');
console.log('favicon:', pts.length, 'particles in the halo,', dots.length, 'drawn');

// Open Graph plate: the box is 1200 px wide, so grains keep the page's 1.45 px at 1440 px ratio.
const S = 1200, H = 630, top = 300, dot = 1.45 * S / 1440, alpha = 0.55;
const T = new Float32Array(S * H).fill(1);
for (let k = 0; k < N; k++) {
  const gx = (Math.floor(X[k] * 65536 / L) / 65536) * S, gy = (Math.floor(Y[k] * 65536 / L) / 65536) * S - top;
  const x0 = gx - dot / 2, y0 = ((gy % S) + S) % S - dot / 2;
  for (let py = Math.floor(y0); py < Math.ceil(y0 + dot); py++) for (let px = Math.floor(x0); px < Math.ceil(x0 + dot); px++) {
    if (py < 0 || py >= H) continue;
    const c = Math.max(0, Math.min(px + 1, x0 + dot) - Math.max(px, x0)) * Math.max(0, Math.min(py + 1, y0 + dot) - Math.max(py, y0));
    if (c > 0) T[py * S + ((px % S + S) % S)] *= 1 - alpha * c;
  }
}
const glass = [0xf3, 0xf4, 0xf1], ink = [0x15, 0x17, 0x1a], raw = Buffer.alloc(H * (S * 3 + 1));
for (let y = 0; y < H; y++) for (let x = 0; x < S; x++) {
  const t = T[y * S + x], o = y * (S * 3 + 1) + 1 + x * 3;
  for (let c = 0; c < 3; c++) raw[o + c] = Math.round(glass[c] * t + ink[c] * (1 - t));
}
const chunk = (type, data) => {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type), data]), crc = Buffer.alloc(4); crc.writeUInt32BE(zlib.crc32(td));
  return Buffer.concat([len, td, crc]);
};
const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(S, 0); ihdr.writeUInt32BE(H, 4); ihdr.set([8, 2, 0, 0, 0], 8);
fs.writeFileSync(path.join(out, 'og-plate.png'), Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
  chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0))]));
console.log('wrote og-plate.png');
