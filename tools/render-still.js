// Renders the present-day plate of the background simulation as PNG, for the no-WebGL / no-JavaScript fallback.
//   node tools/render-still.js <outdir> 1400
//   cwebp -m 6 -pass 10 -size 115000 <outdir>/plate-negative.png -o assets/img/plate-negative.webp  (same for positive)
// Same run as the page on a large screen: 256^2 particles, mesh 512, seed 20260905, amp 1.05, tilt -0.9, 40 steps
// from a = 0.05. Grains are squares with alpha 0.55, blended as in field.js; drift and scroll offset are zero.
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const NBody = require('../assets/js/nbody.js');
const out = process.argv[2], S = +(process.argv[3] || 1400);
if (!out) { console.error('usage: node tools/render-still.js <outdir> [size]'); process.exit(1); }

const run = { np: 256, ng: 512, seed: 20260905, amp: 1.05, tilt: -0.9, steps: 40, a0: 0.05 };
let X, Y;
NBody.simulate({ ...run, onStep(a, x, y, i) { if (i === run.steps) { X = Float32Array.from(x); Y = Float32Array.from(y); } } });

// The page draws grains of 1.45 CSS px when the plate is 1440 px wide; keep that ratio.
const dot = 1.45 * S / 1440, alpha = 0.55;
const T = new Float32Array(S * S).fill(1);  // transmittance: equal colours blended with ONE, ONE_MINUS_SRC_ALPHA
for (let k = 0; k < X.length; k++) {
  // worker: Uint16 of x * 65536 / ng; shader: fract(...) * side, the grain centred on that point
  const cx = (Math.floor(X[k] * 65536 / run.ng) / 65536) * S, cy = (Math.floor(Y[k] * 65536 / run.ng) / 65536) * S;
  const x0 = cx - dot / 2, y0 = cy - dot / 2;
  for (let py = Math.floor(y0); py < Math.ceil(y0 + dot); py++) for (let px = Math.floor(x0); px < Math.ceil(x0 + dot); px++) {
    const c = Math.max(0, Math.min(px + 1, x0 + dot) - Math.max(px, x0)) * Math.max(0, Math.min(py + 1, y0 + dot) - Math.max(py, y0));
    if (c <= 0) continue;
    const i = ((py % S + S) % S) * S + ((px % S + S) % S);   // the box is periodic
    T[i] *= 1 - alpha * c;
  }
}

function png(file, glass, ink) {
  const raw = Buffer.alloc(S * (S * 3 + 1));
  for (let y = 0; y < S; y++) {
    raw[y * (S * 3 + 1)] = 0;
    for (let x = 0; x < S; x++) {
      const t = T[y * S + x], o = y * (S * 3 + 1) + 1 + x * 3;
      for (let c = 0; c < 3; c++) raw[o + c] = Math.round(glass[c] * t + ink[c] * (1 - t));
    }
  }
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]), crc = Buffer.alloc(4); crc.writeUInt32BE(zlib.crc32(td));
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(S, 0); ihdr.writeUInt32BE(S, 4); ihdr.set([8, 2, 0, 0, 0], 8);
  fs.writeFileSync(file, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw, { level: 9 })), chunk('IEND', Buffer.alloc(0))]));
  console.log('wrote', file);
}
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
fs.mkdirSync(out, { recursive: true });
png(path.join(out, 'plate-negative.png'), hex('#f8f9fa'), hex('#a50d22'));  // light: crimson grains on clear glass
png(path.join(out, 'plate-positive.png'), hex('#0c0d0f'), hex('#eceeea'));  // dark: the same plate as a positive
