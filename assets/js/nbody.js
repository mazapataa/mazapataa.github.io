/* Two-dimensional particle-mesh gravity in comoving coordinates.
   Same scheme as a cosmological PM code, one dimension down:
   Gaussian initial conditions -> Zel'dovich displacements -> kick-drift-kick leapfrog in the
   scale factor a, with forces from an FFT Poisson solve on a periodic mesh.
   Works in a worker, in the page and in Node. */
(function (root) {
  'use strict';

  function rng(seed) {                       // mulberry32
    let s = seed >>> 0;
    return function () {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(u) {
    return Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  }

  /* In-place complex 2D FFT, n a power of two. The inverse divides by n^2. */
  function makeFFT(n) {
    const bits = Math.log2(n), rev = new Uint32Array(n);
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r;
    }
    for (let i = 0; i < n / 2; i++) {
      cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n);
    }
    function line(re, im, o, sign) {
      for (let i = 0; i < n; i++) {
        const j = rev[i];
        if (j > i) {
          let t = re[o + i]; re[o + i] = re[o + j]; re[o + j] = t;
          t = im[o + i]; im[o + i] = im[o + j]; im[o + j] = t;
        }
      }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let i = 0; i < n; i += size) {
          for (let k = 0, w = 0; k < half; k++, w += step) {
            const a = o + i + k, b = a + half, c = cos[w], s = sign * sin[w];
            const xr = re[b] * c - im[b] * s, xi = re[b] * s + im[b] * c;
            re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
          }
        }
      }
    }
    function transpose(m) {
      for (let y = 0; y < n; y++) for (let x = y + 1; x < n; x++) {
        const t = m[y * n + x]; m[y * n + x] = m[x * n + y]; m[x * n + y] = t;
      }
    }
    return function (re, im, inverse) {
      const sign = inverse ? 1 : -1;
      for (let pass = 0; pass < 2; pass++) {
        for (let y = 0; y < n; y++) line(re, im, y * n, sign);
        transpose(re); transpose(im);
      }
      if (inverse) { const f = 1 / (n * n); for (let i = 0; i < n * n; i++) { re[i] *= f; im[i] *= f; } }
    };
  }
  const plans = {};
  const fft = n => plans[n] || (plans[n] = makeFFT(n));
  const freq = (i, n) => (i <= n / 2 ? i : i - n);

  /* Flat LCDM background. f(a) = 1 / (a^2 H a^-1) in units of H0, as in Kravtsov's PM notes. */
  function background(Om) {
    const f = a => 1 / Math.sqrt((Om + (1 - Om) * a * a * a) / a);
    const E = a => Math.sqrt(Om / (a * a * a) + 1 - Om);
    const raw = a => {
      const N = 400; let s = 0;
      for (let i = 0; i < N; i++) { const x = (i + 0.5) / N * a; s += Math.pow(x * E(x), -3); }
      return E(a) * s * a / N;
    };
    const n1 = raw(1), D = a => raw(a) / n1;
    return { f, D, dD: a => (D(a * 1.001) - D(a * 0.999)) / (0.002 * a) };
  }

  /* o: np (particles per side), ng (mesh per side), seed, amp, tilt, steps, a0, Om, cut, onStep(a,x,y,i) */
  function simulate(o) {
    const np = o.np, ng = o.ng, n2 = np * np, g2 = ng * ng, Om = o.Om || 0.3;
    const steps = o.steps, a0 = o.a0 || 0.05, m0 = 6, cut = o.cut || np / 5;
    const bg = background(Om), u = rng(o.seed), cell = ng / np;

    // Displacement field: psi_k = i k / k^2 * delta_k. Both components share one inverse FFT.
    const wr = new Float64Array(n2), wi = new Float64Array(n2);
    for (let i = 0; i < n2; i++) wr[i] = normal(u);
    fft(np)(wr, wi, false);
    const c0 = o.amp * np / (Math.sqrt(2 * Math.PI) * m0), kf = 2 * Math.PI / ng;
    for (let y = 0; y < np; y++) for (let x = 0; x < np; x++) {
      const i = y * np + x, mx = freq(x, np), my = freq(y, np), m2 = mx * mx + my * my;
      if (!m2 || x === np / 2 || y === np / 2) { wr[i] = wi[i] = 0; continue; }
      const m = Math.sqrt(m2);
      const T = c0 * Math.pow(m / m0, o.tilt / 2) * Math.exp(-0.5 * (m / cut) * (m / cut));
      const qx = mx / (m2 * kf) * T, qy = my / (m2 * kf) * T, r = wr[i], s = wi[i];
      // (i qx d) + i (i qy d) = i qx d - qy d
      wr[i] = -qx * s - qy * r; wi[i] = qx * r - qy * s;
    }
    fft(np)(wr, wi, true);

    const X = new Float32Array(n2), Y = new Float32Array(n2), U = new Float32Array(n2), V = new Float32Array(n2);
    const D0 = bg.D(a0), mom = a0 * a0 * bg.dD(a0) / bg.f(a0);
    const wrap = v => { v %= ng; return v < 0 ? v + ng : v; };
    for (let i = 0; i < n2; i++) {
      X[i] = wrap(((i % np) + 0.5) * cell + D0 * wr[i]);
      Y[i] = wrap((((i / np) | 0) + 0.5) * cell + D0 * wi[i]);
      U[i] = mom * wr[i]; V[i] = mom * wi[i];
    }

    const re = new Float64Array(g2), im = new Float64Array(g2), mask = ng - 1, F = fft(ng);
    function deposit() {                     // cloud-in-cell overdensity
      const w = g2 / n2;
      re.fill(-1); im.fill(0);
      for (let i = 0; i < n2; i++) {
        const ix = X[i] | 0, iy = Y[i] | 0, dx = X[i] - ix, dy = Y[i] - iy;
        const x0 = ix & mask, x1 = (ix + 1) & mask, y0 = (iy & mask) * ng, y1 = ((iy + 1) & mask) * ng;
        re[y0 + x0] += w * (1 - dx) * (1 - dy); re[y0 + x1] += w * dx * (1 - dy);
        re[y1 + x0] += w * (1 - dx) * dy; re[y1 + x1] += w * dx * dy;
      }
    }
    function kick(a, da) {                   // p += f(a) g da, with laplacian(phi) = 1.5 Om delta / a
      deposit(); F(re, im, false);
      const A = 1.5 * Om / a;
      for (let y = 0; y < ng; y++) for (let x = 0; x < ng; x++) {
        const i = y * ng + x, mx = freq(x, ng), my = freq(y, ng), m2 = mx * mx + my * my;
        if (!m2 || x === ng / 2 || y === ng / 2) { re[i] = im[i] = 0; continue; }
        // g_k = i k / k^2 * A * delta_k, both components packed as g_x + i g_y
        const qx = A * mx / (m2 * kf), qy = A * my / (m2 * kf), r = re[i], s = im[i];
        re[i] = -qx * s - qy * r; im[i] = qx * r - qy * s;
      }
      F(re, im, true);
      const h = bg.f(a) * da;
      for (let i = 0; i < n2; i++) {
        const ix = X[i] | 0, iy = Y[i] | 0, dx = X[i] - ix, dy = Y[i] - iy;
        const x0 = ix & mask, x1 = (ix + 1) & mask, y0 = (iy & mask) * ng, y1 = ((iy + 1) & mask) * ng;
        const a00 = (1 - dx) * (1 - dy), a10 = dx * (1 - dy), a01 = (1 - dx) * dy, a11 = dx * dy;
        U[i] += h * (re[y0 + x0] * a00 + re[y0 + x1] * a10 + re[y1 + x0] * a01 + re[y1 + x1] * a11);
        V[i] += h * (im[y0 + x0] * a00 + im[y0 + x1] * a10 + im[y1 + x0] * a01 + im[y1 + x1] * a11);
      }
    }
    function drift(a, da) {
      const h = bg.f(a) * da / (a * a);
      for (let i = 0; i < n2; i++) { X[i] = wrap(X[i] + h * U[i]); Y[i] = wrap(Y[i] + h * V[i]); }
    }
    const da = (1 - a0) / steps;
    if (o.onStep) o.onStep(a0, X, Y, 0);
    for (let s = 0; s < steps; s++) {
      const a = a0 + s * da;
      kick(a, da / 2); drift(a + da / 2, da); kick(a + da, da / 2);
      if (o.onStep) o.onStep(a + da, X, Y, s + 1);
    }
    deposit();
    return { x: X, y: Y, delta: re, ng };
  }

  /* log10 power in nb logarithmic bins of |m| between 1 and ng/2.5 */
  function logPower(delta, ng, nb) {
    const re = Float64Array.from(delta), im = new Float64Array(ng * ng);
    fft(ng)(re, im, false);
    const top = Math.log(ng / 2.5), P = new Float64Array(nb), N = new Float64Array(nb);
    for (let y = 0; y < ng; y++) for (let x = 0; x < ng; x++) {
      const mx = freq(x, ng), my = freq(y, ng), m = Math.hypot(mx, my);
      if (m < 1) continue;
      const b = Math.floor(Math.log(m) / top * nb);
      if (b < 0 || b >= nb) continue;
      const i = y * ng + x; P[b] += re[i] * re[i] + im[i] * im[i]; N[b]++;
    }
    return Array.from(P, (p, i) => Math.log10(p / (N[i] || 1) / (ng * ng) + 1e-12));
  }

  root.NBody = { rng, normal, fft, background, simulate, logPower };
  if (typeof module !== 'undefined') module.exports = root.NBody;
})(typeof self !== 'undefined' ? self : globalThis);
