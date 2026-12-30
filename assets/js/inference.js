/* Inference code shared by the page and the tests: likelihood-free rejection with regression
   adjustment, and three samplers written as generators that yield one likelihood call at a time. */
(function (root) {
  'use strict';

  function solve(A, B) {                     // Gauss-Jordan, A n*n, B n*m
    const n = A.length, M = A.map((r, i) => [...r, ...B[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      const d = M[c][c];
      for (let k = c; k < M[c].length; k++) M[c][k] /= d;
      for (let r = 0; r < n; r++) if (r !== c) {
        const f = M[r][c];
        if (f) for (let k = c; k < M[c].length; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map(r => r.slice(n));
  }
  function regress(F, T, w) {                // weighted least squares with a small ridge
    const p = F[0].length, q = T[0].length;
    const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j && i ? 1e-4 * F.length : 0)));
    const B = Array.from({ length: p }, () => new Array(q).fill(0));
    F.forEach((f, n) => {
      const v = w ? w[n] : 1;
      for (let i = 0; i < p; i++) {
        for (let j = 0; j < p; j++) A[i][j] += v * f[i] * f[j];
        for (let j = 0; j < q; j++) B[i][j] += v * f[i] * T[n][j];
      }
    });
    return solve(A, B);
  }
  const apply = (f, W) => W[0].map((_, j) => f.reduce((s, v, i) => s + v * W[i][j], 0));

  /* bank: [{theta:[..], s:[..]}]. Learns a two-number summary by regression (Fearnhead & Prangle 2012),
     keeps the nearest simulations, then applies the linear adjustment of Beaumont et al. (2002). */
  function abc(bank, sObs, keep) {
    const d = sObs.length, N = bank.length;
    const mu = sObs.map((_, j) => bank.reduce((t, b) => t + b.s[j], 0) / N);
    const sd = sObs.map((_, j) => Math.sqrt(bank.reduce((t, b) => t + (b.s[j] - mu[j]) ** 2, 0) / N) || 1);
    const feat = s => { const z = s.map((v, j) => (v - mu[j]) / sd[j]); return [1, ...z, ...z.map(v => v * v)]; };
    const W = regress(bank.map(b => feat(b.s)), bank.map(b => b.theta));
    const T = bank.map(b => apply(feat(b.s), W)), t0 = apply(feat(sObs), W);
    const scale = t0.map((_, j) => {
      const m = T.reduce((s, t) => s + t[j], 0) / N;
      return Math.sqrt(T.reduce((s, t) => s + (t[j] - m) ** 2, 0) / N);
    });
    const near = T.map((t, i) => ({ i, d: Math.hypot(...t.map((v, j) => (v - t0[j]) / scale[j])) }))
      .sort((a, b) => a.d - b.d).slice(0, Math.max(12, Math.round(keep * N)));
    const h = near[near.length - 1].d * 1.0001;
    const w = near.map(n => 1 - (n.d / h) ** 2);
    const L = regress(near.map(n => [1, ...T[n.i].map((v, j) => (v - t0[j]) / scale[j])]), near.map(n => bank[n.i].theta), w);
    const samples = near.map(n => bank[n.i].theta.map((v, j) =>
      v - T[n.i].reduce((s, t, k) => s + L[k + 1][j] * (t - t0[k]) / scale[k], 0)));
    const W0 = w.reduce((a, b) => a + b, 0);
    const mean = samples[0].map((_, j) => samples.reduce((s, t, i) => s + w[i] * t[j], 0) / W0);
    const std = mean.map((m, j) => Math.sqrt(samples.reduce((s, t, i) => s + w[i] * (t[j] - m) ** 2, 0) / W0));
    return { samples, weights: w, kept: near.map(n => n.i), mean, std };
  }

  /* A curved two-parameter posterior: x ~ N(0,1), y | x ~ N(B(x^2-1), S^2), flat prior on the box. */
  const B = 0.75, S = 0.38, BOX = { x: [-3.4, 3.4], y: [-2.2, 5.2] };
  const area = (BOX.x[1] - BOX.x[0]) * (BOX.y[1] - BOX.y[0]);
  const target = {
    box: BOX, B, S,
    logL(x, y) { const r = (y - B * (x * x - 1)) / S; return -0.5 * (x * x + r * r); },
    grad(x, y) { const r = (y - B * (x * x - 1)) / (S * S); return [-x + 2 * B * x * r, -r]; },
    logZ() {                                 // brute-force grid, the reference value
      const n = 600; let s = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++)
        s += Math.exp(target.logL(BOX.x[0] + (i + 0.5) / n * (BOX.x[1] - BOX.x[0]), BOX.y[0] + (j + 0.5) / n * (BOX.y[1] - BOX.y[0])));
      return Math.log(s / (n * n));
    }
  };
  const inside = (x, y) => x > BOX.x[0] && x < BOX.x[1] && y > BOX.y[0] && y < BOX.y[1];

  const START = [-2.6, 4.4];
  function* metropolis(u, nrm, step = 0.62, start = START) {
    let [x, y] = start, l = target.logL(x, y), calls = 1, tried = 0, ok = 0;
    for (;;) {
      const X = x + step * nrm(u), Y = y + step * nrm(u), L = inside(X, Y) ? target.logL(X, Y) : -Infinity;
      calls++; tried++;
      const accept = Math.log(1 - u()) < L - l;
      if (accept) { x = X; y = Y; l = L; ok++; }
      yield { point: [x, y], proposal: [X, Y], accept, sample: true, calls, rate: ok / tried };
    }
  }
  function* hmc(u, nrm, eps = 0.17, start = START) {
    let [x, y] = start, calls = 1, tried = 0, ok = 0;
    for (;;) {
      let px = nrm(u), py = nrm(u), X = x, Y = y;
      const H0 = -target.logL(x, y) + 0.5 * (px * px + py * py), L = 8 + Math.floor(u() * 14);
      let g = target.grad(X, Y); calls++;
      for (let i = 0; i < L; i++) {
        px += eps / 2 * g[0]; py += eps / 2 * g[1]; X += eps * px; Y += eps * py;
        g = target.grad(X, Y); calls++;
        px += eps / 2 * g[0]; py += eps / 2 * g[1];
        yield { path: [X, Y], calls, rate: tried ? ok / tried : 0 };
      }
      tried++;
      const H = -target.logL(X, Y) + 0.5 * (px * px + py * py);
      const accept = inside(X, Y) && Math.log(1 - u()) < H0 - H;
      if (accept) { x = X; y = Y; ok++; }
      yield { point: [x, y], accept, sample: true, calls, rate: ok / tried };
    }
  }
  function* nested(u, nrm, nlive = 120) {
    const live = Array.from({ length: nlive }, () => {
      const x = BOX.x[0] + u() * (BOX.x[1] - BOX.x[0]), y = BOX.y[0] + u() * (BOX.y[1] - BOX.y[0]);
      return { x, y, l: target.logL(x, y) };
    });
    let calls = nlive, Z = 0, i = 0, tried = 0, ok = 0, step = 1;
    for (;;) {
      let k = 0;
      for (let j = 1; j < nlive; j++) if (live[j].l < live[k].l) k = j;
      const dead = live[k], X0 = Math.exp(-i / nlive), X1 = Math.exp(-(i + 1) / nlive);
      Z += Math.exp(dead.l) * (X0 - X1); i++;
      const rest = X1 * live.reduce((s, p) => s + Math.exp(p.l), 0) / nlive;
      // replace the worst point: a short random walk that stays above its likelihood
      let q = { ...live[(k + 1 + Math.floor(u() * (nlive - 1))) % nlive] }, moved = 0;
      for (let t = 0; t < 24; t++) {
        const x = q.x + step * nrm(u), y = q.y + step * nrm(u); calls++; tried++;
        const l = inside(x, y) ? target.logL(x, y) : -Infinity;
        if (l > dead.l) { q = { x, y, l }; moved++; ok++; }
      }
      step *= Math.exp((moved / 24 - 0.4) / 3); step = Math.min(step, 3);
      live[k] = q;
      const done = rest < 0.01 * Z;
      yield { dead: [dead.x, dead.y], w: Math.exp(dead.l) * (X0 - X1), live, sample: true, calls, rate: ok / tried, logZ: Math.log(Z + rest), done };
      if (done) return;
    }
  }

  /* Effective sample size of one chain: n / tau, with the integrated autocorrelation time
     tau = 1 + 2 sum_{k=1..M} rho_k and Sokal's automatic window, the smallest M with M >= c tau(M), c = 5
     (as in emcee). rho_k is the normalised autocovariance of the mean-subtracted chain. */
  function ess(chain, c = 5) {
    const n = chain.length; if (n < 20) return { tau: NaN, ess: 0, ok: false };
    let m = 0; for (let i = 0; i < n; i++) m += chain[i]; m /= n;
    const d = new Float64Array(n); let v = 0; for (let i = 0; i < n; i++) { d[i] = chain[i] - m; v += d[i] * d[i]; }
    if (!v) return { tau: NaN, ess: 0, ok: false };
    let tau = 1;
    for (let k = 1; k < n / 2; k++) {
      let s = 0; for (let i = 0; i + k < n; i++) s += d[i] * d[i + k];
      tau += 2 * s / v;
      if (k >= c * tau) return { tau, ess: n / tau, ok: true };
    }
    return { tau, ess: n / tau, ok: false };   // window never closed: chain too short to trust
  }
  /* Kish's effective sample size of weighted samples: (sum w)^2 / sum w^2. */
  function kish(w) { let a = 0, b = 0; for (const x of w) { a += x; b += x * x; } return b ? a * a / b : 0; }

  root.Inference = { abc, target, metropolis, hmc, nested, ess, kish, START };
  if (typeof module !== 'undefined') module.exports = root.Inference;
})(typeof self !== 'undefined' ? self : globalThis);
