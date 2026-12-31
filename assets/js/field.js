/* The page background. One set of particles, two roles:
   - under gravity: snapshots of the N-body run, computed once in a worker and interpolated on the GPU;
   - under a posterior: every particle is a Hamiltonian Monte Carlo walker, moved by the same leapfrog step.
   Text blocks marked data-clear push the particles out, so words always sit on clean ground.
   Safety: without WebGL or workers, and while a lost context comes back, <html> gets .no-field and CSS shows
   a still plate rendered from the same simulation (tools/render-still.js). */
(function () {
  'use strict';
  const root = document.documentElement, canvas = document.getElementById('field'), axes = document.getElementById('axes');
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const Field = window.Field = { time: 0, posterior: 0, marginals: 0, paused: false, ready: false, onclock: null, cost: 0, count: 0 };
  const gl = window.Worker ? canvas.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: false }) : null;
  if (!gl) { Field.failed = window.Worker ? 'webgl' : 'worker'; root.classList.add('no-field'); canvas.remove(); axes.remove(); return; }
  /* The glass panes blur the field only where it is drawn by graphics hardware (site.css); drawn in software, every frame would be slow. */
  { const x = gl.getExtension('WEBGL_debug_renderer_info'), name = String(gl.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    if (!/swiftshader|llvmpipe|software|basic render/i.test(name)) root.classList.add('blur'); }

  const MAX_N = 65536, STEPS = 40, FRAMES = STEPS + 1, RECTS = 12, BUDGET_MS = 8, WINDOW = 60;
  let seedNow = 20260905;

  /* ---- particle count: a class from screen size and cores, recomputed only when the class changes ---- */
  const classify = () => Math.min(innerWidth, root.clientHeight) < 600 || (navigator.hardwareConcurrency || 4) < 4 ? 'small' : 'large';
  let cls = '', small = false, NP = 0, N = 0, stride = 1, halved = false, booted = false;

  const VS = `
    attribute vec2 A, B, H; attribute float R;
    uniform float t, m, side, size, lens; uniform vec2 view, shift, pc, ps, mouse;
    uniform vec4 rect[${RECTS}];
    varying float v; varying float k;
    void main() {
      vec2 g = fract(A + (fract(B - A + 0.5) - 0.5) * t + shift / side) * side + (view - side) * 0.5;
      k = smoothstep(0.0, 1.0, clamp(m * 1.6 - R * 0.6, 0.0, 1.0));
      vec2 p = mix(g, pc + H * ps, k);
      vec2 d = p - mouse; float r = length(d) + 0.001;           // thin lens: primary image of each particle
      p = mouse + d / r * 0.5 * (r + sqrt(r * r + 4.0 * lens * lens));
      v = 1.0;
      for (int i = 0; i < ${RECTS}; i++) {
        vec2 q = abs(p - rect[i].xy) - rect[i].zw;
        float e = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
        v *= smoothstep(0.0, 1.0, (e - 4.0) / 34.0 - R * R * 2.6);   // each grain keeps its own distance
      }
      gl_Position = vec4(p.x / view.x * 2.0 - 1.0, 1.0 - p.y / view.y * 2.0, 0.0, 1.0);
      gl_PointSize = size;
    }`;
  const FS = `
    precision mediump float; varying float v; varying float k;
    uniform vec3 ink, mark; uniform float alpha;
    void main() { float a = alpha * v; if (a < 0.004) discard; gl_FragColor = vec4(mix(ink, mark, k) * a, a); }`;

  /* ---- GL objects: made at start and again after a lost context comes back ---- */
  let loc = {}, lA, lB, lH, lR, bufH = null, bufR = null, live = null, next = null, scale = [], lost = false;
  function initGL() {
    const prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
      const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) console.error(gl.getShaderInfoLog(s));
      gl.attachShader(prog, s);
    }
    gl.linkProgram(prog); gl.useProgram(prog);
    loc = {};
    for (const n of ['t', 'm', 'side', 'size', 'lens', 'view', 'shift', 'pc', 'ps', 'mouse', 'ink', 'mark', 'alpha']) loc[n] = gl.getUniformLocation(prog, n);
    loc.rect = gl.getUniformLocation(prog, 'rect[0]');
    const at = n => { const l = gl.getAttribLocation(prog, n); gl.enableVertexAttribArray(l); return l; };
    lA = at('A'); lB = at('B'); lH = at('H'); lR = at('R');
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    live = next = null; Field.ready = false;
    uploadWalkers();
  }
  function uploadWalkers() {
    if (bufH) { gl.deleteBuffer(bufH); gl.deleteBuffer(bufR); }
    bufH = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bufH); gl.bufferData(gl.ARRAY_BUFFER, q, gl.DYNAMIC_DRAW);
    bufR = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, bufR); gl.bufferData(gl.ARRAY_BUFFER, rnd, gl.STATIC_DRAW);
  }

  /* ---- gravity: snapshots from the worker. A new seed while one is running ends that run. ---- */
  const workerURL = document.body.dataset.worker;
  let worker = null, job = 0, busy = false, quiet = false;
  Field.cancelled = 0;
  function startWorker() { worker = new Worker(workerURL); worker.onmessage = receive; }
  const newSet = () => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, N * 4 * FRAMES, gl.STATIC_DRAW); return { b, n: 0 }; };
  function run(seed, silent) {
    seedNow = seed; job++;
    if (busy) { worker.terminate(); startWorker(); Field.cancelled++; }
    busy = false;
    if (lost) return;                        // the restore handler starts it again with seedNow
    if (next && next !== live) gl.deleteBuffer(next.b);
    next = newSet(); quiet = !!silent; busy = true;
    worker.postMessage({ type: 'field', job, np: NP, ng: NP * 2, seed, amp: small ? 0.95 : 1.05, tilt: -0.9, steps: STEPS });
  }
  Field.seed = seed => run(seed, false);
  function receive({ data: d }) {
    if (d.job !== job || lost) return;
    if (d.type === 'frame') {
      gl.bindBuffer(gl.ARRAY_BUFFER, next.b); gl.bufferSubData(gl.ARRAY_BUFFER, d.i * N * 4, d.pos);
      next.n = d.i + 1; scale[d.i] = d.a;
      if (!live && d.i === 1) { live = next; Field.ready = true; }
    } else if (d.type === 'fieldDone') {
      busy = false;
      if (live && live !== next) gl.deleteBuffer(live.b);
      live = next; next = null; Field.ready = true; if (Field.onseed && !quiet) Field.onseed();
    }
  }

  /* ---- posterior: one HMC walker per particle ---- */
  const T = Inference.target, EPS = 0.07;
  let u, q, p, q0, E0, left, rnd, gx;
  const energy = i => { const x = q[2 * i], y = q[2 * i + 1], r = (y - T.B * (x * x - 1)) / T.S; return 0.5 * (x * x + r * r + p[2 * i] ** 2 + p[2 * i + 1] ** 2); };
  const refresh = i => {
    p[2 * i] = gx[(u() * 4096) | 0]; p[2 * i + 1] = gx[(u() * 4096) | 0];
    q0[2 * i] = q[2 * i]; q0[2 * i + 1] = q[2 * i + 1]; E0[i] = energy(i); left[i] = 30 + u() * 50;
  };
  function makeWalkers() {
    u = NBody.rng(4);
    q = new Float32Array(N * 2); p = new Float32Array(N * 2); q0 = new Float32Array(N * 2); E0 = new Float32Array(N); left = new Uint8Array(N); rnd = new Float32Array(N);
    gx = new Float32Array(4096); for (let i = 0; i < 4096; i++) gx[i] = NBody.normal(u);
    for (let i = 0; i < N; i++) {            // exact draws, so the walkers start in equilibrium
      const x = NBody.normal(u); q[2 * i] = x; q[2 * i + 1] = T.B * (x * x - 1) + T.S * NBody.normal(u);
      rnd[i] = u(); refresh(i); left[i] = 1 + u() * 70;
    }
  }
  function moveWalkers() {                   // with stride 2 only the drawn half is moved
    const s2 = 1 / (T.S * T.S), b = T.B, h = EPS / 2, st = stride;
    for (let i = 0, j = 0; i < N; i += st, j += 2 * st) {
      let x = q[j], y = q[j + 1], r = (y - b * (x * x - 1)) * s2, px = p[j] + h * (-x + 2 * b * x * r), py = p[j + 1] - h * r;
      x += EPS * px; y += EPS * py; r = (y - b * (x * x - 1)) * s2;
      p[j] = px + h * (-x + 2 * b * x * r); p[j + 1] = py - h * r; q[j] = x; q[j + 1] = y;
      if (!--left[i]) {
        if (Math.log(1 - u()) > E0[i] - energy(i)) { q[j] = q0[j]; q[j + 1] = q0[j + 1]; }
        refresh(i);
      }
    }
  }

  function setClass(c) {
    cls = c; small = c === 'small';
    NP = Math.min(small ? 128 : 256, Math.sqrt(MAX_N) | 0); N = NP * NP;
    makeWalkers(); setCount(); costs.length = 0;
    if (!booted) return;
    if (!lost) {
      if (live) gl.deleteBuffer(live.b);
      if (next && next !== live) gl.deleteBuffer(next.b);
      live = next = null; Field.ready = false; uploadWalkers();
    }
    run(seedNow, true);
  }
  function setCount() { Field.count = N / stride; if (Field.oncount) Field.oncount(Field.count); }

  /* ---- layout. The canvas is 100lvh tall in CSS, so a phone's address bar does not resize it. ---- */
  let W = 0, Ht = 0, dpr = 0, rects = [], pc = [0, 0], ps = [1, 1];
  const blocks = [...document.querySelectorAll('[data-clear]')];
  function measure() {
    rects = blocks.map(e => { const r = e.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + scrollY + r.height / 2, w: r.width / 2, h: r.height / 2 }; });
  }
  function resize() {
    const w = root.clientWidth, h = canvas.clientHeight, d = Math.min(devicePixelRatio || 1, 2);
    if (w !== W || h !== Ht || d !== dpr) {
      W = w; Ht = h; dpr = d;
      for (const c of [canvas, axes]) { c.width = W * dpr; c.height = Ht * dpr; }
      const wide = W > 760, s = wide ? Math.min(W * 0.075, Ht * 0.095) : Math.min(W * 0.115, Ht * 0.062);
      pc = wide ? [W * 0.68, Ht * 0.60] : [W * 0.5 - s * 0.65, Ht * 0.36]; ps = [s, -s];
    }
    const c = classify(); if (c !== cls) setClass(c);
    measure();
  }

  let colors;
  Field.recolor = function () {
    const probe = document.createElement('i'); document.body.append(probe);
    const get = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map(n => n / 255); };
    colors = { ink: get('--grain'), mark: get('--grain-mark'), axes: get('--ink') }; probe.remove();
  };

  /* ---- pointer as a gravitational lens, on a spring ---- */
  const mouse = { x: -999, y: -999, tx: -999, ty: -999, on: 0, to: 0 };
  if (matchMedia('(hover: hover) and (pointer: fine)').matches) {
    addEventListener('pointermove', e => { if (mouse.to === 0 && mouse.on < 0.05) { mouse.x = e.clientX; mouse.y = e.clientY; } mouse.tx = e.clientX; mouse.ty = e.clientY; mouse.to = 1; }, { passive: true });
    root.addEventListener('pointerleave', () => { mouse.to = 0; });
  }

  /* ---- live marginal histograms ---- */
  const ctx = axes.getContext('2d'), NB = 56, hx = new Float32Array(NB), hy = new Float32Array(NB);
  function drawMarginals(o) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, Ht);
    if (o < 0.01) return;
    const X = [-3, 3], Y = [-1.9, 4.7], cx = new Float32Array(NB), cy = new Float32Array(NB), g = still.matches ? 1 : 0.12;
    for (let i = 0; i < N; i += 2) {         // even particles: the ones that move when the count is halved
      const a = ((q[2 * i] - X[0]) / (X[1] - X[0]) * NB) | 0, b = ((q[2 * i + 1] - Y[0]) / (Y[1] - Y[0]) * NB) | 0;
      if (a >= 0 && a < NB) cx[a]++; if (b >= 0 && b < NB) cy[b]++;
    }
    const mx = N / 2 * 0.4 * 6 / NB, my = Math.max(...cy);
    const px = x => pc[0] + x * ps[0], py = y => pc[1] + y * ps[1], h = Math.abs(ps[1]) * 1.5;
    ctx.globalAlpha = o; ctx.lineWidth = 2; ctx.lineJoin = 'round';
    ctx.strokeStyle = `rgb(${colors.axes.map(c => c * 255)})`;
    ctx.beginPath();
    for (let i = 0; i < NB; i++) { hx[i] += (cx[i] / mx - hx[i]) * g; const x = px(X[0] + (i + 0.5) / NB * (X[1] - X[0])), y = py(-2.1) + h * (1 - hx[i]) ; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.beginPath();
    for (let i = 0; i < NB; i++) { hy[i] += (cy[i] / my - hy[i]) * g; const y = py(Y[0] + (i + 0.5) / NB * (Y[1] - Y[0])), x = px(3.1) + h * 0.8 * hy[i]; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke(); ctx.globalAlpha = 1;
  }

  /* ---- the 12 data-clear blocks nearest the viewport ---- */
  const rectArr = new Float32Array(RECTS * 4);
  let nearest = [];
  function clearRects() {
    const cy = scrollY + Ht / 2, cx = W / 2, cand = [];
    for (const r of rects) {
      if (Math.abs(r.y - cy) >= Ht / 2 + r.h + 60) continue;
      cand.push([Math.hypot(Math.max(Math.abs(r.x - cx) - r.w, 0), Math.max(Math.abs(r.y - cy) - r.h, 0)), r]);
    }
    if (cand.length > RECTS) cand.sort((a, b) => a[0] - b[0]);
    nearest = cand.slice(0, RECTS).map(c => c[1]);
    rectArr.fill(0); for (let k = 0; k < RECTS; k++) rectArr[4 * k] = rectArr[4 * k + 1] = -9999;
    nearest.forEach((r, k) => rectArr.set([r.x, r.y - scrollY, r.w, r.h], 4 * k));
    return rectArr;
  }

  /* ---- cost: if the median of 60 frames is over 8 ms, draw half the particles, once ---- */
  const costs = [];
  function account(ms) {
    Field.cost = ms;
    if (halved || !live) return;
    costs.push(ms); if (costs.length > WINDOW) costs.shift();
    if (costs.length < WINDOW) return;
    const m = costs.slice().sort((a, b) => a - b)[WINDOW / 2];
    if (m > BUDGET_MS) { halved = true; stride = 2; setCount(); }
  }

  /* ---- frame loop, stopped while the tab is hidden or the context is lost ---- */
  let prev = 0, drift = 0, time = 0, post = 0, marg = 0, lensNow = 0, raf = 0;
  function draw(now) {
    raf = requestAnimationFrame(draw); const t0 = performance.now();
    const dt = prev < 0 ? 0 : Math.min((now - prev) / 1000 || 0, 0.25); prev = now;
    if (Field.onclock) Field.onclock(dt);
    const ease = still.matches ? 1 : 1 - Math.exp(-dt * 7);
    time += (Field.time - time) * ease; post += (Field.posterior - post) * ease; marg += (Field.marginals - marg) * ease;
    if (!live) return;
    const moving = !still.matches && !Field.paused;
    if (moving) { drift += dt * 5; if (post > 0.002) { moveWalkers(); gl.bindBuffer(gl.ARRAY_BUFFER, bufH); gl.bufferSubData(gl.ARRAY_BUFFER, 0, q); } }
    const e = 1 - Math.exp(-dt * 9);
    mouse.x += (mouse.tx - mouse.x) * e; mouse.y += (mouse.ty - mouse.y) * e; mouse.on += (mouse.to - mouse.on) * e * 0.5;

    const f = Math.min(Math.max(time, 0) * STEPS, Math.max(live.n - 1, 1) - 0.0001), i = Math.max(0, Math.floor(f));
    Field.a = scale[i] + ((scale[i + 1] || scale[i]) - scale[i]) * (f - i); Field.post = post;
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.bindBuffer(gl.ARRAY_BUFFER, live.b);
    gl.vertexAttribPointer(lA, 2, gl.UNSIGNED_SHORT, true, 4 * stride, i * N * 4);
    gl.vertexAttribPointer(lB, 2, gl.UNSIGNED_SHORT, true, 4 * stride, (i + 1) * N * 4);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufH); gl.vertexAttribPointer(lH, 2, gl.FLOAT, false, 8 * stride, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufR); gl.vertexAttribPointer(lR, 1, gl.FLOAT, false, 4 * stride, 0);
    gl.uniform4fv(loc.rect, clearRects());
    const side = Math.max(W, Ht);
    lensNow = still.matches ? 0 : 62 * mouse.on * (1 - post);
    gl.uniform1f(loc.t, f - i); gl.uniform1f(loc.m, post); gl.uniform1f(loc.side, side);
    gl.uniform1f(loc.size, (small ? 1.5 : side > 1700 ? 1.8 : 1.45) * dpr);
    gl.uniform1f(loc.lens, lensNow);
    gl.uniform2f(loc.view, W, Ht); gl.uniform2f(loc.shift, drift, -scrollY * 0.12);
    gl.uniform2f(loc.pc, pc[0], pc[1]); gl.uniform2f(loc.ps, ps[0], ps[1]); gl.uniform2f(loc.mouse, mouse.x, mouse.y);
    gl.uniform3fv(loc.ink, colors.ink); gl.uniform3fv(loc.mark, colors.mark);
    gl.uniform1f(loc.alpha, 0.55 - 0.3 * post);
    gl.drawArrays(gl.POINTS, 0, N / stride);
    drawMarginals(marg); account(performance.now() - t0);
  }
  function start() { if (!raf && !document.hidden && !lost) { prev = -1; raf = requestAnimationFrame(draw); } }
  function stop() { cancelAnimationFrame(raf); raf = 0; costs.length = 0; }
  document.addEventListener('visibilitychange', () => { document.hidden ? stop() : start(); });

  /* ---- a lost context: show the still plate, then rebuild everything with the same seed ---- */
  canvas.addEventListener('webglcontextlost', ev => {
    ev.preventDefault(); lost = true; stop();
    if (busy) { worker.terminate(); startWorker(); busy = false; job++; }
    live = next = null; bufH = bufR = null; Field.ready = false;
    root.classList.add('no-field');
  });
  canvas.addEventListener('webglcontextrestored', () => {
    lost = false; initGL(); run(seedNow, true);
    root.classList.remove('no-field'); start();
  });

  /* for checks in the browser; costs nothing */
  Field.state = () => ({ cls, np: NP, count: N / stride, halved, drift, lens: lensNow, time, near: nearest.length,
    nearest: nearest.map(r => blocks[rects.indexOf(r)]), seed: seedNow, running: busy, looping: !!raf, lost, W, H: Ht, pc: pc.slice(), side: Math.max(W, Ht) });

  startWorker();
  Field.recolor();
  resize();                                  // picks the class and makes the walkers
  initGL(); booted = true;
  run(seedNow, false);                       // as in the prototype, the first run resets the clock when done
  new ResizeObserver(resize).observe(document.body); addEventListener('resize', resize);
  if (document.fonts) document.fonts.ready.then(measure);
  start();
})();
