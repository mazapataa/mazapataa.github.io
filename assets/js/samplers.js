/* Three real samplers on the same curved posterior, drawn as they work. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id), T = Inference.target, c = $('chain'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const INFO = {
    metropolis: ['Proposes a random step and accepts it with probability min(1, posterior ratio); with a uniform prior that is the likelihood ratio. Simple, but it moves in small steps, so neighbouring samples are strongly correlated.', 'Likelihood calls', 24],
    hmc: ['Draws a random momentum and follows a Hamiltonian trajectory in the potential −ln posterior with leapfrog steps, then accepts or rejects the end point. It moves far across the posterior, at the price of one gradient per step.', 'Gradient calls', 60],
    nested: ['Starts from 120 points drawn from the uniform prior and repeatedly replaces the lowest-likelihood point with a new one above that likelihood. The shrinking prior volume gives the Bayesian evidence, the number used to compare models.', 'Likelihood calls', 24]
  };
  const NAME = { metropolis: 'Metropolis', hmc: 'Hamiltonian', nested: 'Nested sampling' };
  const WARM = 0.1, LONG = { metropolis: 100000, hmc: 20000 };   // warm-up fraction; length of the measured continuation
  let kind = 'hmc', gen, pts, path, last, n, on = !still.matches, seen = false, debt = 0, prev = 0, ended = false, seed = 1;
  let start = Inference.START.slice(), perK = null, drag = null, longJob = 0, tellWhenMeasured = false;
  const best = {}, ref = T.logZ(), status = $('s-status');
  const fmt = v => v.toLocaleString('en');

  let timer = 0;
  const announce = (text, delay = 0) => { clearTimeout(timer); timer = setTimeout(() => { status.textContent = ''; requestAnimationFrame(() => { status.textContent = text; }); }, delay); };
  const where = () => `x = ${start[0].toFixed(2)}, y = ${start[1].toFixed(2)}`;
  const mcmc = () => kind !== 'nested';

  function reset(tell, measureIt = true) {
    const s = seed++;
    gen = kind === 'nested' ? Inference.nested(NBody.rng(s), NBody.normal) : Inference[kind](NBody.rng(s), NBody.normal, undefined, start);
    pts = []; path = []; last = null; n = 0; ended = false; perK = null; longJob++;
    $('sdesc').textContent = INFO[kind][0] + (mcmc() ? ' Drag on the plot, or press Random start, to choose where the chain begins.' : '');
    $('k2').textContent = INFO[kind][1]; $('k3').textContent = kind === 'nested' ? 'Log evidence' : 'Accepted';
    $('srandom').hidden = !mcmc(); c.classList.toggle('drag', mcmc());
    c.setAttribute('aria-label', `${NAME[kind]} sampling a curved two-parameter posterior` + (mcmc() ? `, started from ${where()}` : ''));
    if (still.matches) for (let i = 0; i < 4000; i++) step();
    label(); draw();
    tellWhenMeasured = tell;
    if (measureIt) measure(kind, s, start.slice());
  }
  function step() {
    if (ended) return;
    const r = gen.next(); if (r.done) { ended = true; return; }
    const v = r.value; last = v;
    if (v.path) { path.push(v.path); return; }
    n++;
    if (v.dead) { pts.push(v.dead); if (v.done) ended = true; }
    else { pts.push(v.point); if (kind === 'hmc') path = [v.point]; else { path.push(v.point); if (path.length > 40) path.shift(); } }
    if (pts.length > 3000) pts.shift();
  }
  /* Effective samples per 1,000 calls, measured on a long continuation of the run on screen: same seed, same start.
     The visible run is too short for an honest autocorrelation time. Computed in chunks, so the page never stalls. */
  function measure(k, s, st) {
    const job = longJob;
    const done = v => {
      if (job !== longJob) return;
      perK = v; if (v !== null) best[k] = v; compare(); label();
      if (tellWhenMeasured) announce((k === 'nested' ? 'Nested sampling started from 120 points drawn from the prior.' : `${NAME[k]} started from ${where()}.`) +
        (v === null ? '' : ` ${Math.round(v)} effective samples per 1,000 ${k === 'hmc' ? 'gradient' : 'likelihood'} calls.`), 150);
    };
    if (k === 'nested') { const w = []; let v; for (v of Inference.nested(NBody.rng(s), NBody.normal)) w.push(v.w); return done(1000 * Inference.kish(w) / v.calls); }
    const ns = LONG[k], g = Inference[k](NBody.rng(s), NBody.normal, undefined, st), xs = new Float64Array(ns), ys = new Float64Array(ns);
    let i = 0, lastV;
    (function chunk() {
      if (job !== longJob) return;
      for (const stop = Math.min(ns, i + 10000); i < stop;) { const v = g.next().value; if (v.sample) { xs[i] = v.point[0]; ys[i] = v.point[1]; lastV = v; i++; } }
      if (i < ns) return setTimeout(chunk, 0);
      const w0 = Math.floor(ns * WARM), a = Inference.ess(xs.subarray(w0)), b = Inference.ess(ys.subarray(w0)), kept = ns - w0;
      done(a.ok && b.ok && kept >= 50 * Math.max(a.tau, b.tau) ? 1000 * Math.min(a.ess, b.ess) / lastV.calls : null);
    })();
  }
  function compare() {
    $('scompare').textContent = 'Effective samples per 1,000 calls in your runs: ' +
      ['metropolis', 'hmc', 'nested'].map(k => `${NAME[k]} ${best[k] === undefined ? '–' : Math.round(best[k])}`).join(' · ') + '.';
  }
  function label() {
    $('n1').textContent = fmt(n); $('n2').textContent = fmt(last ? last.calls : 0);
    $('n3').textContent = !last ? '0' : kind === 'nested' ? (ended ? last.logZ.toFixed(2) : '…') : Math.round(last.rate * 100) + '%';
    $('n4').textContent = perK === null ? '…' : Math.round(perK);
    $('srun').textContent = ended ? 'Finished' : on ? 'Pause' : 'Run'; $('srun').disabled = ended;
    if (ended && kind === 'nested' && !$('sdesc').dataset.done) {
      const text = `Done. This run gives a log evidence of ${last.logZ.toFixed(2)} for the uniform prior on the plotted box; a brute-force grid gives ${ref.toFixed(2)}. Start again and the answer will scatter a little, by about 0.13.`;
      $('sdesc').textContent = text; $('sdesc').dataset.done = 1;
      announce(`Nested sampling finished. Log evidence ${last.logZ.toFixed(2)}, grid ${ref.toFixed(2)}` + (perK === null ? '.' : `, ${Math.round(perK)} effective samples per 1,000 likelihood calls.`));
    }
    if (!ended) delete $('sdesc').dataset.done;
  }
  const X = (x, w) => (x - T.box.x[0]) / (T.box.x[1] - T.box.x[0]) * w, Y = (y, h) => h - (y - T.box.y[0]) / (T.box.y[1] - T.box.y[0]) * h;
  function draw() {
    const d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight; if (!w) return;
    if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
    const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
    const ink = css('--ink'), mark = css('--mark');
    g.strokeStyle = css('--soft'); g.lineWidth = 1.25;          // 68.3% and 95% contours are exact for this target
    for (const r of [1.515, 2.448]) { g.beginPath(); for (let i = 0; i <= 160; i++) { const t = i / 160 * 2 * Math.PI, x = r * Math.cos(t), y = T.B * (x * x - 1) + T.S * r * Math.sin(t); i ? g.lineTo(X(x, w), Y(y, h)) : g.moveTo(X(x, w), Y(y, h)); } g.stroke(); }
    g.fillStyle = kind === 'nested' ? ink : mark; g.globalAlpha = kind === 'nested' ? 0.28 : 0.45;
    for (const q of pts) { g.beginPath(); g.arc(X(q[0], w), Y(q[1], h), 2, 0, 7); g.fill(); }
    g.globalAlpha = 1;
    if (kind === 'nested') { if (last) { g.fillStyle = mark; for (const q of last.live) { g.beginPath(); g.arc(X(q.x, w), Y(q.y, h), 3.4, 0, 7); g.fill(); } } }
    else {
      g.strokeStyle = ink; g.lineWidth = 1.5; g.beginPath(); g.arc(X(start[0], w), Y(start[1], h), 9, 0, 7); g.stroke();   // the start, draggable
      if (path.length) {
        g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); path.forEach((q, i) => i ? g.lineTo(X(q[0], w), Y(q[1], h)) : g.moveTo(X(q[0], w), Y(q[1], h))); g.stroke();
        const q = path[path.length - 1]; g.fillStyle = ink; g.beginPath(); g.arc(X(q[0], w), Y(q[1], h), 6, 0, 7); g.fill();
      }
    }
  }
  function loop(t) {
    requestAnimationFrame(loop); const dt = Math.min((t - prev) / 1000, 0.05); prev = t;
    if (!on || !seen || ended || drag !== null) return;
    debt += dt * INFO[kind][2] * (kind === 'hmc' ? 1 : 2.5); if (debt < 1) return;
    while (debt >= 1) { step(); debt--; } label(); draw();
  }

  /* drag the start of Metropolis or Hamiltonian; the canvas alone takes the gesture (touch-action in CSS) */
  const inBox = (v, lo, hi) => Math.min(hi - 0.05, Math.max(lo + 0.05, v));
  const toData = e => { const r = c.getBoundingClientRect();
    return [inBox(T.box.x[0] + (e.clientX - r.left) / r.width * (T.box.x[1] - T.box.x[0]), ...T.box.x), inBox(T.box.y[1] - (e.clientY - r.top) / r.height * (T.box.y[1] - T.box.y[0]), ...T.box.y)]; };
  c.addEventListener('pointerdown', e => {
    if (!mcmc() || drag !== null) return;
    drag = e.pointerId; c.setPointerCapture(e.pointerId); start = toData(e); reset(false, false); e.preventDefault();
  });
  c.addEventListener('pointermove', e => { if (e.pointerId === drag) { start = toData(e); reset(false, false); } });
  const end = e => { if (e.pointerId !== drag) return; drag = null; seed--; reset(true); };   // same seed: the run on screen continues
  c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
  $('srandom').onclick = () => {
    start = [T.box.x[0] + 0.2 + Math.random() * (T.box.x[1] - T.box.x[0] - 0.4), T.box.y[0] + 0.2 + Math.random() * (T.box.y[1] - T.box.y[0] - 0.4)];
    reset(true);
  };

  document.querySelectorAll('.seg button[data-s]').forEach(b => b.onclick = () => {
    if (b.getAttribute('aria-disabled') === 'true') return;
    kind = b.dataset.s; document.querySelectorAll('.seg button[data-s]').forEach(o => { if (o.getAttribute('aria-disabled') !== 'true') o.setAttribute('aria-pressed', o === b); });
    on = !still.matches || on; reset(true);
  });
  $('srun').onclick = () => { on = !on; label(); announce(on ? `${NAME[kind]} running.` : `${NAME[kind]} paused at ${fmt(n)} samples.`); };
  $('sreset').onclick = () => reset(true);
  const io = new IntersectionObserver(e => { seen = e[0].isIntersecting; }); io.observe(c);
  const ro = new ResizeObserver(draw); ro.observe(c);
  window.SamplerDemo = { redraw: draw }; compare(); reset(false); requestAnimationFrame(loop);
})();
