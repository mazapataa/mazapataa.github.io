/* Three real samplers on the same curved posterior, drawn as they work. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id), T = Inference.target, c = $('chain'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const INFO = {
    metropolis: ['Takes a random step, then accepts or refuses it by comparing likelihoods. Simple, but it wanders, so neighbouring samples are nearly copies.', 'Likelihood calls', 6],
    hmc: ['Gives the point a push and follows its orbit through the potential. Each leap crosses the posterior, at the price of a gradient at every step of the way.', 'Gradient calls', 60],
    nested: ['Starts from the whole prior and repeatedly replaces the worst point with a better one. The shrinking cloud also measures the evidence, which is what compares models.', 'Likelihood calls', 24]
  };
  let kind = 'hmc', gen, pts, path, last, n, on = !still.matches, seen = false, debt = 0, prev = 0, ended = false, seed = 1;
  const ref = T.logZ();
  function reset() {
    gen = Inference[kind](NBody.rng(seed++), NBody.normal); pts = []; path = []; last = null; n = 0; ended = false;
    $('sdesc').textContent = INFO[kind][0]; $('k2').textContent = INFO[kind][1]; $('k3').textContent = kind === 'nested' ? 'Log evidence' : 'Accepted';
    if (still.matches) for (let i = 0; i < 4000; i++) step();
    label(); draw();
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
  function label() {
    $('n1').textContent = n.toLocaleString('en'); $('n2').textContent = (last ? last.calls : 0).toLocaleString('en');
    $('n3').textContent = !last ? '0' : kind === 'nested' ? (ended ? last.logZ.toFixed(2) : '…') : Math.round(last.rate * 100) + '%';
    $('srun').textContent = ended ? 'Finished' : on ? 'Pause' : 'Run'; $('srun').disabled = ended;
    if (ended) $('sdesc').textContent = `Done. This run gives a log evidence of ${last.logZ.toFixed(2)}; a brute-force grid gives ${ref.toFixed(2)}. Start again and the answer will scatter a little, by about 0.13.`;
  }
  function draw() {
    const d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight; if (!w) return;
    if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
    const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
    const X = x => (x - T.box.x[0]) / (T.box.x[1] - T.box.x[0]) * w, Y = y => h - (y - T.box.y[0]) / (T.box.y[1] - T.box.y[0]) * h;
    const ink = css('--ink'), mark = css('--mark');
    g.strokeStyle = css('--soft'); g.lineWidth = 1.25;          // 68% and 95% contours are exact for this target
    for (const r of [1.515, 2.448]) { g.beginPath(); for (let i = 0; i <= 160; i++) { const t = i / 160 * 2 * Math.PI, x = r * Math.cos(t), y = T.B * (x * x - 1) + T.S * r * Math.sin(t); i ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y)); } g.stroke(); }
    g.fillStyle = kind === 'nested' ? ink : mark; g.globalAlpha = kind === 'nested' ? 0.28 : 0.45;
    for (const q of pts) { g.beginPath(); g.arc(X(q[0]), Y(q[1]), 2, 0, 7); g.fill(); }
    g.globalAlpha = 1;
    if (kind === 'nested') { if (last) { g.fillStyle = mark; for (const q of last.live) { g.beginPath(); g.arc(X(q.x), Y(q.y), 3.4, 0, 7); g.fill(); } } }
    else if (path.length) {
      g.strokeStyle = ink; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); path.forEach((q, i) => i ? g.lineTo(X(q[0]), Y(q[1])) : g.moveTo(X(q[0]), Y(q[1]))); g.stroke();
      const q = path[path.length - 1]; g.fillStyle = ink; g.beginPath(); g.arc(X(q[0]), Y(q[1]), 6, 0, 7); g.fill();
    }
  }
  function loop(t) {
    requestAnimationFrame(loop); const dt = Math.min((t - prev) / 1000, 0.05); prev = t;
    if (!on || !seen || ended) return;
    debt += dt * INFO[kind][2] * (kind === 'hmc' ? 1 : 2.5); if (debt < 1) return;
    while (debt >= 1) { step(); debt--; } label(); draw();
  }
  document.querySelectorAll('.seg button').forEach(b => b.onclick = () => {
    kind = b.dataset.s; document.querySelectorAll('.seg button').forEach(o => o.setAttribute('aria-pressed', o === b)); on = !still.matches || on; reset();
  });
  $('srun').onclick = () => { on = !on; label(); }; $('sreset').onclick = reset;
  const io = new IntersectionObserver(e => { seen = e[0].isIntersecting; }); io.observe(c);
  const ro = new ResizeObserver(draw); ro.observe(c);
  window.SamplerDemo = { redraw: draw }; reset(); requestAnimationFrame(loop);
})();
