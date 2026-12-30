/* Infer a universe: likelihood-free inference with simulations made in the visitor's browser. */
(function () {
  'use strict';
  if (!window.Worker) return;                // no workers: site.js hides this section
  const $ = id => document.getElementById(id), COUNT = 480, PRIOR = { amp: [0.5, 1.5], tilt: [-2, 0] };
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const bank = []; let obs = null, seed = 7, job = 0, running = false, busy = false, again = false, result = null, touched = false;
  /* the verdict is the canvas's text equivalent; the status line announces it once things settle */
  let timer = 0;
  const say = t => { if ($('verdict').textContent !== t) $('verdict').textContent = t; };
  const announce = (t, delay = 700) => { clearTimeout(timer); timer = setTimeout(() => { const s = $('lab-status'); s.textContent = ''; requestAnimationFrame(() => { s.textContent = t; }); }, delay); };
  const eye = new Worker(document.body.dataset.worker);
  eye.onmessage = ({ data }) => { busy = false; if (data.job === job) { obs = data; infer(); } if (again) { again = false; observe(); } };
  const theta = () => [+$('amp').value, +$('tilt').value];
  function observe() {
    const [amp, tilt] = theta(); $('ampv').value = amp.toFixed(2); $('tiltv').value = tilt.toFixed(2);
    job++; if (busy) { again = true; return; }
    busy = true; eye.postMessage({ type: 'observe', job, seed, amp, tilt });
  }
  function fit(c) {
    const d = Math.min(devicePixelRatio || 1, 2), w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
    const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h];
  }
  function draw() {
    if (obs) {
      const [g, w] = fit($('obs')); g.fillStyle = css('--ink'); g.globalAlpha = 0.8;
      const s = w / obs.ng, r = Math.max(1.2, w / 300);
      for (let i = 0; i < obs.x.length; i++) g.fillRect(obs.x[i] * s, obs.y[i] * s, r, r);
    }
    const [g, w, h] = fit($('post')), L = 64, B = 46, R = 8, T = 8, ink = css('--ink'), soft = css('--soft'), mark = css('--mark');
    const X = v => L + (v - PRIOR.amp[0]) / (PRIOR.amp[1] - PRIOR.amp[0]) * (w - L - R);
    const Y = v => h - B - (v - PRIOR.tilt[0]) / (PRIOR.tilt[1] - PRIOR.tilt[0]) * (h - B - T);
    g.font = '14px "Public Sans", sans-serif'; g.fillStyle = soft; g.strokeStyle = css('--line'); g.lineWidth = 1;
    g.strokeRect(L, T, w - L - R, h - B - T);
    g.textAlign = 'center'; for (const v of [0.5, 0.75, 1, 1.25, 1.5]) g.fillText(v, Math.min(X(v), w - R - 9), h - B + 18);
    g.fillText('Ripple strength', (L + w - R) / 2, h - 6);
    g.textAlign = 'right'; for (const v of [-2, -1.5, -1, -0.5, 0]) g.fillText(v, L - 7, Math.min(Math.max(Y(v) + 5, 16), h - B - 3));   // -2 stays clear of the x labels
    g.save(); g.translate(14, (T + h - B) / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.fillText('Scale tilt', 0, 0); g.restore();
    g.save(); g.beginPath(); g.rect(L, T, w - L - R, h - B - T); g.clip();
    g.fillStyle = ink; g.globalAlpha = 0.3; for (const b of bank) { g.beginPath(); g.arc(X(b.theta[0]), Y(b.theta[1]), 2.2, 0, 7); g.fill(); }
    if (result) { g.fillStyle = mark; result.samples.forEach((s, i) => { g.globalAlpha = 0.25 + 0.65 * result.weights[i]; g.beginPath(); g.arc(X(s[0]), Y(s[1]), 3.6, 0, 7); g.fill(); }); }
    g.restore(); g.globalAlpha = 1;
    const [a, t] = theta(), x = X(a), y = Y(t);
    for (const [c, l] of [[css('--glass'), 6], [ink, 2.5]]) { g.strokeStyle = c; g.lineWidth = l; g.beginPath(); g.moveTo(x - 11, y); g.lineTo(x + 11, y); g.moveTo(x, y - 11); g.lineTo(x, y + 11); g.stroke(); }
    g.textAlign = x > w - 110 ? 'right' : 'left'; g.font = '600 14px "Public Sans", sans-serif'; g.fillStyle = ink; g.strokeStyle = css('--glass'); g.lineWidth = 5; g.lineJoin = 'round';
    const lx = x + (x > w - 110 ? -15 : 15), ly = y < 40 ? y + 22 : y - 9; g.strokeText('Your choice', lx, ly); g.fillText('Your choice', lx, ly);
  }
  function infer() {
    if (obs && bank.length >= 120) result = Inference.abc(bank, obs.s, 0.2);
    if (bank.length >= COUNT && result) {
      const [a, t] = theta(), m = result.mean, s = result.std, off = Math.max(Math.abs(a - m[0]) / s[0], Math.abs(t - m[1]) / s[1]);
      say(`From the pattern alone (posterior mean ± standard deviation): strength ${m[0].toFixed(2)} ± ${s[0].toFixed(2)}, tilt ${m[1].toFixed(2)} ± ${s[1].toFixed(2)}. ` +
        (off < 1 ? 'Both of your numbers are within one sigma.' : off < 2 ? 'Your numbers are within two sigma, as chance allows.' : 'One of them is more than two sigma off. It happens: try other ripples.') +
        ' Move the sliders: the same simulations answer for any universe.');
      announce($('verdict').textContent);
    } else if (!bank.length && touched) {
      const [a, t] = theta();
      say(`Your universe now has strength ${a.toFixed(2)} and tilt ${t.toFixed(2)}. Press “Run 480 simulations” to see whether the final pattern alone gives these numbers back.`);
      announce($('verdict').textContent);
    }
    draw();
  }
  $('run').onclick = () => {
    if (running) return; running = true; bank.length = 0; result = null; $('run').disabled = true;
    say('Each grey point is one simulated universe, its two numbers drawn from the uniform priors.'); announce('Running 480 simulations.', 0);
    const n = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)); let queued = false;
    for (let i = 0; i < n; i++) {
      const w = new Worker(document.body.dataset.worker), count = COUNT / n;
      let got = 0;
      w.onmessage = ({ data }) => {
        bank.push(data); if (++got === count) w.terminate();
        if (queued) return; queued = true;
        requestAnimationFrame(() => {
          queued = false; const done = bank.length >= COUNT;
          if (!done) $('run').textContent = `${bank.length} of ${COUNT}`;
          infer();
          if (done) { running = false; $('run').disabled = false; $('run').textContent = 'Run 480 new simulations'; if (document.activeElement === document.body) $('run').focus({ preventScroll: true }); }   // the disabled button dropped keyboard focus
        });
      };
      w.postMessage({ type: 'bank', seed: (Math.random() * 4e9) >>> 0, count, prior: PRIOR });
    }
  };
  $('obsseed').onclick = () => { seed = (Math.random() * 4e9) >>> 0; touched = true; observe(); };
  $('amp').oninput = $('tilt').oninput = () => { touched = true; observe(); };
  const ro = new ResizeObserver(draw); ro.observe($('post'));
  window.Lab = { redraw: draw }; observe();
})();
