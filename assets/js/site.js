/* Connects scroll, clock and controls to the background. */
(function () {
  'use strict';
  const $ = id => document.getElementById(id), root = document.documentElement, still = matchMedia('(prefers-reduced-motion: reduce)');
  const story = $('research'), clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), smooth = v => { v = clamp(v); return v * v * (3 - 2 * v); };

  /* The clock outside the story: forward, hold, backward, hold. The leapfrog scheme is time-reversible. */
  const LEGS = [[9, 0, 1], [6, 1, 1], [6, 1, 0], [0.8, 0, 0]]; let leg = 0, spent = 1.2;
  function clock(dt) {
    if (!Field.paused && !still.matches) { spent += dt; if (spent > LEGS[leg][0]) { spent = 0; leg = (leg + 1) % LEGS.length; } }
    const [d, a, b] = LEGS[leg], p = spent / d; return still.matches ? 1 : a + (b - a) * (1 - (1 - p) * (1 - p));
  }
  let shown = 0;
  /* The glass blurs the moving field on every frame. If frames run slow even so, the panes keep a denser tint and
     stop blurring: one decision, from the median of 30 frame intervals of the field's own clock. */
  const gaps = [];
  Field.onclock = dt => {
    if (gaps.length < 30 && root.classList.contains('blur') && !document.hidden) { gaps.push(dt); if (gaps.length === 30 && gaps.sort((a, b) => a - b)[15] > 0.025) root.classList.remove('blur'); }
    const r = story.getBoundingClientRect(), steps = story.children.length, h = r.height / steps, s = (root.clientHeight / 2 - r.top) / h;   // clientHeight ignores a phone's address bar
    const auto = clock(dt);
    if (s > -0.1 && s < steps + 0.6) {
      Field.time = s > steps ? 1 : still.matches ? (s < 1 ? 0.1 : 1) : clamp((s - 0.35) / 1.45);
      Field.posterior = still.matches ? +(s > 2.1 && s < steps) : smooth((s - 2.1) / 0.55) * (1 - smooth((s - steps - 0.05) / 0.45));
      Field.marginals = still.matches ? +(s > 3.05 && s < steps - 0.15) : smooth((s - 3.05) / 0.3) * (1 - smooth((s - steps + 0.15) / 0.25));
      leg = 1; spent = 0;                    // leave the story at the present day
    } else { Field.time = auto; Field.posterior = 0; Field.marginals = 0; }
    if (Field.a && (shown += dt) > 0.1) { shown = 0; $('z').value = Math.max(0, 1 / Field.a - 1).toFixed(1); }
  };
  if (Field.failed) document.querySelector('.plate').hidden = true;
  else { Field.oncount = n => { $('count').textContent = n.toLocaleString('en'); }; Field.oncount(Field.count); }
  if (!window.Worker) $('lab').hidden = true;  // the inference demo simulates in workers

  $('pause').hidden = still.matches; still.addEventListener('change', () => { $('pause').hidden = still.matches; });
  $('pause').onclick = e => { Field.paused = !Field.paused; e.target.textContent = Field.paused ? 'Play' : 'Pause'; e.target.setAttribute('aria-pressed', Field.paused); };
  $('reseed').onclick = () => { if (Field.seed) Field.seed((Math.random() * 4e9) >>> 0); };
  Field.onseed = () => { if (scrollY < innerHeight) { leg = 0; spent = 1.2; } };

  const dark = () => root.dataset.plate ? root.dataset.plate === 'positive' : matchMedia('(prefers-color-scheme: dark)').matches;
  const paint = () => { $('plate').textContent = dark() ? 'Light plate' : 'Dark plate'; if (Field.recolor) Field.recolor(); if (window.Lab) Lab.redraw(); if (window.SamplerDemo) SamplerDemo.redraw(); document.querySelector('meta[name=theme-color]').content = getComputedStyle(root).getPropertyValue('--glass').trim(); };
  const flip = () => { root.dataset.plate = dark() ? 'negative' : 'positive'; try { localStorage.setItem('plate', root.dataset.plate); } catch (e) {} paint(); };
  // one snapshot cross-fade (300 ms, in CSS): ground, text and particles change at the same moment; instant where unsupported
  $('plate').onclick = () => { if (document.startViewTransition && !document.hidden) document.startViewTransition(flip); else flip(); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', paint); paint();

  const BIB = JSON.parse(document.getElementById('bibtex').textContent);
  document.querySelectorAll('[data-bib]').forEach(b => {
    const now = b.querySelector('.now'); let back = 0;
    b.onclick = async () => {
      let ok = true; try { await navigator.clipboard.writeText(BIB[b.dataset.bib]); } catch (e) { ok = false; }
      now.textContent = ok ? 'Copied' : 'Copy failed'; clearTimeout(back); back = setTimeout(() => { now.textContent = 'Copy BibTeX'; }, 1600);
      $('bib-status').textContent = ok ? 'BibTeX copied.' : 'Copying failed: your browser blocked the clipboard.';
    };
  });
})();
