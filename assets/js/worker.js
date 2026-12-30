/* Runs the simulations off the main thread. */
importScripts('nbody.js');
const LAB = { np: 64, ng: 64, steps: 10, a0: 0.1, bins: 8 };

onmessage = ({ data: m }) => {
  if (m.type === 'field') {                  // the background: stream every snapshot as it is made
    NBody.simulate({
      np: m.np, ng: m.ng, seed: m.seed, amp: m.amp, tilt: m.tilt, steps: m.steps, a0: 0.05,
      onStep(a, x, y, i) {
        const out = new Uint16Array(x.length * 2), s = 65536 / m.ng;
        for (let k = 0; k < x.length; k++) { out[2 * k] = x[k] * s; out[2 * k + 1] = y[k] * s; }
        postMessage({ type: 'frame', job: m.job, i, a, pos: out }, [out.buffer]);
      }
    });
    postMessage({ type: 'fieldDone', job: m.job });
  }
  if (m.type === 'observe') {
    const r = NBody.simulate({ ...LAB, seed: m.seed, amp: m.amp, tilt: m.tilt });
    postMessage({ type: 'observed', job: m.job, x: r.x, y: r.y, ng: r.ng, s: NBody.logPower(r.delta, r.ng, LAB.bins) });
  }
  if (m.type === 'bank') {                   // simulate from the prior
    const u = NBody.rng(m.seed);
    for (let k = 0; k < m.count; k++) {
      const amp = m.prior.amp[0] + u() * (m.prior.amp[1] - m.prior.amp[0]);
      const tilt = m.prior.tilt[0] + u() * (m.prior.tilt[1] - m.prior.tilt[0]);
      const r = NBody.simulate({ ...LAB, seed: (u() * 4294967295) >>> 0, amp, tilt });
      postMessage({ type: 'sim', theta: [amp, tilt], s: NBody.logPower(r.delta, r.ng, LAB.bins) });
    }
  }
};
