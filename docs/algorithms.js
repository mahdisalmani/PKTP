// The pruning policies of src/pktp/selection.py, for the browser demo. Kept separate from the
// page so tests/check_demo.js can compare it with the Python implementation.
"use strict";

function decode(text, Type) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return Array.from(new Type(bytes.buffer));
}

function unpack(problem) {
  const n = problem.y.length, flat = decode(problem.gram, Float32Array);
  const gram = Array.from({ length: n }, () => new Array(n));
  let at = 0;
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) gram[i][j] = gram[j][i] = flat[at++];
  return { n, y: problem.y, xy: problem.xy, gram, norm: decode(problem.norm, Float64Array),
           qProbe: decode(problem.qProbe, Float64Array), qJoint: decode(problem.qJoint, Float64Array) };
}

// log Phi(x) and phi(x) / Phi(x); a continued fraction keeps the far tail accurate.
function hazard(x) {
  const logPdf = -0.5 * x * x - 0.5 * Math.log(2 * Math.PI);
  let logCdf;
  if (x < -3) {
    let f = 0;
    for (let i = 60; i > 0; i--) f = i / (-x + f);
    logCdf = logPdf - Math.log(-x + f);
  } else {                                  // Phi(x) = 1/2 + phi(x) (x + x^3/3 + x^5/15 + ...)
    let term = x, sum = x;
    for (let i = 1; i < 200; i++) sum += term *= (x * x) / (2 * i + 1);
    logCdf = Math.log(Math.min(1, 0.5 + Math.exp(logPdf) * sum));
  }
  return [logCdf, Math.exp(logPdf - logCdf)];
}

function argmax(values, taken) {
  let best = -1;
  values.forEach((v, i) => { if (!taken.has(i) && (best < 0 || v > values[best])) best = i; });
  return best;
}

function linearProbe(p, k) {
  return p.qProbe.map((q, i) => [q, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k).map(pair => pair[1]);
}

function repexp(p, k, first) {
  const K = p.gram.map((row, i) => row.map((g, j) => g * p.norm[i] * p.norm[j]));
  const taken = new Set();
  for (let step = 0; step < k; step++) {
    const j = step ? argmax(K.map((row, i) => row[i]), taken) : first;
    taken.add(j);
    const kj = K.map(row => row[j]), scale = 1 + kj[j];
    for (let a = 0; a < p.n; a++) for (let b = 0; b < p.n; b++) K[a][b] -= kj[a] * kj[b] / scale;
  }
  return Array.from(taken);
}

function pktp(p, k) {                       // unit-length h_i and the "moment" surrogate
  const site = p.qJoint.map(q => {
    const s = Math.SQRT2, x = -q / s, [logCdf, lam] = hazard(x);
    const kappa = Math.min(1 - 1e-8, Math.max(1e-8, lam * (lam + x))), shrink = 2 - kappa;
    return { m: logCdf + Math.log(s) - 0.5 * Math.log(shrink) - lam * lam / (2 * shrink),
             b: -lam * s / shrink, a: kappa / shrink };
  });
  const K = p.gram.map(row => row.slice()), u = new Array(p.n).fill(0), taken = new Set();
  for (let step = 0; step < k; step++) {
    const j = argmax(site.map(({ m, a, b }, i) => {
      const r = K[i][i], grow = 1 + a * r;
      return -(m - 0.5 * Math.log(grow)
               + (2 * b * u[i] + b * b * r - a * u[i] * u[i]) / (2 * grow));
    }), taken);
    taken.add(j);
    const { a, b } = site[j], kj = K.map(row => row[j]);
    const gain = a / (1 + a * kj[j]), uj = u[j] + b * kj[j];
    for (let x = 0; x < p.n; x++) u[x] += b * kj[x] - gain * uj * kj[x];
    for (let x = 0; x < p.n; x++) for (let z = 0; z < p.n; z++) K[x][z] -= gain * kj[x] * kj[z];
  }
  return Array.from(taken);
}

// Exact pass@k of k rollouts kept uniformly at random.
function randomPass(p, k) {
  const wrong = p.y.filter(v => !v).length;
  let miss = 1;
  for (let i = 0; i < k; i++) miss *= Math.max(0, wrong - i) / (p.n - i);
  return 1 - miss;
}

if (typeof module !== "undefined") module.exports = { unpack, linearProbe, repexp, pktp, randomPass };
