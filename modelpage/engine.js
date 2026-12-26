'use strict';
// Runs a model described by convert.py. No libraries, no network. Every op takes an array and returns an array.

const Engine = (() => {
  const { exp, log, sqrt, abs, fround, tanh } = Math;
  const sum = a => { let s = 0; for (const v of a) s += v; return s; };
  const best = a => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
  const sigmoid = z => 1 / (1 + exp(-z));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => exp(v - m)), s = sum(e); return e.map(v => v / s); };
  const share = p => { const s = sum(p); return s ? p.map(v => v / s) : p.map(() => 1 / p.length); };
  const missing = v => v === null || v === undefined || Number.isNaN(v);

  const LINK = {
    id: z => z,
    sign: z => [-z[0], z[0]],
    exp: z => z.map(exp),
    logistic: z => z.map(sigmoid),
    sigmoid: z => { const p = sigmoid(z[0]); return [1 - p, p]; },
    sigmoid2: z => { const p = sigmoid(2 * z[0]); return [1 - p, p]; },
    softmax,
    // Very sure scores all round to the same probability, so keep the highest one in front.
    ovr: z => { const p = share(z.map(sigmoid)); p[best(z)] *= 1 + 2 * Number.EPSILON; return p; },
  };

  const MAPS = {
    log, exp, sqrt, tanh, log1p: Math.log1p, log2: Math.log2, log10: Math.log10, expm1: Math.expm1, cbrt: Math.cbrt,
    absolute: abs, sin: Math.sin, cos: Math.cos, tan: Math.tan, square: v => v * v, negative: v => -v, reciprocal: v => 1 / v,
  };

  const ACT = { identity: v => v, logistic: sigmoid, tanh, relu: v => v > 0 ? v : 0 };

  const dot = (w, x) => { let s = 0; for (let j = 0; j < w.length; j++) if (w[j] !== 0) s += w[j] * x[j]; return s; };

  function leaf(tree, x, f32, lt) {
    let i = 0;
    while (tree.f[i] >= 0) {
      let v = x[tree.f[i]];
      let left;
      if (missing(v)) left = tree.m ? tree.m[i] : 0;
      else { if (f32) v = fround(v); left = lt ? v < tree.t[i] : v <= tree.t[i]; }
      i = left ? tree.l[i] : tree.r[i];
    }
    return tree.v[tree.t[i]];
  }

  // --- Text, matching scikit-learn's word splitting -------------------------------------------

  function tokens(n, text) {
    text = String(text ?? '');
    if (n.lower) text = text.toLowerCase();
    if (n.accents) {
      text = text.normalize('NFKD').replace(/\p{M}/gu, '');
      if (n.accents === 'ascii') text = text.replace(/[^\x00-\x7f]/g, '');
    }
    const [lo, hi] = n.n, out = [];
    if (n.by === 'word') {
      n.stopSet ||= new Set(n.stop);
      const words = (text.match(/[\p{L}\p{N}_]{2,}/gu) || []).filter(w => !n.stopSet.has(w));
      for (let k = lo; k <= hi; k++) for (let i = 0; i + k <= words.length; i++) out.push(words.slice(i, i + k).join(' '));
      return out;
    }
    text = text.replace(/\s\s+/g, ' ');
    if (n.by === 'char') {
      const c = [...text];
      for (let k = lo; k <= hi; k++) for (let i = 0; i + k <= c.length; i++) out.push(c.slice(i, i + k).join(''));
      return out;
    }
    for (const word of text.split(/\s+/).filter(Boolean)) {
      const c = [' ', ...word, ' '];
      for (let k = lo; k <= hi; k++) {
        out.push(c.slice(0, k).join(''));
        let i = 0;
        while (i + k < c.length) { i++; out.push(c.slice(i, i + k).join('')); }
        if (i === 0) break; // a word shorter than k counts once
      }
    }
    return out;
  }

  function weigh(n, v) {
    if (n.sub) v = v.map(c => c ? log(c) + 1 : 0);
    if (n.idf) v = v.map((c, i) => c * n.idf[i]);
    return n.norm ? OPS.norm({ p: n.norm }, v) : v;
  }

  // --- Support vector machines ----------------------------------------------------------------

  function kernels(n, x) {
    return n.sv.map(s => {
      if (n.kernel === 'rbf') { let d = 0; for (let j = 0; j < s.length; j++) d += (s[j] - x[j]) ** 2; return exp(-n.g * d); }
      let k = 0; for (let j = 0; j < s.length; j++) k += s[j] * x[j];
      return n.kernel === 'linear' ? k : n.kernel === 'poly' ? (n.g * k + n.c0) ** n.d : tanh(n.g * k + n.c0);
    });
  }

  const OPS = {
    pipe: (n, x) => { for (const s of n.steps) x = run(s, x); return x; },
    columns: (n, x) => n.parts.flatMap(p => {
      const cols = p.cols ? p.cols.map(i => x[i]) : x;
      const y = p.do ? run(p.do, cols) : cols;
      return !p.w || p.w === 1 ? y : y.map(v => v * p.w);
    }),
    take: (n, x) => n.i.map(i => x[i]),
    scale: (n, x) => x.map((v, i) => (missing(v) ? NaN : (v - n.c[i]) / n.s[i])),
    diag: (n, x) => x.map((v, i) => {
      if (missing(v)) return NaN;
      v = v * n.a[i] + n.b[i];
      return n.lo === null ? v : Math.min(n.hi, Math.max(n.lo, v));
    }),
    affine: (n, x) => n.rows.map((r, i) => { let s = n.b[i]; for (const [j, a] of r) s += a * (missing(x[j]) ? NaN : x[j]); return s; }),
    impute: (n, x) => {
      const gone = v => (n.miss === null ? missing(v) : v === n.miss);
      return [...n.keep.map((i, k) => (gone(x[i]) ? n.fill[k] : x[i])), ...n.flags.map(i => (gone(x[i]) ? 1 : 0))];
    },
    table: (n, x) => {
      const y = n.base.slice();
      n.cols.forEach((c, j) => {
        const v = missing(x[j]) ? null : x[j];
        c.index ||= new Map(c.keys.map((k, i) => [typeof k + k, i]));
        const add = c.add[c.index.get(typeof v + v)] ?? c.other;
        if (!add) throw new Error('Unknown choice: ' + v);
        for (const [i, d] of add) y[i] = d === null ? NaN : y[i] + d;
      });
      return y;
    },
    map: (n, x) => x.map(MAPS[n.f]),
    above: (n, x) => x.map(v => (v > n.t ? 1 : 0)),
    poly: (n, x) => n.terms.map(t => { let p = 1; for (const [j, k] of t) p *= x[j] ** k; return p; }),
    power: (n, x) => x.map((v, i) => {
      const l = n.l[i];
      if (n.box) return l === 0 ? log(v) : (v ** l - 1) / l;
      if (v >= 0) return l === 0 ? Math.log1p(v) : ((v + 1) ** l - 1) / l;
      return l === 2 ? -Math.log1p(-v) : -(((1 - v) ** (2 - l) - 1) / (2 - l));
    }),
    bins: (n, x) => n.edges.flatMap((e, j) => {
      let b = 0;
      while (b < e.length - 2 && x[j] >= e[b + 1]) b++;
      return n.hot ? e.slice(1).map((_, i) => (i === b ? 1 : 0)) : [b];
    }),
    norm: (n, x) => {
      const s = n.p === 'l2' ? sqrt(sum(x.map(v => v * v))) : n.p === 'l1' ? sum(x.map(abs)) : Math.max(...x.map(abs));
      return s ? x.map(v => v / s) : x;
    },
    text: (n, x) => {
      n.index ||= new Map(n.words.map((w, i) => [w, i]));
      const v = new Array(n.words.length).fill(0);
      for (const t of tokens(n, x[0])) { const i = n.index.get(t); if (i !== undefined) v[i]++; }
      return weigh(n, n.binary ? v.map(c => (c ? 1 : 0)) : v);
    },
    tfidf: (n, x) => weigh(n, x),

    linear: (n, x) => LINK[n.link](n.W.map((w, k) => n.b[k] + dot(w, x))),
    quad: (n, x) => LINK[n.link](n.m.map((m, k) => {
      let d = 0;
      for (let j = 0; j < m.length; j++) d += ((x[j] - m[j]) * n.a[k][j]) ** 2;
      return n.c[k] - d / 2;
    })),
    trees: (n, x) => {
      const got = n.trees.map(t => leaf(t, x, n.f32, n.lt));
      if (n.how === 'mean') {
        if (!Array.isArray(got[0])) return [sum(got) / got.length];
        return got[0].map((_, k) => sum(got.map(g => g[k])) / got.length);
      }
      const raw = n.init.slice();
      got.forEach((v, i) => { raw[n.group ? n.group[i] : i % n.k] += n.rate * v; });
      return LINK[n.link](raw);
    },
    svm: (n, x) => {
      const k = kernels(n, x);
      if (!n.n) return [dot(n.dual[0], k) + n.b[0]];
      const start = n.n.map((_, i) => sum(n.n.slice(0, i))), votes = n.n.map(() => 0);
      let p = 0;
      for (let i = 0; i < n.n.length; i++) for (let j = i + 1; j < n.n.length; j++) {
        let d = n.b[p++];
        for (let s = 0; s < n.n[i]; s++) d += n.dual[j - 1][start[i] + s] * k[start[i] + s];
        for (let s = 0; s < n.n[j]; s++) d += n.dual[i][start[j] + s] * k[start[j] + s];
        votes[d > 0 ? i : j]++;
      }
      return votes;
    },
    knn: (n, x) => {
      const near = n.X.map((r, i) => {
        let d = 0;
        for (let j = 0; j < r.length; j++) { const a = abs(r[j] - x[j]); d = n.p === 0 ? Math.max(d, a) : d + a ** n.p; }
        return [n.p === 0 ? d : d ** (1 / n.p), i];
      }).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, n.k);
      const exact = near.some(([d]) => d === 0);
      const w = near.map(([d]) => (!n.far ? 1 : exact ? (d === 0 ? 1 : 0) : 1 / d));
      if (!n.classes) return [sum(near.map(([, i], q) => n.y[i] * w[q])) / sum(w)];
      const votes = new Array(n.classes).fill(0);
      near.forEach(([, i], q) => { votes[n.y[i]] += w[q]; });
      return share(votes);
    },
    mlp: (n, x) => {
      n.W.forEach((W, l) => {
        x = W.map((w, k) => dot(w, x) + n.b[l][k]);
        if (l < n.W.length - 1) x = x.map(ACT[n.act]);
      });
      return LINK[n.link](x);
    },
    const: n => n.v,
    average: (n, x) => {
      const got = n.parts.map((p, i) => run(p, n.cols ? n.cols[i].map(c => x[c]) : x)), w = sum(n.w);
      return got[0].map((_, k) => sum(got.map((g, i) => g[k] * n.w[i])) / w);
    },
    vote: (n, x) => {
      let votes = null;
      n.parts.forEach((p, i) => {
        const y = run(p, n.cols ? n.cols[i].map(c => x[c]) : x);
        votes ||= y.map(() => 0);
        votes[best(y)] += n.w[i];
      });
      return share(votes);
    },
    stack: (n, x) => {
      const y = n.parts.flatMap(p => {
        const o = run(p.do, x);
        return p.take === 'best' ? [best(o)] : p.take === 'last' ? [o[o.length - 1]] : o;
      });
      return run(n.final, n.pass ? [...y, ...x] : y);
    },
    ada: (n, x) => {
      const got = n.parts.map(p => run(p, x)), w = sum(n.w), K = n.classes;
      if (K) {
        const d = new Array(K).fill(0);
        got.forEach((g, i) => { const b = best(g); for (let k = 0; k < K; k++) d[k] += (k === b ? n.w[i] : -n.w[i] / (K - 1)) / w; });
        return softmax(d.map(v => v / (K - 1)));
      }
      const order = got.map((g, i) => [g[0], i]).sort((a, b) => a[0] - b[0]);
      let c = 0;
      for (const [v, i] of order) { c += n.w[i]; if (c >= 0.5 * w) return [v]; }
      return [order[order.length - 1][0]];
    },
    ovr: (n, x) => {
      const p = n.parts.map(q => { const o = run(q, x); return o[o.length - 1]; });
      if (p.length === 1) return n.out === 'proba' ? [1 - p[0], p[0]] : [-p[0], p[0]];
      return n.out === 'proba' ? share(p) : p;
    },
    calibrated: (n, x) => {
      const all = n.parts.map(p => {
        const o = run(p.do, x), one = p.curves.length === 1;
        const y = p.curves.map((c, k) => {
          let v = one ? o[o.length - 1] : o[k];
          if (c.logit) { v = Math.min(1 - Number.EPSILON, Math.max(Number.EPSILON, v)); v = log(v / (1 - v)); }
          if (!c.x) return sigmoid(-(c.a * v + c.b));
          if (v <= c.x[0]) return c.y[0];
          for (let i = 1; i < c.x.length; i++) if (v <= c.x[i]) return c.y[i - 1] + (c.y[i] - c.y[i - 1]) * (v - c.x[i - 1]) / (c.x[i] - c.x[i - 1]);
          return c.y[c.y.length - 1];
        });
        return one ? [1 - y[0], y[0]] : share(y);
      });
      return all[0].map((_, k) => sum(all.map(a => a[k])) / all.length);
    },
  };

  function run(node, x) {
    const op = OPS[node.op];
    if (!op) throw new Error('Unknown step: ' + node.op);
    return op(node, x);
  }

  return { run, best, tokens, missing };
})();

if (typeof module !== 'undefined') module.exports = Engine;
