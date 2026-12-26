
(async () => {
  const $ = id => document.getElementById(id);
  const el = (tag, props, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const svg = (tag, attrs, text) => {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const stop = text => { $('main').replaceChildren(el('h1', { textContent: 'No answer' }), el('p', { textContent: text })); $('strip').hidden = true; };

  if (!window.DecompressionStream) return stop('This page needs a newer browser. Any browser from 2023 or later works.');
  const bytes = Uint8Array.from(atob($('data').textContent.trim()), c => c.charCodeAt(0));
  const P = JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
  const ask = x => Engine.run(P.model, x);

  // Before giving any answer, check this browser gets the same results as the original model.
  const near = (a, b) => Math.abs(a - b) <= P.close * Math.max(1, Math.abs(b));
  const same = P.probes.every((x, i) => {
    const got = ask(x), want = P.expect[i];
    return P.kind === 'class' && !P.sure ? Engine.best(got) === want[0] : want.every((w, k) => near(got[k], w));
  });
  if (!same) return stop('This page does not give the same answers as the original model, so it will not answer at all. Please tell the person who made it.');

  const isClass = P.kind === 'class', inputs = P.inputs;
  const number = (v, d) => (d < 0 ? Math.round(v * 10 ** d) / 10 ** d : v).toLocaleString(undefined, { maximumFractionDigits: Math.max(0, d) });
  const value = (f, v) => (f.decimals === 0 && f.min >= 1000 && f.max < 2200 ? String(Math.round(v)) : number(v, f.decimals)); // years
  const percent = p => (p > 0 && p < 0.005 ? 'under 1%' : p < 1 && p > 0.995 ? 'over 99%' : Math.round(p * 100) + '%');
  const money = v => P.unit.replace('{}', number(v, P.decimals));
  const show = (i, v) => {
    const f = inputs[i];
    if (v === null) return 'not known';
    if (f.kind === 'choice') return f.choices.find(c => c[0] === v)?.[1] ?? String(v);
    return typeof v === 'number' ? value(f, v) : String(v);
  };
  const x = inputs.map(f => f.typical);
  const wordy = inputs.length === 1 && inputs[0].kind === 'text';

  // --- The form -------------------------------------------------------------------------------

  const fields = inputs.map((f, i) => {
    if (f.kind === 'unused') return null; // a column the model ignores keeps its place in the row
    const id = 'f' + i;
    let box;
    if (f.kind === 'choice') {
      box = el('select', { id }, ...f.choices.map((c, k) => el('option', { value: k, textContent: c[1] })));
      if (f.blank) box.append(el('option', { value: '', textContent: 'not known' }));
    } else if (f.kind === 'text') box = el('textarea', { id });
    else box = el('input', { id, type: 'number', step: f.decimals ? 10 ** -f.decimals : 1 });
    const range = f.kind === 'number' ? `${value(f, f.min)} to ${value(f, f.max)}` : '';
    const small = el('small', { id: id + 'h', textContent: [f.help, range].filter(Boolean).join(' ') });
    box.setAttribute('aria-describedby', small.id);
    box.addEventListener('input', () => {
      if (f.kind === 'choice') x[i] = box.value === '' ? null : f.choices[box.value][0];
      else if (f.kind === 'text') x[i] = box.value;
      else x[i] = box.value === '' || !Number.isFinite(box.valueAsNumber) ? null : box.valueAsNumber;
      update();
    });
    const wrap = el('div', { className: 'field' + (f.kind === 'text' ? ' wide' : '') }, el('label', { htmlFor: id, textContent: f.label }), box, small);
    return { wrap, box, small, text: small.textContent };
  });
  const fill = i => {
    if (!fields[i]) return;
    const f = inputs[i], b = fields[i].box;
    b.value = x[i] === null ? '' : f.kind === 'choice' ? f.choices.findIndex(c => c[0] === x[i]) : x[i];
  };
  const reset = el('button', { type: 'button', className: 'plain', textContent: wordy ? 'Clear' : 'Put the typical values back' });
  reset.addEventListener('click', () => { inputs.forEach((f, i) => { x[i] = f.typical; fill(i); }); update(); });
  const tips = [
    inputs.some(f => f.kind === 'number') ? 'Under each box is the range the model has seen.' : '',
    inputs.some(f => f.kind === 'number' && f.blank) ? `Leave a box empty if you do not know it${inputs.every(f => f.kind !== 'number' || f.blank) ? '' : ', if the page lets you'}.` : '',
  ].filter(Boolean).join(' ');
  $('form').append(...(tips ? [el('p', { className: 'tips', textContent: tips })] : []), ...fields.filter(Boolean).map(f => f.wrap), reset);
  $('form').addEventListener('submit', e => e.preventDefault());
  inputs.forEach((_, i) => fill(i));

  // --- The answer -----------------------------------------------------------------------------

  let slow, spoken;
  function update() {
    const odd = [];
    let gap = null;
    inputs.forEach((f, i) => {
      if (!fields[i]) return;
      const { small, text, box } = fields[i];
      const out = f.kind === 'number' && x[i] !== null && (x[i] < f.min || x[i] > f.max);
      if (out) odd.push(f.label);
      const empty = x[i] === null && !f.blank;
      if (empty) gap ??= f.label;
      small.className = out || empty ? 'odd' : '';
      small.textContent = out ? `Outside what the model saw (${value(f, f.min)} to ${value(f, f.max)}).` : empty ? 'Needs a number.' : text;
      if (f.kind === 'number') box.setAttribute('aria-invalid', empty);
    });
    const blankText = inputs.some((f, i) => f.kind === 'text' && !x[i].trim()) && wordy;
    clearTimeout(slow);
    if (gap || blankText) {
      const say = gap ? `Fill in “${gap}” to get an answer.` : 'Type or paste some text to get an answer.';
      $('result').replaceChildren(el('p', { className: 'says', textContent: say }));
      $('why').replaceChildren(); $('try').hidden = true; $('strip').hidden = true;
      return;
    }
    const y = ask(x), k = isClass ? Engine.best(y) : 0;
    const big = isClass ? P.classes[k] : money(y[0]);
    const parts = [el('p', { className: 'says', textContent: isClass ? 'The model says' : `The model’s guess for ${P.target}` }), el('p', { className: 'big', textContent: big })];
    if (isClass && P.sure) {
      const order = y.map((p, c) => [p, c]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      parts.push(el('ul', { className: 'bars' }, ...order.slice(0, 6).map(([p, c]) => {
        const bar = el('span', {}); bar.style.width = p * 100 + '%';
        return el('li', {}, el('span', { textContent: P.classes[c] }), el('b', { textContent: percent(p) }), el('i', {}, bar));
      })));
      if (order.length > 6) parts.push(el('p', { className: 'note', textContent: `${order.length - 6} more are less likely.` }));
    } else if (isClass) parts.push(el('p', { className: 'note', textContent: 'This kind of model cannot say how sure it is.' }));
    if (odd.length) parts.push(el('p', { className: 'note odd', textContent: `Be careful: ${odd.length === 1 ? `“${odd[0]}” is` : `${odd.length} values are`} outside what the model has seen, so this is a wild guess.` }));
    $('result').replaceChildren(...parts);
    const short = big + (P.sure ? ', ' + percent(y[k]) : '');
    $('strip').hidden = false;
    $('strip').replaceChildren(el('span', { textContent: short }), el('u', { textContent: 'See why' }));
    clearTimeout(spoken); spoken = setTimeout(() => { $('live').textContent = short; }, 700);
    slow = setTimeout(() => { why(y, k); whatIf(k); }, 40);
  }

  // What the number means for one possible row: the guess, how sure it is of class k, or nothing.
  const score = (y, k) => (!isClass ? y[0] : P.sure ? y[k] : null);
  const signed = d => (d > 0 ? '+' : '−') + (isClass ? Math.round(Math.abs(d) * 100) + ' points' : money(Math.abs(d)));

  function why(y, k) {
    const now = score(y, k);
    if (now === null) return $('why').replaceChildren();
    let moves;
    if (wordy) {
      const words = [...new Set(x[0].match(/[\p{L}\p{M}\p{N}_'’]+/gu) || [])].slice(0, 200);
      moves = words.map(w => {
        const rest = x[0].replace(/[\p{L}\p{M}\p{N}_'’]+/gu, m => (m === w ? ' ' : m));
        return { name: w, d: now - score(ask([rest]), k) };
      });
    } else moves = inputs.map((f, i) => {
      if (x[i] === f.typical) return { d: 0 };
      const other = x.slice(); other[i] = f.typical;
      return { name: f.label, d: now - score(ask(other), k), note: f.kind === 'text' ? '' : `${show(i, x[i])}, typical is ${show(i, f.typical)}` };
    });
    const small = isClass ? 0.005 : 0.5 * 10 ** -P.decimals;
    moves = moves.filter(m => Math.abs(m.d) >= small).sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 6);
    const head = el('h2', { textContent: 'What moved this answer' });
    if (!moves.length) {
      return $('why').replaceChildren(head, el('p', { textContent: wordy ? 'No single word stands out.' : x.every((v, i) => v === inputs[i].typical) ? 'These are typical values. Change them to yours and see what matters.' : 'No single value stands out.' }));
    }
    $('why').replaceChildren(head, el('ul', {}, ...moves.map(m => el('li', {}, el('span', { textContent: wordy ? `“${m.name}”` : m.name }), el('b', { textContent: signed(m.d) }), ...(m.note ? [el('small', { textContent: m.note })] : [])))),
      el('p', { textContent: wordy ? 'How much the answer changes without that word.' : 'How much the answer changes compared with the typical value.' }));
  }

  // --- Change one thing -----------------------------------------------------------------------

  const withValue = (i, v) => { const o = x.slice(); o[i] = v; return ask(o); };
  const usable = inputs.map((f, i) => i).filter(i => inputs[i].kind === 'choice' ? inputs[i].choices.length > 1 : inputs[i].kind === 'number' && inputs[i].max > inputs[i].min);
  const pick = el('select', { id: 'pick' }, ...usable.map(i => el('option', { value: i, textContent: inputs[i].label })));
  const plot = el('div', { id: 'plot' }), says = el('p', {}), shows = el('p', { className: 'shows' });
  $('try').append(el('div', {}, el('h2', { textContent: 'What if I change' }), pick), shows, plot, says);
  pick.setAttribute('aria-label', 'Value to change');
  pick.addEventListener('change', update);
  pick.value = usable.map(i => {
    const f = inputs[i], tries = f.kind === 'choice' ? f.choices.map(c => c[0]) : [0, 1, 2, 3, 4].map(q => f.min + (f.max - f.min) * q / 4);
    const ys = tries.map(v => withValue(i, v)), k = isClass ? Engine.best(ask(x)) : 0, s = ys.map(y => score(y, k));
    return [i, new Set(ys.map(Engine.best)).size * (isClass ? 10 : 0) + (s[0] === null ? 0 : Math.max(...s) - Math.min(...s))];
  }).reduce((a, b) => (b[1] > a[1] ? b : a), [usable[0], -1])[0];
  let slide = null, width = 0;
  new ResizeObserver(() => { if (plot.clientWidth !== width) update(); }).observe(plot);

  function whatIf(k) {
    $('try').hidden = !usable.length;
    if (!usable.length) return;
    const i = +pick.value, f = inputs[i];
    width = plot.clientWidth;
    shows.textContent = isClass ? (P.sure ? `How sure the model is of “${P.classes[k]}”` : '') : `The model’s guess for ${P.target}`;
    if (f.kind === 'choice') return choices(i, k);
    const step = 10 ** -f.decimals, wide = Math.round((f.max - f.min) / step);
    const n = Math.min(80, wide), at = q => (q === n ? f.max : +(f.min + Math.round(wide * q / n) * step).toFixed(f.decimals));
    const xs = Array.from({ length: n + 1 }, (_, q) => at(q));
    const ys = xs.map(v => withValue(i, v));
    const flips = isClass ? turns(i, k, xs, ys, f) : [];
    if (isClass && !P.sure) {
      plot.replaceChildren(); slide = null;
    } else draw(i, xs, ys.map(y => score(y, k)), f, isClass ? P.classes[k] : P.target);
    says.textContent = flips.length ? flips.join(' ') : isClass ? `Changing only this never changes the answer from “${P.classes[k]}”.` : 'Drag the slider to try other values. Everything else stays as you set it.';
  }

  // Walk away from the current value in both directions until the answer changes, then close in on the point.
  function turns(i, k, xs, ys, f) {
    if (x[i] === null) return [];
    const out = [];
    for (const dir of [-1, 1]) {
      const path = xs.map((v, q) => [v, Engine.best(ys[q])]).filter(([v]) => (v - x[i]) * dir > 0);
      if (dir < 0) path.reverse();
      const hit = path.findIndex(([, c]) => c !== k);
      if (hit < 0) continue;
      let good = hit ? path[hit - 1][0] : x[i], bad = path[hit][0];
      for (let r = 0; r < 40 && Math.abs(bad - good) > 10 ** -f.decimals * 1.01; r++) {
        const mid = +((good + bad) / 2).toFixed(f.decimals);
        if (mid === good || mid === bad) break;
        if (Engine.best(withValue(i, mid)) === k) good = mid; else bad = mid;
      }
      out.push(`At ${value(f, bad)} the answer becomes “${P.classes[Engine.best(withValue(i, bad))]}”.`);
    }
    return out;
  }

  function ticks(lo, hi) {
    const raw = (hi - lo) / 3, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
    return out;
  }

  function draw(i, xs, ys, f, name) {
    let lo = isClass ? 0 : Math.min(...ys), hi = isClass ? 1 : Math.max(...ys);
    if (hi === lo) { lo -= Math.abs(lo) * 0.1 || 1; hi += Math.abs(hi) * 0.1 || 1; }
    const marks = isClass ? [0, 0.5, 1] : ticks(lo, hi), label = v => (isClass ? percent(v) : money(v));
    const left = Math.min(width * 0.35, 14 + Math.max(...marks.map(v => label(v).length)) * 7.4), right = 14, top = 30, base = 190;
    const X = v => left + (v - f.min) / (f.max - f.min) * (width - left - right), Y = v => base - (v - lo) / (hi - lo) * (base - top);
    const s = svg('svg', { role: 'img', 'aria-label': `How ${name} changes with ${f.label}, from ${label(ys[0])} at ${value(f, f.min)} to ${label(ys[ys.length - 1])} at ${value(f, f.max)}` });
    for (const v of marks) s.append(svg('line', { class: 'grid', x1: left, x2: width - right, y1: Y(v), y2: Y(v) }), svg('text', { x: left - 10, y: Y(v) + 4, 'text-anchor': 'end' }, label(v)));
    s.append(svg('path', { class: 'line', d: xs.map((v, q) => (q ? 'L' : 'M') + X(v).toFixed(1) + ' ' + Y(ys[q]).toFixed(1)).join('') }));
    s.append(svg('text', { x: left, y: base + 20 }, value(f, f.min)), svg('text', { x: width - right, y: base + 20, 'text-anchor': 'end' }, value(f, f.max)));
    const at = x[i] === null ? null : Math.min(f.max, Math.max(f.min, x[i]));
    if (at !== null) {
      const here = score(withValue(i, at), Engine.best(ask(x))), cx = X(at), cy = Math.min(base, Math.max(top, Y(here)));
      s.append(svg('line', { class: 'at', x1: cx, x2: cx, y1: 22, y2: base }), svg('circle', { class: 'dot', cx, cy, r: 6 }));
      const tag = svg('text', { x: cx, y: 16, 'text-anchor': cx < left + 40 ? 'start' : cx > width - 60 ? 'end' : 'middle' }, label(here));
      tag.style.fontWeight = '650'; tag.style.fill = 'var(--ink)';
      s.append(tag);
    }
    if (!slide || slide.dataset.i !== String(i)) {
      slide = el('input', { type: 'range', id: 'slide' });
      slide.dataset.i = i;
      slide.setAttribute('aria-label', f.label);
      slide.addEventListener('input', () => { x[i] = +(+slide.value).toFixed(f.decimals); fill(i); update(); });
      slide.min = f.min; slide.max = f.max; slide.step = 10 ** -f.decimals;
      plot.replaceChildren(s, slide);
    } else plot.firstChild.replaceWith(s);
    slide.value = at ?? f.typical;
    slide.style.left = left - 8 + 'px';
    slide.style.width = width - left - right + 16 + 'px';
  }

  function choices(i, k) {
    slide = null;
    const f = inputs[i], all = f.choices.map(([v, name]) => { const y = withValue(i, v); return { v, name, y: score(y, k), c: isClass ? Engine.best(y) : 0 }; });
    const top = isClass ? 1 : Math.max(...all.map(a => Math.abs(a.y)), 1e-9);
    plot.replaceChildren(el('div', { className: 'pickers' }, ...all.map(a => {
      const bar = el('i', {}); if (a.y === null) bar.hidden = true; else bar.style.width = Math.max(0, a.y) / top * 100 + '%';
      const text = a.y === null ? P.classes[a.c] : isClass ? percent(a.y) : money(a.y);
      const b = el('button', { type: 'button' }, el('span', { textContent: a.name }), el('span', {}, bar), el('b', { textContent: text }));
      b.setAttribute('aria-pressed', x[i] === a.v);
      b.addEventListener('click', () => { x[i] = a.v; fill(i); update(); setTimeout(() => plot.querySelector('[aria-pressed="true"]')?.focus(), 60); });
      return b;
    })));
    const other = isClass ? all.filter(a => a.c !== k) : [];
    says.textContent = !isClass ? 'Pick one to try it. Everything else stays as you set it.' : other.length ? other.slice(0, 3).map(a => `With “${a.name}” the answer becomes “${P.classes[a.c]}”.`).join(' ') : `Changing only this never changes the answer from “${P.classes[k]}”.`;
  }

  // --- About ---------------------------------------------------------------------------------

  $('facts').append(el('h2', { textContent: 'About this model' }), ...[
    ...P.facts,
    P.sure ? 'The percentages show how sure the model is. They are not a promise.' : '',
    'It only knows what was in its training data, and it can be wrong. Do not use it alone for health, money or legal decisions.',
    'What you enter stays on this page. The page cannot send anything anywhere, and it works offline.',
  ].filter(Boolean).map(t => el('p', { textContent: t })), el('p', {}, `Made on ${P.made} with `, el('a', { href: 'https://github.com/Thinuda-GIT/modelpage', textContent: 'modelpage' }), '.'));
  update();
})();
