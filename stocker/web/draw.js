// The drawings: price ruler, question strips, lines and yearly bars.
import { day, drawn, h, money, price, s, t } from './lib.js';

export function ticks(low, high, about = 6) {
  const raw = (high - low) / about, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * base).find((v) => v >= raw);
  const found = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step / 1e6; v += step) found.push(Number(v.toPrecision(12)));
  return { step, values: found };
}

let pen;
function wide(text, font) {
  pen ??= document.createElement('canvas').getContext('2d');
  pen.font = font;
  return pen.measureText(text).width;
}
const BODY = '500 16px "Sofia Sans"', BOLD = '750 16px "Sofia Sans"';

/** The signature drawing: today's price on the range of what the company may be worth. */
export function ruler(range, now, currency) {
  const label = range
    ? t('ruler.label', { now: price(now, currency), low: price(range.low, currency), middle: price(range.middle, currency), high: price(range.high, currency), buy: price(range.buy_below, currency) })
    : t('ruler.label_none', { now: price(now, currency) });
  return drawn('ruler', label, (width) => {
    const points = range ? [now, range.low, range.buy_below, range.high] : [now * 0.6, now * 1.4];
    const least = Math.min(...points), most = Math.max(...points), room = (most - least) * 0.09;
    const from = Math.max(0, least - room), to = most + room;
    const x = (v) => (v - from) / (to - from) * (width - 2) + 1;
    const { step, values } = ticks(from, to, Math.max(3, Math.round(width / 150)));
    const top = 66, base = 112, box = s('svg', { width, height: 146, viewBox: `0 0 ${width} 146` });
    const put = (text, at, y, anchor, className = '') => {
      const size = wide(text, className.includes('strong') ? BOLD : BODY);
      const left = anchor === 'end' ? at - size : anchor === 'middle' ? at - size / 2 : at;
      const fixed = Math.max(0, Math.min(width - size, left));
      box.append(s('text', { x: fixed, y, class: className }, text));
      return [fixed, fixed + size];
    };
    const leads = [];
    if (range) {
      const a = x(range.low), b = x(range.high);
      box.append(s('rect', { x: a, y: top, width: b - a, height: base - top, class: 'band' }));
      box.append(s('line', { x1: x(range.middle), x2: x(range.middle), y1: top, y2: base, class: 'mid' }));
      box.append(s('line', { x1: x(range.buy_below), x2: x(range.buy_below), y1: top - 8, y2: base, class: 'buy' }));
      // The two notes above the band stay clear of each other and of the price mark.
      const buyText = t('ruler.buy', { price: price(range.buy_below, currency) });
      const midText = t('ruler.middle', { price: price(range.middle, currency) });
      const [, buyEnd] = put(buyText, x(range.buy_below) + 2, 50, 'end');
      put(midText, Math.max(x(range.middle) - 2, buyEnd + 18), 50, 'start');
      const lowText = t('ruler.low', { price: price(range.low, currency) }), highText = t('ruler.high', { price: price(range.high, currency) });
      // Ends of the range are named inside the band, unless the band is too short
      // or a line would cross the words.
      const lines = [x(now), x(range.buy_below), x(range.middle)];
      const free = (l, r) => !lines.some((at) => at > l - 5 && at < r + 5);
      const lw = wide(lowText, BODY), hw = wide(highText, BODY);
      const below = [];
      if (lw + hw + 40 < b - a && free(a + 10, a + 10 + lw)) put(lowText, a + 10, 94, 'start', 'on'); else below.push([lowText, a]);
      if (lw + hw + 40 < b - a && free(b - 10 - hw, b - 10)) put(highText, b - 10, 94, 'end', 'on'); else below.push([highText, b]);
      if (below.length) {
        box.setAttribute('height', 172); box.setAttribute('viewBox', `0 0 ${width} 172`);
        let last = -Infinity;
        for (const [text, at] of below) {
          const size = wide(text, BODY);
          const left = Math.max(last + 18, Math.min(width - size, Math.max(0, at - size / 2)));
          box.append(s('text', { x: left, y: 166 }, text));
          box.append(s('line', { x1: at, x2: at, y1: base, y2: base + 38, class: 'lead' }));
          last = left + size;
          leads.push(at);
        }
      }
    }
    box.append(s('line', { x1: 0, x2: width, y1: base, y2: base, class: 'axis' }));
    for (const v of values) {
      box.append(s('line', { x1: x(v), x2: x(v), y1: base, y2: base + 12, class: 'axis' }));
      const text = money(v, currency, step < 1 ? 2 : 0), size = wide(text, '500 15px "Sofia Sans Condensed"');
      if (leads.every((at) => Math.abs(at - x(v)) > size / 2 + 4) && x(v) - size / 2 >= 0 && x(v) + size / 2 <= width) box.append(s('text', { x: x(v) - size / 2, y: base + 30, class: 'tick' }, text));
    }
    for (let v = values[0] - step; v < to; v += step / 4) if (v > from) box.append(s('line', { x1: x(v), x2: x(v), y1: base, y2: base + 6, class: 'axis thin' }));
    box.append(s('rect', { x: x(now) - 2, y: 30, width: 4, height: base - 25, class: 'now' }));
    put(t('ruler.now', { price: money(now, currency) }), x(now) - 2, 20, x(now) > width * 0.75 ? 'end' : 'start', 'strong');
    return box;
  });
}

/** The same ruler, small enough for a list. */
export function smallRuler(range, now) {
  if (!range) return h('span', { class: 'small-ruler empty' });
  const from = Math.min(range.low, now) * 0.92, to = Math.max(range.high, now) * 1.06, x = (v) => (v - from) / (to - from) * 100;
  return h('span', { class: 'small-ruler', 'aria-hidden': 'true' }, s('svg', { viewBox: '0 0 100 14', preserveAspectRatio: 'none' },
    s('rect', { x: 0, y: 5, width: 100, height: 4, class: 'track' }),
    s('rect', { x: x(range.low), y: 5, width: x(range.high) - x(range.low), height: 4, class: 'band' }),
    s('rect', { x: Math.min(98.8, Math.max(0, x(now) - 0.6)), y: 0, width: 1.4, height: 14, class: 'now' })));
}

/** One question: similar companies as thin marks, this one as the dot. */
export function strip(score, others, label) {
  return drawn('strip', label, (width) => {
    const x = (v) => 11 + v / 100 * (width - 22);
    return s('svg', { width, height: 26, viewBox: `0 0 ${width} 26` }, s('rect', { width, height: 26, class: 'track' }),
      others.map((v) => s('rect', { x: x(v) - 0.75, y: 6, width: 1.5, height: 14, class: 'other' })),
      score !== null && s('circle', { cx: x(score), cy: 13, r: 10, class: 'dot' }));
  });
}

function tip(box) {
  const node = h('div', { class: 'tip', hidden: true });
  box.append(node);
  return {
    show(x, lines) { node.replaceChildren(...lines); node.hidden = false; const half = node.offsetWidth / 2; node.style.left = Math.max(half, Math.min(box.clientWidth - half, x)) + 'px'; },
    hide() { node.hidden = true; },
  };
}

/** A line over time with a reading under the pointer or the arrow keys. */
export function line(rows, show, label, options = {}) {
  const outer = h('div', { class: 'line', tabindex: 0, role: 'group', 'aria-label': label });
  const height = options.height || 180;
  const inner = drawn('', label, (width) => {
    const times = rows.map(([d]) => new Date(d).getTime()), values = rows.map(([, v]) => v);
    let low = Math.min(...values, ...(options.include || [])), high = Math.max(...values, ...(options.include || []));
    if (high === low) { high += 1; low -= 1; }
    let { values: marks } = ticks(low, high, 3);
    if (marks.length < 2) marks = ticks(low, high, 5).values;
    const gutter = Math.max(...marks.map((v) => wide((options.axis || show)(v), '500 14px "Sofia Sans Condensed"'))) + 12;
    const x = (time) => (time - times[0]) / (times.at(-1) - times[0]) * (width - gutter - 8) + 4;
    const y = (v) => height - 28 - (v - low) / (high - low) * (height - 44);
    const box = s('svg', { width, height, viewBox: `0 0 ${width} ${height}` });
    for (const v of marks) box.append(s('line', { x1: 0, x2: width - gutter, y1: y(v), y2: y(v), class: 'grid' }), s('text', { x: width - gutter + 8, y: y(v) + 5, class: 'tick' }, (options.axis || show)(v)));
    const years = new Set(); let lastLabel = -99;
    rows.forEach(([d], i) => { const year = d.slice(0, 4); if (!years.has(year)) { years.add(year); if (i && x(times[i]) - lastLabel > 48 && x(times[i]) < width - gutter - 30) { box.append(s('text', { x: x(times[i]), y: height - 6, class: 'tick' }, year)); lastLabel = x(times[i]); } } });
    box.append(s('path', { d: rows.map(([, v], i) => `${i ? 'L' : 'M'}${x(times[i]).toFixed(1)} ${y(v).toFixed(1)}`).join(''), class: 'data' }));
    const spot = s('circle', { r: 5, class: 'spot', cx: x(times.at(-1)), cy: y(values.at(-1)) }), hair = s('line', { y1: 8, y2: height - 28, class: 'hair', visibility: 'hidden' });
    box.append(hair, spot);
    let at = rows.length - 1;
    const point = (i) => {
      at = Math.max(0, Math.min(rows.length - 1, i));
      const px = x(times[at]);
      spot.setAttribute('cx', px); spot.setAttribute('cy', y(values[at])); hair.setAttribute('x1', px); hair.setAttribute('x2', px); hair.setAttribute('visibility', 'visible');
      reading.show(px, [h('b', {}, show(values[at])), h('span', {}, day(rows[at][0], options.monthly ? 'month' : 'short'))]);
    };
    const rest = () => { at = rows.length - 1; spot.setAttribute('cx', x(times[at])); spot.setAttribute('cy', y(values[at])); hair.setAttribute('visibility', 'hidden'); reading.hide(); };
    outer.onpointermove = (event) => {
      const want = event.clientX - outer.getBoundingClientRect().left;
      let best = 0; times.forEach((time, i) => { if (Math.abs(x(time) - want) < Math.abs(x(times[best]) - want)) best = i; });
      point(best);
    };
    outer.onpointerleave = rest; outer.onblur = rest;
    outer.onkeydown = (event) => { const move = { ArrowLeft: -1, ArrowRight: 1, Home: -1e6, End: 1e6 }[event.key]; if (move) { event.preventDefault(); point(at + move); } };
    return box;
  });
  outer.append(inner);
  const reading = tip(outer);
  return outer;
}

/** Two columns a year on one scale: profit, and the cash that came with it. */
export function pairs(rows, names, show, label) {
  const outer = h('div', { class: 'pairs' });
  const inner = drawn('', label, (width) => {
    const height = 210, values = rows.flatMap((r) => [r.a, r.b]).filter((v) => v !== null);
    const high = Math.max(0, ...values), low = Math.min(0, ...values), y = (v) => 24 + (high - v) / (high - low || 1) * (height - 60);
    const marks = ticks(low, high, 3).values.filter((v) => v !== 0), gutter = Math.max(0, ...marks.map((v) => wide(show(v), '500 15px "Sofia Sans Condensed"'))) + 14;
    const slot = (width - gutter) / rows.length, bar = Math.min(22, slot / 2 - 6);
    const box = s('svg', { width, height, viewBox: `0 0 ${width} ${height}` });
    for (const v of marks) box.append(s('line', { x1: 0, x2: width - gutter, y1: y(v), y2: y(v), class: 'grid' }), s('text', { x: width - gutter + 8, y: y(v) + 5, class: 'tick' }, show(v)));
    const column = (v, x, className) => {
      if (v === null) return null;
      const top = Math.min(y(v), y(0)), tall = Math.abs(y(v) - y(0)), r = Math.min(4, tall, bar / 2);
      const path = v >= 0 ? `M${x} ${y(0)}V${top + r}q0-${r} ${r}-${r}h${bar - 2 * r}q${r} 0 ${r} ${r}V${y(0)}z` : `M${x} ${y(0)}V${top + tall - r}q0 ${r} ${r} ${r}h${bar - 2 * r}q${r} 0 ${r}-${r}V${y(0)}z`;
      return s('path', { d: path, class: className });
    };
    rows.forEach((row, i) => {
      const middle = slot * (i + 0.5);
      const group = s('g', {}, s('rect', { x: slot * i, y: 0, width: slot, height, class: 'hit' }), column(row.a, middle - bar - 1, 'one'), column(row.b, middle + 1, 'two'), s('text', { x: middle, y: height - 6, 'text-anchor': 'middle', class: 'tick' }, row.name));
      group.addEventListener('pointerenter', () => reading.show(middle, [h('b', {}, row.name), h('span', {}, `${names[0]}: ${show(row.a)}`), h('span', {}, `${names[1]}: ${show(row.b)}`)]));
      group.addEventListener('pointerleave', () => reading.hide());
      box.append(group);
    });
    box.append(s('line', { x1: 0, x2: width - gutter, y1: y(0), y2: y(0), class: 'axis' }));
    return box;
  });
  outer.append(h('div', { class: 'legend' }, h('span', { class: 'one' }, names[0]), h('span', { class: 'two' }, names[1])), inner);
  const reading = tip(outer);
  return outer;
}
