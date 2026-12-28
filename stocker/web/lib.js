// Shared helpers: talking to Stocker, words, numbers and building elements.

export const state = { settings: {}, words: {}, followed: null, unseen: 0 };

export class Failure extends Error {
  constructor(error) { super(error.code); this.code = error.code; this.params = error.params || {}; this.detail = error.detail || ''; }
}

export async function api(path, options = {}) {
  const request = { method: options.method || (options.body ? 'POST' : 'GET'), headers: {} };
  if (request.method !== 'GET') request.headers['X-Stocker'] = '1';
  if (options.body) { request.headers['Content-Type'] = 'application/json'; request.body = JSON.stringify(options.body); }
  let answer;
  try { answer = await fetch('/api/' + path, request); } catch { throw new Failure({ code: 'stocker_closed' }); }
  let data = null;
  try { data = await answer.json(); } catch { /* handled below */ }
  if (!answer.ok) throw new Failure((data && data.error) || { code: 'failed', detail: 'HTTP ' + answer.status });
  return data;
}

// Words -----------------------------------------------------------------

export async function loadWords(language) {
  state.words = await (await fetch(`/files/locales/${language}.json`)).json();
  document.documentElement.lang = language;
}

/** Replaces what a box shows. Lists are opened and empty entries left out, as in h(). */
export function put(box, ...children) {
  box.replaceChildren(...children.flat(9).filter((c) => c !== null && c !== undefined && c !== false));
}

export const has = (key) => key in state.words;

export function t(key, params = {}) {
  let text = state.words[key];
  if ('n' in params) {
    const form = new Intl.PluralRules(lang()).select(params.n);
    text = state.words[`${key}.${form}`] ?? state.words[`${key}.other`] ?? text;
  }
  if (text === undefined) { console.error('missing words: ' + key); return key; }
  // Bulgarian dates end in "г.", which must not meet a second full stop.
  return text.replace(/\{(\w+)\}/g, (whole, name) => name in params ? params[name] : whole).replace(/г\.\./g, 'г.');
}

export const lang = () => state.settings.language || 'en';
const place = () => lang() === 'bg' ? 'bg-BG' : 'en-US';

// Numbers -----------------------------------------------------------------

const SMALL_UNITS = { GBp: ['GBP', 100], GBX: ['GBP', 100], ILA: ['ILS', 100], ZAc: ['ZAR', 100] };

export function money(value, currency = 'USD', digits) {
  if (value === null || value === undefined) return t('unknown');
  const small = SMALL_UNITS[currency];
  if (small) { value /= small[1]; currency = small[0]; }
  const size = Math.abs(value);
  const places = digits ?? (size >= 1000 ? 0 : 2);
  return new Intl.NumberFormat(place(), { style: 'currency', currency, currencyDisplay: 'narrowSymbol', minimumFractionDigits: places, maximumFractionDigits: places }).format(value);
}

/** A price for a sentence or a scale: no cents when they would only distract. */
export const price = (value, currency) => money(value, currency, Math.abs(value) >= 100 && !SMALL_UNITS[currency] ? 0 : 2);

export function big(value, currency) {
  if (value === null || value === undefined) return t('unknown');
  const size = Math.abs(value);
  const [scale, word] = size >= 1e12 ? [1e12, 'trillion'] : size >= 1e9 ? [1e9, 'billion'] : size >= 1e6 ? [1e6, 'million'] : [1, null];
  const short = value / scale;
  const text = new Intl.NumberFormat(place(), { style: 'currency', currency, currencyDisplay: 'narrowSymbol', maximumFractionDigits: Math.abs(short) >= 100 || scale === 1 ? 0 : Math.abs(short) >= 10 ? 1 : 2, minimumFractionDigits: 0 }).format(short);
  if (!word) return text;
  // The scale word follows the number, before a trailing currency sign.
  return lang() === 'bg' ? text.replace(/([\d.,\s\u00a0]*\d)/, `$1\u00a0${t('scale.' + word)}`) : `${text} ${t('scale.' + word)}`;
}

export function percent(value, digits = 1, sign = false) {
  if (value === null || value === undefined) return t('unknown');
  const places = Math.abs(value) >= 0.995 ? 0 : digits;
  return new Intl.NumberFormat(place(), { style: 'percent', minimumFractionDigits: 0, maximumFractionDigits: places, signDisplay: sign ? 'exceptZero' : 'auto' }).format(value);
}

export const number = (value, digits = 1) => value === null || value === undefined ? t('unknown')
  : new Intl.NumberFormat(place(), { maximumFractionDigits: digits }).format(value);

export function day(text, length = 'long') {
  if (!text) return t('unknown');
  const when = new Date(text.length === 10 ? text + 'T12:00:00' : text);
  const shape = length === 'month' ? { year: 'numeric', month: 'short' } : length === 'short' ? { day: 'numeric', month: 'short', year: 'numeric' } : { day: 'numeric', month: 'long', year: 'numeric' };
  return new Intl.DateTimeFormat(place(), shape).format(when);
}

/** A date with the time of day, on this computer's clock. */
export const moment = (text) => new Intl.DateTimeFormat(place(), { day: 'numeric', month: 'long', hour: 'numeric', minute: '2-digit' }).format(new Date(text));

/** Dollars from the portfolio in the money the user chose. */
export const mine = (dollars, currency, digits) => dollars === null || dollars === undefined ? t('unknown') : money(dollars * currency.rate, currency.code, digits);

const PERCENT = new Set(['return_on_capital', 'return_on_equity', 'gross_profitability', 'operating_margin', 'margin_steadiness', 'sales_growth', 'profit_growth', 'cash_flow_growth', 'share_growth', 'goodwill_share', 'accruals', 'return_on_assets', 'equity_to_assets', 'book_growth', 'ffo_to_assets', 'ffo_margin', 'debt_to_assets', 'payout', 'receivable_days_change', 'inventory_days_change', 'deposit_share', 'profit_steadiness']);

export function measure(name, value) {
  if (value === null || value === undefined) return t('unknown');
  if (name === 'interest_cover' && value >= 50) return t('measure.no_interest');
  if (!PERCENT.has(name)) return number(value, name === 'interest_cover' ? 1 : 2);
  // Same number of decimals everywhere, so that columns of figures line up.
  return new Intl.NumberFormat(place(), { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 }).format(value);
}

// Elements ---------------------------------------------------------------------

const SVG = 'http://www.w3.org/2000/svg';

function fill(node, props, children) {
  for (const [name, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith('on')) node.addEventListener(name.slice(2), value);
    else if (name === 'value') node.value = value;
    else node.setAttribute(name, value === true ? '' : value);
  }
  for (const child of children.flat(9)) if (child !== null && child !== undefined && child !== false) node.append(child);
  return node;
}

/** Text always goes in as text, so nothing from the network can become markup. */
export const h = (tag, props, ...children) => fill(document.createElement(tag), props, children);
export const s = (tag, props, ...children) => fill(document.createElementNS(SVG, tag), props, children);

export function link(url, text) {
  const safe = /^https:\/\//.test(url || '');
  return safe ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, text) : h('span', {}, text);
}

export function note(text, kind = 'info') {
  const box = h('div', { class: 'note ' + kind }, text);
  document.getElementById('notes').append(box);
  setTimeout(() => box.remove(), kind === 'bad' ? 9000 : 5000);
}

export function explain(error) {
  if (!(error instanceof Failure)) { console.error(error); return t('error.failed'); }
  const params = { ...error.params };
  if (params.price && params.currency) { params.price = money(params.price, params.currency); params.market = money(params.market, params.currency); }
  if (params.time) params.time = moment(params.time);
  if (/^\d{4}-\d\d-\d\d$/.test(params.day || '')) params.day = day(params.day);
  if ('short' in params) params.short = money(params.short);
  if ('held' in params) params.held = number(params.held, 4);
  if (error.code === 'bad_entry') return t('error.bad_entry', { field: has('field.' + params.field) ? t('field.' + params.field) : params.field });
  return has('error.' + error.code) ? t('error.' + error.code, params) : t('error.failed');
}

export function problem(error, again) {
  return h('div', { class: 'problem' }, h('p', {}, explain(error)),
    error.detail && h('details', {}, h('summary', {}, t('technical')), h('p', { class: 'fine' }, error.detail)),
    again && h('button', { class: 'plain', onclick: again }, t('try_again')));
}

/** Draw into a box and draw again when its width changes. */
export function drawn(className, label, draw) {
  const box = h('div', { class: className });
  let width = 0;
  new ResizeObserver(() => {
    const now = Math.floor(box.clientWidth);
    if (now && now !== width) { width = now; box.replaceChildren(draw(now)); box.firstChild.setAttribute('role', 'img'); box.firstChild.setAttribute('aria-label', label); }
  }).observe(box);
  return box;
}
