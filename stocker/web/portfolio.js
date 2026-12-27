// What you own, what it earned beside the S&P 500 fund, and how it moves together.
import { api, day, explain, h, has, mine, money, note, number, percent, problem, put, t } from './lib.js';
import { smallRuler } from './draw.js';
import { confirmed, recordTrade } from './forms.js';

const reasonText = (code) => t(has('advice.' + code) ? 'advice.' + code : has('reason.' + code) ? 'reason.' + code : 'advice.see_page');

function comparison(p) {
  const rows = [['portfolio.you', p.total, 'you'], ['portfolio.fund', p.fund, 'fund'], ['portfolio.paid', p.paid_in, 'paid']].filter(([, v]) => v !== null && v > 0);
  const most = Math.max(...rows.map(([, v]) => v));
  return h('div', { class: 'bars' }, rows.map(([key, value, name]) => {
    const bar = h('i', { class: name }); bar.style.width = Math.max(0.5, value / most * 100) + '%';
    const yearly = name === 'you' ? p.yearly : name === 'fund' ? p.fund_yearly : null;
    return h('div', {}, h('span', {}, t(key)), h('div', {}, bar), h('b', {}, mine(value, p.currency, 0)), h('small', {}, yearly !== null && yearly !== undefined ? t('portfolio.yearly', { value: percent(yearly, 1, true) }) : ''));
  }));
}

function holding(p, x) {
  const r = x.report;
  return h('tr', {}, h('th', { scope: 'row' }, h('a', { href: '#/company/' + encodeURIComponent(x.symbol) }, x.name || x.symbol), h('small', {}, t('portfolio.shares', { n: x.shares, count: number(x.shares, 4) }))),
    h('td', {}, x.value === null ? t('portfolio.no_price') : mine(x.value, p.currency, 0), h('small', {}, x.weight ? t('portfolio.weight', { value: percent(x.weight, 0) }) : '')),
    h('td', { class: x.gain < 0 ? 'loss' : '' }, x.gain === null ? '' : mine(x.gain, p.currency, 0), h('small', {}, x.gain === null || !x.cost ? '' : percent(x.gain / x.cost, 0, true))),
    h('td', { class: 'ruler-cell' }, r.range ? smallRuler(r.range, r.price) : '', h('small', {}, r.price ? money(r.price, r.currency) : '')),
    h('td', { class: 'advice' }, x.advice ? [h('b', { class: x.advice.action }, t('action.' + x.advice.action)), h('small', {}, x.advice.reasons.map(reasonText).join(' '))] : r.error ? h('small', { class: 'bad' }, explain(Object.assign(new Error(), r.error))) : ''));
}

function together(p) {
  const k = p.risk;
  if (!k) return h('p', {}, t('risk.none'));
  const count = p.holdings.length;
  return [h('p', {}, count > 1 ? t('risk.independent', { n: count, count, bets: number(k.independent, 1) }) : t('risk.single')),
    k.closest && k.closest[2] > 0.5 && h('p', {}, t('risk.closest', { a: k.closest[0], b: k.closest[1], value: number(k.closest[2], 2) })),
    h('p', {}, t('risk.swing', { mine: percent(k.swing, 0), market: percent(k.market_swing, 0) })),
    h('p', {}, t('risk.worst', { value: percent(-k.worst, 0), from: day(k.worst_from, 'month'), to: day(k.worst_to, 'month') })),
    k.left_out.length > 0 && h('p', { class: 'fine' }, t('risk.left_out', { names: k.left_out.join(', ') }))];
}

function sectors(p) {
  const rows = Object.entries(p.sectors).sort((a, b) => b[1] - a[1]);
  return h('div', { class: 'bars sectors' }, rows.map(([name, share]) => { const bar = h('i', {}); bar.style.width = share * 100 + '%'; return h('div', {}, h('span', {}, t('sector.' + name)), h('div', {}, bar), h('b', {}, percent(share, 0))); }));
}

function entries(p, reload) {
  const remove = async (row) => {
    if (!await confirmed(t('portfolio.delete_ask', { what: t('kind.' + row.kind), day: day(row.day) }), t('portfolio.delete'))) return;
    try { await api('transactions/' + row.id, { method: 'DELETE' }); document.dispatchEvent(new Event('traded')); } catch (error) { note(explain(error), 'bad'); }
  };
  const all = [...p.transactions, ...p.estimated_dividends].sort((a, b) => b.day.localeCompare(a.day) || b.id - a.id);
  return h('details', { class: 'more', open: all.length < 12 }, h('summary', {}, t('portfolio.entries', { n: all.length, count: number(all.length, 0) })),
    h('table', { class: 'plain-table entries' }, h('thead', {}, h('tr', {}, ['day', 'what', 'company', 'detail', 'amount'].map((c) => h('th', {}, t('col.' + c))), h('th', {}, h('span', { class: 'unseen' }, t('portfolio.delete'))))), h('tbody', {}, all.map((row) => h('tr', {}, h('td', {}, day(row.day, 'short')), h('td', {}, t('kind.' + row.kind), row.estimated && h('small', {}, t('portfolio.estimated')), row.source === 'automatic' && h('small', {}, t('portfolio.automatic')), row.source === 'old_app' && h('small', {}, t('portfolio.old_app'))), h('td', {}, row.symbol || ''), h('td', {}, row.shares ? `${number(row.shares, 4)} × ${money(row.price, row.currency)}` : '', row.note && h('small', {}, row.note)), h('td', {}, money(row.amount, row.currency, 2)), h('td', {}, row.id && !row.parent ? h('button', { class: 'text', onclick: () => remove(row) }, t('portfolio.delete')) : ''))))),
    h('p', {}, h('a', { href: '/api/transactions.csv', download: 'stocker-transactions.csv' }, t('portfolio.export'))));
}

export async function portfolioPage(root, alive) {
  put(root, h('p', { class: 'loading' }, t('portfolio.loading')));
  let p;
  try { p = await api('portfolio'); } catch (error) { if (alive()) put(root, problem(error, () => portfolioPage(root, alive))); return; }
  if (!alive()) return;
  document.title = `${t('nav.portfolio')} | Stocker`;
  const add = h('button', { class: 'main', onclick: () => recordTrade() }, t('portfolio.add'));
  if (!p.transactions.length) {
    put(root, h('h1', {}, t('portfolio.empty_title')), h('p', { class: 'intro' }, t('portfolio.empty')), h('div', { class: 'buttons' }, add, h('a', { class: 'plain button', href: '#/ideas' }, t('portfolio.to_ideas'))));
    return;
  }
  const lead = p.total !== null && p.fund ? p.total / p.fund - 1 : null;
  const title = p.total === null ? t('portfolio.title_partial') : lead === null ? t('portfolio.title', { value: mine(p.total, p.currency, 0) }) : Math.abs(lead) < 0.01 ? t('portfolio.title_even', { value: mine(p.total, p.currency, 0) }) : t(lead > 0 ? 'portfolio.title_ahead' : 'portfolio.title_behind', { value: mine(p.total, p.currency, 0), gap: mine(Math.abs(p.total - p.fund), p.currency, 0) });
  put(root, h('header', { class: 'top' }, h('p', {}, p.currency.day ? t('portfolio.rate', { rate: number(p.currency.rate, 4), day: day(p.currency.day) }) : ''), h('div', { class: 'buttons' }, add)),
    h('h1', {}, title), p.unpriced.length > 0 && h('p', { class: 'mark' }, t('portfolio.unpriced', { names: p.unpriced.join(', ') })),
    comparison(p), h('p', { class: 'fine' }, t('portfolio.fund_note')),
    h('section', {}, h('h2', {}, t('portfolio.holdings')), h('div', { class: 'wide' }, h('table', { class: 'holdings' }, h('thead', {}, h('tr', {}, ['company', 'worth', 'gain', 'price_range', 'to_do'].map((c) => h('th', {}, t('col.' + c))))), h('tbody', {}, p.holdings.map((x) => holding(p, x)), h('tr', { class: 'cash' }, h('th', { scope: 'row' }, t('portfolio.cash')), h('td', {}, mine(p.cash, p.currency, 0)), h('td', { colspan: 3 }, h('small', {}, t('portfolio.earned', { dividends: mine(p.dividends, p.currency, 0), realised: mine(p.realised, p.currency, 0) })))))))),
    p.holdings.length > 0 && p.holdings.length < 6 && h('p', {}, t('portfolio.few', { n: p.holdings.length, count: p.holdings.length })),
    p.holdings.length > 0 && h('div', { class: 'columns even' }, h('section', {}, h('h2', {}, t('risk.title')), together(p)), h('section', {}, h('h2', {}, t('portfolio.sectors')), sectors(p))),
    entries(p));
}
