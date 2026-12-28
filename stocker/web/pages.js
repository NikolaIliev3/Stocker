// Companies, comparison, ideas, economy, track record, news for you and settings.
import { api, day, explain, h, has, link, loadWords, measure, money, note, number, percent, price, problem, put, state, t } from './lib.js';
import { line, smallRuler, strip } from './draw.js';
import { symbolField } from './forms.js';
import { headline } from './company.js';
import { testSection } from './test.js';

const QUESTIONS = ['business', 'debts', 'cash', 'growth', 'price'];
const open = (symbol) => { location.hash = '#/company/' + encodeURIComponent(symbol); };
const loading = (root, key, params) => put(root, h('p', { class: 'loading' }, t(key, params)));

async function load(root, alive, path, words, again) {
  loading(root, words);
  try { const data = await api(path); return alive() ? data : null; } catch (error) { if (alive()) put(root, problem(error, again)); return null; }
}

function companyRows(rows) {
  return h('div', { class: 'wide' }, h('table', { class: 'companies' }, h('thead', {}, h('tr', {}, h('th', {}, t('col.company')), h('th', {}, t('col.price_range')), QUESTIONS.map((q) => h('th', {}, t('short.' + q))), h('th', {}, t('col.rating')))),
    h('tbody', {}, rows.map((r) => r.error
      ? h('tr', {}, h('th', { scope: 'row' }, h('a', { href: '#/company/' + encodeURIComponent(r.symbol) }, r.symbol)), h('td', { colspan: 7, class: 'bad' }, explain(Object.assign(new Error(), r.error)) === t('error.failed') ? t(has('error.' + r.error.code) ? 'error.' + r.error.code : 'error.failed', r.error.params) : ''))
      : h('tr', {}, h('th', { scope: 'row' }, h('a', { href: '#/company/' + encodeURIComponent(r.symbol) }, r.name), h('small', {}, `${r.symbol}, ${t('sector.' + r.sector)}`)),
        h('td', { class: 'ruler-cell' }, smallRuler(r.range, r.price), h('small', {}, r.range ? t('companies.price_middle', { price: price(r.price, r.currency), middle: price(r.range.middle, r.currency) }) : money(r.price, r.currency))),
        QUESTIONS.map((q) => h('td', { class: 'score' }, r.scores[q] === null ? t('none') : number(r.scores[q], 0))),
        h('td', {}, h('span', { class: 'badge ' + r.verdict }, t('verdict.' + r.verdict))))))));
}

export async function companiesPage(root, alive) {
  document.title = `${t('nav.companies')} | Stocker`;
  const again = () => companiesPage(root, alive);
  const rows = await load(root, alive, 'companies', 'companies.loading', again);
  if (!rows) return;
  const field = symbolField('', open);
  put(root, h('h1', {}, t(rows.length ? 'companies.title' : 'companies.empty_title')), h('label', { class: 'search-label' }, t('companies.search'), field.box),
    rows.length ? [companyRows(rows), h('p', { class: 'fine' }, t('companies.scores'))] : h('p', { class: 'intro' }, t('companies.empty')));
  if (!rows.length) field.input.focus();
}

export async function comparePage(root, symbols, alive) {
  loading(root, 'compare.loading');
  document.title = `${t('company.compare')} | Stocker`;
  const list = [...new Set(symbols.split(',').filter(Boolean))].slice(0, 5);
  const found = await Promise.all(list.map((one) => api('company/' + encodeURIComponent(one)).catch((error) => ({ symbol: one, failed: error }))));
  if (!alive()) return;
  const good = found.filter((c) => !c.failed), bad = found.filter((c) => c.failed);
  const go = (next) => { location.hash = '#/compare/' + encodeURIComponent(next.join(',')); };
  const field = symbolField('', (symbol) => go([...list, symbol]));
  const names = []; for (const c of good) for (const a of c.answers) for (const p of a.parts) if (!names.includes(p.name)) names.push(p.name);
  const value = (c, name) => c.answers.flatMap((a) => a.parts).find((p) => p.name === name);
  put(root, h('h1', {}, t('compare.title')), list.length < 5 && h('label', { class: 'search-label' }, t('compare.add'), field.box),
    bad.map((c) => h('p', { class: 'mark' }, `${c.symbol}: ${explain(c.failed)}`)),
    good.length > 0 && h('div', { class: 'wide' }, h('table', { class: 'compare' }, h('thead', {}, h('tr', {}, h('th', {}, ''), good.map((c) => h('th', { scope: 'col' }, h('a', { href: '#/company/' + encodeURIComponent(c.symbol) }, c.name), list.length > 1 && h('button', { class: 'text', onclick: () => go(list.filter((s) => s !== c.symbol)) }, t('compare.remove')))))),
      h('tbody', {}, h('tr', {}, h('th', { scope: 'row' }, t('col.rating')), good.map((c) => h('td', {}, h('span', { class: 'badge ' + c.verdict }, t('verdict.' + c.verdict))))),
        h('tr', {}, h('th', { scope: 'row' }, t('col.price_range')), good.map((c) => h('td', {}, smallRuler(c.range, c.price), h('small', {}, c.range ? t('companies.price_middle', { price: price(c.price, c.currency), middle: price(c.range.middle, c.currency) }) : money(c.price, c.currency))))),
        QUESTIONS.map((q) => h('tr', {}, h('th', { scope: 'row' }, t('question.' + q)), good.map((c) => h('td', {}, strip(c.scores[q], [], c.scores[q] === null ? t('strip.none') : t('strip.alone', { score: number(c.scores[q], 0) })))))),
        names.map((name) => h('tr', {}, h('th', { scope: 'row' }, t('measure.' + name)), good.map((c) => { const p = value(c, name); return h('td', {}, p ? measure(name, p.value) : t('none')); })))))));
}

export async function ideasPage(root, alive) {
  document.title = `${t('nav.ideas')} | Stocker`;
  const start = async () => {
    const data = await load(root, alive, 'ideas', 'ideas.loading', start);
    if (!data) return;
    state.ideas = data; show(data);
  };
  const show = (data) => put(root, h('h1', {}, data.companies.length ? t('ideas.found', { n: data.companies.length, count: data.companies.length }) : t('ideas.nothing')),
    h('p', { class: 'intro' }, t('ideas.how', { all: number(data.looked_at, 0), passed: number(data.passed, 0), day: day(data.table_made) })),
    data.companies.length > 0 && companyRows(data.companies), data.failed.length > 0 && h('p', { class: 'mark' }, t('ideas.failed', { names: data.failed.join(', ') })),
    pastWarning(data.past), h('p', { class: 'fine' }, t('ideas.warning')), h('div', { class: 'buttons' }, h('button', { class: 'plain', onclick: start }, t('ideas.again'))));
  if (state.ideas) return show(state.ideas);
  put(root, h('h1', {}, t('ideas.title')), h('p', { class: 'intro' }, t('ideas.intro')), h('div', { class: 'buttons' }, h('button', { class: 'main', onclick: start }, t('ideas.start'))));
}

export async function economyPage(root, alive) {
  document.title = `${t('nav.economy')} | Stocker`;
  const e = await load(root, alive, 'economy', 'economy.loading', () => economyPage(root, alive));
  if (!e) return;
  const plain = new Set(['claims']), show = (name) => plain.has(name) ? (v) => number(v, 0) : (v) => percent(v, 2);
  const order = ['calm', 'watch', 'strained'];
  put(root, h('h1', {}, t(e.pressures.length === 0 ? 'economy.calm' : e.pressures.length === 1 ? 'economy.one.' + e.pressures[0] : e.pressures.includes('slowdown') ? 'economy.many_slowdown' : 'economy.many')),
    h('p', { class: 'intro' }, t('economy.return', { bond: percent(e.ten_year, 2), asked: percent(e.asked_return, 1) })),
    e.stale && h('p', { class: 'mark' }, t('economy.stale')), e.missing.length > 0 && h('p', { class: 'mark' }, t('economy.missing', { names: e.missing.map((m) => t('gauge.' + ({ prices: 'inflation', core_prices: 'core_inflation', three_month: 'three_month' }[m] || m))).join(', ') })),
    e.pressures.length > 0 && h('section', {}, h('h2', {}, t('economy.exposed')), h('ul', { class: 'warnings' }, e.pressures.map((p) => h('li', {}, h('b', {}, t('pressure.' + p)), ' ', t('economy.exposed_list', { names: e.exposed[p].map((name) => t('sector.' + name).toLowerCase()).join(', ') }))))),
    h('div', { class: 'gauges' }, [...e.gauges].sort((a, b) => order.indexOf(b.state) - order.indexOf(a.state)).map((g) => h('section', { class: 'gauge' }, h('h2', {}, t('gauge.' + g.name)), h('p', { class: 'value' }, show(g.name)(g.value), ' ', h('span', { class: 'state ' + g.state }, t('state.' + g.state))),
      h('p', {}, t('gauge.' + g.name + '.why')), line(g.history, show(g.name), t('gauge.' + g.name), { height: 130, monthly: true, axis: plain.has(g.name) ? undefined : (v) => percent(v, 1) }), h('p', { class: 'fine' }, t('gauge.date', { day: day(g.day) }), g.year_ago !== null ? ' ' + t('gauge.year_ago', { value: show(g.name)(g.year_ago) }) : '')))),
    h('p', { class: 'fine' }, t('economy.source')));
}

function results(table, months = [3, 6, 12]) {
  return h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, h('th', {}, t('col.rating')), months.map((m) => h('th', {}, t('record.after', { n: m, count: m }))))), h('tbody', {}, ['attractive', 'fair', 'expensive', 'avoid'].filter((v) => table[v]).map((v) => h('tr', {}, h('th', { scope: 'row' }, t('verdict.' + v)), months.map((m) => { const cell = table[v][m]; return h('td', {}, cell ? [percent(cell.average, 1, true), h('small', {}, t('record.cell', { ahead: percent(cell.ahead, 0), n: cell.count, count: number(cell.count, 0) }))] : t('none')); })))));
}

const pastWarning = (past) => past && !past.beats && h('p', { class: 'mark' }, t('ideas.past', { lead: percent(Math.abs(past.lead), 1) }));

function pastResults(past) {
  const cell = (v) => past.summary[v][12];
  return h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, ['rating', 'average_lead', 'typical_lead', 'fell', 'ratings'].map((c) => h('th', {}, t('col.' + c))))),
    h('tbody', {}, ['attractive', 'fair', 'expensive', 'avoid'].filter(cell).map((v) => h('tr', {}, h('th', { scope: 'row' }, t('verdict.' + v)), h('td', {}, percent(cell(v).average, 1, true)), h('td', {}, percent(cell(v).typical, 1, true)), h('td', {}, percent(past.fell[v], 0)), h('td', {}, number(cell(v).count, 0))))));
}

export async function recordPage(root, alive) {
  document.title = `${t('nav.record')} | Stocker`;
  const r = await load(root, alive, 'record', 'record.loading', () => recordPage(root, alive));
  if (!r) return;
  const known = Object.keys(r.summary).length > 0, past = r.past;
  const old = { prediction: 0, paper_trade: 0, alert: 0 }; r.archive.forEach((a) => { old[a.kind] += 1; });
  put(root, h('h1', {}, t(known ? 'record.title' : 'record.title_waiting')), h('p', { class: 'intro' }, r.first ? t('record.since', { day: day(r.first), n: r.ratings.length, count: r.ratings.length }) : t('record.empty')),
    testSection(),
    known && [results(r.summary), h('p', { class: 'fine' }, t('record.how'))],
    past && h('section', {}, h('h2', {}, t('past.title')), h('p', {}, t(past.beats ? 'past.beats' : 'past.fails', { from: day(past.from, 'month'), to: day(past.to, 'month'), lead: percent(Math.abs(past.lead), 1) })), pastResults(past), h('p', {}, t('past.avoid', { attractive: percent(past.fell.attractive, 0), avoid: percent(past.fell.avoid, 0) })), h('ul', { class: 'data-notes' }, ['past.weights', 'past.rules', 'past.twice', 'past.survivors', 'past.costs'].map((k) => h('li', {}, t(k, { first: percent(past.first_lead, 2, true), lead: percent(past.lead, 2, true), companies: number(past.companies, 0), dates: number(past.dates, 0), cost: percent(past.cost, 2) }))))),
    r.ratings.length > 0 && h('details', { class: 'more', open: r.ratings.length < 15 }, h('summary', {}, t('record.all', { n: r.ratings.length, count: r.ratings.length })), h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, ['day', 'company', 'rating', 'price'].map((c) => h('th', {}, t('col.' + c))), [3, 6, 12].map((m) => h('th', {}, t('record.after', { n: m, count: m }))))), h('tbody', {}, r.ratings.map((x) => h('tr', {}, h('td', {}, day(x.day, 'short')), h('th', { scope: 'row' }, h('a', { href: '#/company/' + encodeURIComponent(x.symbol) }, x.symbol)), h('td', {}, t('verdict.' + x.verdict)), h('td', {}, money(x.price, x.currency)), [3, 6, 12].map((m) => h('td', {}, x.outcomes[m] ? percent(x.outcomes[m].ahead, 1, true) : t(x.no_price.includes(m) ? 'record.no_price' : 'record.not_yet')))))))),
    r.archive.length > 0 && h('details', { class: 'more' }, h('summary', {}, t('record.archive')), h('p', {}, t('record.archive_why')), h('table', { class: 'plain-table' }, h('tbody', {}, r.archive.map((a) => { let b = {}; try { b = JSON.parse(a.body); } catch { /* shown as it is */ } return h('tr', {}, h('td', {}, day(a.day, 'short')), h('td', {}, t('archive.' + a.kind)), h('td', {}, a.symbol), h('td', {}, [b.action, b.strategy, b.status, b.message].filter(Boolean).join(', ')), h('td', {}, b.entry_price ? money(b.entry_price) : '')); })))));
}

export async function alertsPage(root, alive) {
  document.title = `${t('nav.alerts')} | Stocker`;
  const a = await load(root, alive, 'alerts', 'alerts.loading', () => alertsPage(root, alive));
  if (!a) return;
  const check = h('button', { class: 'plain', onclick: async () => { check.disabled = true; check.textContent = t('alerts.checking'); try { await api('alerts/check', { method: 'POST' }); } catch (error) { note(explain(error), 'bad'); } if (alive()) alertsPage(root, alive); } }, t('alerts.check'));
  const words = (x) => { const p = { ...x.params }; for (const k of ['price', 'limit']) if (k in p) p[k] = price(p[k], p.currency); if (p.period) p.period = day(p.period); if (p.reason) p.reason = t('reason.' + p.reason); return t('alert.' + x.kind, p); };
  put(root, h('h1', {}, a.unseen ? t('alerts.new', { n: a.unseen, count: a.unseen }) : t('alerts.none_new')), h('p', { class: 'intro' }, t('alerts.what')),
    a.alerts.length > 0 && h('ul', { class: 'alerts' }, a.alerts.map((x) => h('li', { class: x.seen ? '' : 'new' }, x.symbol ? h('a', { href: '#/company/' + encodeURIComponent(x.symbol) }, x.symbol) : h('a', { href: '#/record' }, t('nav.record')), ' ', words(x), h('small', {}, day(x.made))))),
    h('div', { class: 'buttons' }, check), h('p', { class: 'fine' }, a.checked ? t('alerts.checked', { day: day(a.checked) }) : t('alerts.never')));
  if (a.unseen) { api('alerts/seen', { method: 'POST' }).then(() => document.dispatchEvent(new Event('seen'))).catch(() => {}); }
}

export async function settingsPage(root, alive, restart) {
  document.title = `${t('nav.settings')} | Stocker`;
  const v = await load(root, alive, 'settings', 'settings.loading', () => settingsPage(root, alive, restart));
  if (!v) return;
  Object.assign(state.settings, v);
  const save = async (change, quiet) => { try { Object.assign(state.settings, await api('settings', { body: change })); if (!quiet) note(t('settings.saved'), 'good'); return true; } catch (error) { note(explain(error), 'bad'); return false; } };
  const choice = (name, values, after) => h('fieldset', { class: 'choices' }, h('legend', {}, t('settings.' + name)), values.map((value) => h('label', {}, h('input', { type: 'radio', name, value, checked: v[name] === value, onchange: async () => { if (await save({ [name]: value }, true)) after(value); } }), h('span', {}, t(`settings.${name}.${value}`)))));
  const contact = h('input', { type: 'email', value: v.sec_contact, autocomplete: 'off' });
  const claude = h('div', { class: 'connection' }), updates = h('p', { role: 'status' }), copied = h('p', { role: 'status' });
  const look = async () => {
    updates.className = ''; updates.textContent = t('settings.looking');
    try {
      const u = await api('update');
      if (!u.newest) updates.textContent = t('settings.newest', { version: u.current });
      else if (u.managed_by_git) updates.textContent = t('error.update_by_git');
      else put(updates, t('settings.found', { version: u.newest }) + ' ', h('button', { class: 'plain', onclick: async () => { updates.textContent = t('settings.installing'); try { const done = await api('update', { method: 'POST' }); updates.textContent = t('settings.installed', { version: done.installed }); } catch (error) { updates.className = 'bad'; updates.textContent = explain(error); } } }, t('settings.install')));
    } catch (error) { updates.className = 'bad'; updates.textContent = explain(error); }
  };
  put(root, h('h1', {}, t('nav.settings')),
    h('section', { class: 'settings' }, h('h2', {}, t('settings.look')), choice('language', ['en', 'bg'], async (value) => { await loadWords(value); restart(); }), choice('theme', ['system', 'light', 'dark'], restart), choice('currency', ['USD', 'EUR'], () => note(t('settings.saved'), 'good'))),
    h('section', { class: 'settings' }, h('h2', {}, t('settings.claude')), h('p', {}, t('settings.claude_why')), claude, h('p', { class: 'fine' }, t('settings.no_charges')), h('p', { class: 'fine' }, t('settings.claude_data'))),
    h('section', { class: 'settings' }, h('h2', {}, t('settings.reports')), h('p', {}, t('settings.reports_why')), h('form', { novalidate: true, onsubmit: (e) => { e.preventDefault(); save({ sec_contact: contact.value }); } }, h('label', {}, t('settings.email'), contact), h('div', { class: 'buttons' }, h('button', { class: 'plain' }, t('settings.save'))))),
    h('section', { class: 'settings' }, h('h2', {}, t('settings.data')), h('p', {}, t('settings.folder', { folder: v.folder })), h('div', { class: 'buttons' }, h('button', { class: 'plain', onclick: async () => { try { copied.className = ''; copied.textContent = t('settings.copied', { path: (await api('backup', { method: 'POST' })).path }); } catch (error) { copied.className = 'bad'; copied.textContent = explain(error); } } }, t('settings.backup')), h('a', { class: 'plain button', href: '/api/transactions.csv', download: 'stocker-transactions.csv' }, t('portfolio.export'))), copied),
    h('section', { class: 'settings' }, h('h2', {}, t('settings.version', { version: v.version })), h('div', { class: 'buttons' }, h('button', { class: 'plain', onclick: look }, t('settings.look_updates'))), updates, h('p', { class: 'fine' }, t('settings.advice'))));
  connection(claude);
}

const INSTALL = 'irm https://claude.ai/install.ps1 | iex';

/** Whether Claude Code is there and signed in with a subscription, and what to do when it is not. */
async function connection(box, fresh = false) {
  put(box, h('p', { class: 'loading', role: 'status' }, t('settings.claude_checking')));
  let found;
  try { found = (await api('claude' + (fresh ? '?fresh=1' : ''))).state; } catch (error) { put(box, problem(error, () => connection(box, true))); return; }
  const again = h('button', { class: 'plain', onclick: () => connection(box, true) }, t('settings.check_again'));
  const window = h('button', { class: found === 'ready' ? 'plain' : 'main', onclick: async () => { try { await api('claude-window', { method: 'POST' }); } catch (error) { note(explain(error), 'bad'); } } }, t('settings.open_claude'));
  const copy = h('button', { class: 'main', onclick: async () => { try { await navigator.clipboard.writeText(INSTALL); copy.textContent = t('settings.copied_line'); } catch { getSelection().selectAllChildren(box.querySelector('code')); } } }, t('settings.copy'));
  put(box, h('p', { class: found === 'ready' ? 'connected' : 'mark', role: 'status' }, t('settings.claude_state.' + found)),
    found === 'missing' && [h('ol', {}, h('li', {}, t('settings.install_1'), h('code', { class: 'line' }, INSTALL)), h('li', {}, t('settings.install_2'))), h('div', { class: 'buttons' }, copy, again)],
    (found === 'signed_out' || found === 'paid_key') && h('ol', {}, ['1', '2', '3'].map((n) => h('li', {}, t('settings.sign_in_' + n)))),
    found !== 'missing' && h('div', { class: 'buttons' }, window, again));
}

export { headline };
