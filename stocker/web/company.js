// One company: the verdict, the price ruler, the five questions and Claude's reading.
import { api, big, day, explain, h, has, lang, link, measure, money, note, number, percent, price, problem, put, state, t } from './lib.js';
import { line, pairs, ruler, strip } from './draw.js';
import { recordTrade } from './forms.js';

const strength = (score) => score === null || score === undefined ? null : score >= 65 ? 'strong' : score >= 45 ? 'sound' : 'weak';

export function headline(c) {
  const params = { name: c.name };
  if (c.range) { params.buy = price(c.range.buy_below, c.currency); params.middle = price(c.range.middle, c.currency); params.high = price(c.range.high, c.currency); }
  const how = strength(c.scores.business);
  const reason = c.reasons[0];
  for (const key of [`headline.${c.verdict}.${reason}`, `headline.${c.verdict}.${how}`]) if (has(key)) return t(key, params);
  return t(`headline.${c.verdict}`, params);
}

const lead = {
  business: (c) => ({ bank: 'return_on_equity', insurer: 'return_on_equity', property: 'ffo_to_assets' }[c.kind] || 'return_on_capital'),
  debts: (c) => ({ bank: 'equity_to_assets', insurer: 'equity_to_assets' }[c.kind] || 'interest_cover'),
  cash: (c) => c.kind === 'property' ? 'cash_per_ffo' : 'cash_per_profit',
  growth: (c) => ['bank', 'insurer'].includes(c.kind) ? 'book_growth' : 'sales_growth',
};

function sentence(c, answer) {
  const q = answer.question;
  if (q === 'price') {
    if (!c.multiple) return t('say.price.none');
    return t('say.price', { multiple: number(c.multiple, 0) }) + (c.typical_multiple ? ' ' + t('say.typical', { value: number(c.typical_multiple, 0) }) : '');
  }
  if (!answer.applies) return t('say.not_used.' + q);
  if (answer.score === null) return t('say.no_score');
  const name = lead[q](c), part = answer.parts.find((p) => p.name === name);
  if (!part) return t('say.see_parts');
  let key = `say.${name}`, value = measure(name, part.value);
  if (name === 'interest_cover') { if (part.value >= 50) key += '.none'; else value = number(part.value, 1); }
  if (/_growth$/.test(name)) { if (part.value < 0) { key += '.down'; value = percent(-part.value); } }
  const inCash = name.startsWith('cash_per_');
  if (inCash) value = money(part.value, c.statement_currency);
  const typical = part.typical !== null && !inCash && !(name === 'interest_cover' && part.typical >= 50) ? ' ' + t('say.typical', { value: name === 'interest_cover' ? number(part.typical, 1) : measure(name, part.typical) }) : '';
  return t(key, { value, one: money(1, c.statement_currency, 0) }) + typical;
}

function question(c, answer) {
  const rows = answer.parts.map((p) => h('tr', {}, h('th', { scope: 'row' }, t('measure.' + p.name), h('small', {}, t('measure.' + p.name + '.how'))), h('td', {}, measure(p.name, p.value)), h('td', {}, p.typical === null ? '' : measure(p.name, p.typical))));
  const label = answer.score === null ? t('strip.none') : t('strip.label', { score: number(answer.score, 0), n: answer.peers.length });
  return h('details', { class: 'question' }, h('summary', {},
    h('h3', {}, t('question.' + answer.question)), h('p', {}, sentence(c, answer)), strip(answer.score, answer.peers, label)),
  rows.length ? h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, h('th', {}, t('col.ratio')), h('th', {}, c.name), h('th', {}, t('col.typical')))), h('tbody', {}, rows))
    : h('p', { class: 'fine' }, answer.question === 'price' ? t('price.explain') : t('say.no_parts')));
}

// Claude -------------------------------------------------------------------

const UNITS = { percent: (v) => percent(v), number: (v) => number(v, 2) };
function figure(fact) {
  if (UNITS[fact.unit]) return UNITS[fact.unit](fact.value);
  const [currency, , share] = fact.unit.split(' ');
  return share ? money(fact.value, currency) : big(fact.value, currency);
}

function point(p, figures) {
  const text = p.text.split(/(\{\{\s*[a-z0-9_]+\s*\}\})/).map((piece) => {
    const name = /^\{\{\s*([a-z0-9_]+)\s*\}\}$/.exec(piece);
    if (!name) return piece;
    return figures[name[1]] ? h('b', { class: 'figure', title: t('claude.from_stocker') }, figure(figures[name[1]])) : h('span', { class: 'bad' }, `[${name[1]}]`);
  });
  const flags = p.flags.map((f) => h('small', { class: f.code === 'figure_from_source' ? 'flag mild' : 'flag' }, t('flag.' + f.code, { what: f.what })));
  return [text, p.source && [' ', link(p.source, t('claude.source'))], flags];
}

const list = (title, points, figures, className) => points && points.length ? [h('h4', { class: className }, title), h('ul', {}, points.map((p) => h('li', {}, point(p, figures))))] : null;

function shownReading(row) {
  const b = row.body.content, f = row.body.figures;
  return [
    b.case_state && h('p', { class: 'case ' + b.case_state }, t('claude.case.' + b.case_state)),
    h('p', { class: 'lead' }, point(b.summary, f)),
    list(t('claude.for'), b.case_for, f), list(t('claude.against'), b.case_against, f, 'risk'),
    list(t('claude.changed'), b.changed, f), list(t('claude.still_true'), b.still_true, f),
    list(t('claude.would_change'), b.would_change, f), list(t('claude.doubts'), b.doubts, f),
    b.next_dates && b.next_dates.length ? [h('h4', {}, t('claude.next')), h('ul', {}, b.next_dates.map((e) => h('li', {}, h('b', {}, /^\d{4}-\d\d-\d\d$/.test(e.date) ? day(e.date) : e.date), ' ', point(e, f))))] : null,
    h('p', { class: 'fine' }, t('claude.made', { day: day(row.made), period: day(row.period_end) }), ' ', row.body.report_problem ? t('claude.reports.' + row.body.report_problem) : t('claude.reports.read')),
  ];
}

const shownAnswer = (row) => h('details', { class: 'asked' }, h('summary', {}, row.question), h('ul', {}, row.body.content.answer.map((p) => h('li', {}, point(p, row.body.figures)))),
  row.body.content.not_known.length ? [h('h4', {}, t('claude.not_known')), h('ul', {}, row.body.content.not_known.map((p) => h('li', {}, point(p, row.body.figures))))] : null, h('p', { class: 'fine' }, day(row.made)));

function claudePanel(c, reload, held) {
  const box = h('section', { class: 'sheet claude' });
  const draw = () => {
    const { reading, check, questions } = c.claude, ready = state.settings.claude_key;
    const status = h('div', { class: 'status', role: 'status' });
    const ask = async (body) => {
      box.querySelectorAll('button, textarea, input').forEach((b) => { b.disabled = true; });
      try {
        const { job } = await api(`claude/${encodeURIComponent(c.symbol)}`, { body });
        for (;;) {
          const now = await api(`claude/jobs/${job}`);
          if (now.state === 'failed') throw Object.assign(new Error('x'), { job: now.error });
          if (now.state === 'done') break;
          status.textContent = t('claude.state.' + now.state);
          await new Promise((done) => setTimeout(done, 1200));
          if (!box.isConnected) return;
        }
        c.claude = (await api(`company/${encodeURIComponent(c.symbol)}`)).claude;
        draw();
      } catch (error) {
        const shown = error.job ? { code: error.job.code, params: error.job.params } : error;
        box.querySelectorAll('button, textarea, input').forEach((b) => { b.disabled = false; });
        const text = error.job ? (has('error.' + shown.code) ? t('error.' + shown.code, { ...shown.params, limit: money(shown.params.limit || 0), spent: money(shown.params.spent || 0) }) : t('error.claude_failed')) : explain(error);
        put(status, h('p', { class: 'bad' }, text), h('p', { class: 'fine' }, t('claude.rest_works')));
      }
    };
    const old = reading && reading.period_end < c.period_end;
    const words = h('textarea', { rows: 2, maxlength: 1000, 'aria-label': t('claude.ask_label', { name: c.name }), placeholder: t('claude.ask_hint') });
    const share = h('input', { type: 'checkbox' });
    put(box, h('h2', {}, t('claude.title')),
      check && check.period_end === c.period_end ? h('div', { class: 'check' }, h('h3', {}, t('claude.check_title')), shownReading(check)) : '',
      reading ? h('div', {}, shownReading(reading)) : h('p', {}, t(ready ? 'claude.none' : 'claude.no_key')),
      old ? h('p', { class: 'mark' }, t('claude.old')) : '',
      ready ? h('div', { class: 'buttons' },
        (!reading || old || reading.language !== lang()) && h('button', { class: 'main', onclick: () => ask({ kind: 'reading' }) }, t('claude.read')),
        held && (!check || check.period_end !== c.period_end) && h('button', { class: 'plain', onclick: () => ask({ kind: 'check' }) }, t('claude.check'))) : h('p', {}, h('a', { href: '#/settings' }, t('claude.set_up'))),
      status,
      questions.length ? h('div', { class: 'questions' }, h('h3', {}, t('claude.questions')), questions.map(shownAnswer)) : '',
      ready ? h('form', { onsubmit: (e) => { e.preventDefault(); if (words.value.trim().length > 2) ask({ kind: 'question', question: words.value, holding: share.checked }); else words.focus(); } },
        words, held && h('label', { class: 'tick-box' }, share, t('claude.share_holding')), h('button', { class: 'plain' }, t('claude.ask'))) : '');
  };
  draw();
  return box;
}

// The page --------------------------------------------------------------------

function warnings(c) {
  const shown = c.warnings.map((w) => {
    const p = {};
    for (const [k, v] of Object.entries(w.params)) p[k] = ['cover', 'years'].includes(k) ? number(v, 1) : ['share', 'change', 'rate', 'now', 'usual'].includes(k) ? percent(v) : big(v, c.statement_currency);
    if ('years' in w.params) p.n = Math.round(w.params.years);
    return h('li', { class: w.severe ? 'severe' : '' }, t('warning.' + w.code, p));
  });
  for (const pressure of c.exposed) shown.push(h('li', {}, t('exposed.' + pressure)));
  return shown.length ? h('section', {}, h('h2', {}, t('company.watch_for')), h('ul', { class: 'warnings' }, shown)) : null;
}

function workings(c) {
  const facts = { cash_flows: (f) => 'growth' in f && 'margin' in f ? t('view.cash_flows.how', { growth: percent(f.growth), margin: percent(f.margin), rate: percent(f.rate) }) : 'return' in f ? t('view.book.how', { ret: percent(f.return), rate: percent(f.rate) }) : t('view.property.how', { rate: percent(f.rate), growth: percent(f.growth) }), history: (f) => t('view.history.how', { multiple: number(f.multiple, 1) }), industry: (f) => t('view.industry.how', { multiple: number(f.multiple, 1) }) };
  const rows = c.views.map((v) => h('tr', {}, h('th', { scope: 'row' }, t('view.' + v.name), h('small', {}, facts[v.name](v.facts))), ['low', 'middle', 'high'].map((k) => h('td', {}, price(v[k], c.currency)))));
  return h('details', { class: 'more' }, h('summary', {}, t('company.workings')),
    rows.length ? h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, h('th', {}, t('col.view')), h('th', {}, t('col.cautious')), h('th', {}, t('col.middle')), h('th', {}, t('col.hopeful')))), h('tbody', {}, rows, h('tr', { class: 'sum' }, h('th', { scope: 'row' }, t('col.together')), ['low', 'middle', 'high'].map((k) => h('td', {}, price(c.range[k], c.currency)))))) : h('p', {}, t('company.no_range')),
    c.margin && h('p', {}, t('company.margin', { margin: percent(c.margin, 0), buy: price(c.range.buy_below, c.currency) })),
    c.growth_in_price !== null && c.growth_used !== null && h('p', {}, t('company.growth_in_price', { implied: percent(c.growth_in_price), used: percent(c.growth_used) })),
    c.dupont && h('p', {}, t('company.dupont', { margin: percent(c.dupont.margin), turnover: number(c.dupont.turnover, 2), borrowing: number(c.dupont.borrowing, 2), ret: percent(c.dupont.return) })),
    c.trend && h('p', {}, t('company.trend', { company: percent(c.trend.company, 0, true), market: percent(c.trend.market, 0, true) })),
    c.peers.length > 0 && h('p', {}, t('company.peers'), ' ', c.peers.map((p, i) => [i ? ', ' : '', h('a', { href: '#/company/' + encodeURIComponent(p.symbol) }, p.name)])));
}

function statements(c) {
  const names = ['revenue', 'operating_income', 'net_income', 'operating_cash_flow', 'capex', 'dividends', 'buybacks', 'assets', 'equity', 'cash', 'long_debt', 'short_debt'];
  const used = names.filter((n) => c.years.some((y) => n in y) || n in c.latest), years = c.years.slice(-6);
  return h('details', { class: 'more' }, h('summary', {}, t('company.statements')), h('div', { class: 'wide' }, h('table', { class: 'plain-table figures' },
    h('thead', {}, h('tr', {}, h('th', {}, ''), years.map((y) => h('th', {}, day(y.end, 'month'))), h('th', {}, t('col.latest')), h('th', {}, t('col.source')))),
    h('tbody', {}, used.map((n) => h('tr', {}, h('th', { scope: 'row' }, t('line.' + n)), years.map((y) => h('td', {}, n in y ? big(y[n], c.statement_currency) : t('none'))), h('td', {}, n in c.latest ? big(c.latest[n], c.statement_currency) : t('none')),
      h('td', {}, c.sources[n] ? (c.sources[n].link ? link(c.sources[n].link, `${c.sources[n].form} ${day(c.sources[n].filed, 'short')}`) : t('source.' + c.source)) : '')))))));
}

export async function companyPage(root, symbol, alive) {
  put(root, h('p', { class: 'loading' }, t('company.loading', { symbol })));
  let c;
  try { c = await api('company/' + encodeURIComponent(symbol)); } catch (error) { if (alive()) put(root, problem(error, () => companyPage(root, symbol, alive))); return; }
  if (!alive()) return;
  let held = false;
  const claudeSpot = h('div', {}), newsSpot = h('div', {});
  const follow = h('button', { class: 'plain', 'aria-pressed': String(c.watched), onclick: async () => {
    try { await api('watch', { body: { symbol: c.symbol, on: !c.watched } }); c.watched = !c.watched; follow.textContent = t(c.watched ? 'company.following' : 'company.follow'); follow.setAttribute('aria-pressed', String(c.watched)); document.dispatchEvent(new Event('followed')); } catch (error) { note(explain(error), 'bad'); }
  } }, t(c.watched ? 'company.following' : 'company.follow'));
  const again = async () => {
    put(root, h('p', { class: 'loading' }, t('company.loading', { symbol })));
    try { await api(`company/${encodeURIComponent(symbol)}?fresh=1`); } catch (error) { note(explain(error), 'bad'); }
    if (alive()) companyPage(root, symbol, alive);
  };
  const about = [c.name, c.symbol, t('sector.' + c.sector)].join(', ');
  const sayNotes = c.notes.filter((n) => has('data.' + n));
  const profit = c.years.slice(-6).map((y) => ({ name: y.end.slice(0, 4), a: y.net_income ?? null, b: y.operating_cash_flow ?? null }));
  if (c.latest.net_income !== undefined && c.period_end !== c.years.at(-1)?.end) profit.push({ name: t('col.latest_short'), a: c.latest.net_income, b: c.latest.operating_cash_flow ?? null });
  put(root, 
    h('header', { class: 'top' }, h('p', {}, about), h('div', { class: 'buttons' }, h('a', { class: 'plain button', href: `#/compare/${encodeURIComponent([c.symbol, ...c.peers.slice(0, 3).map((p) => p.symbol)].join(','))}` }, t('company.compare')), follow, h('button', { class: 'main', onclick: () => recordTrade({ symbol: c.symbol, price: c.price }) }, t('company.buy')))),
    h('div', { class: 'verdict' }, h('p', { class: 'badge ' + c.verdict }, t('verdict.' + c.verdict)), h('h1', {}, headline(c))),
    ruler(c.range, c.price, c.currency),
    h('p', { class: 'fine' }, t('company.dates', { price: c.price_time ? day(c.price_time) : t('unknown'), period: day(c.period_end), filed: day(c.filed) }), ' ', c.next_report ? t('company.next_report', { day: day(c.next_report) }) : '', ' ', h('button', { class: 'text', onclick: again }, t('company.refresh'))),
    c.stale && h('p', { class: 'mark' }, t('data.stale', { day: day(c.fetched) })),
    sayNotes.length > 0 && h('ul', { class: 'data-notes' }, sayNotes.map((n) => h('li', {}, t('data.' + n)))),
    h('div', { class: 'columns' },
      h('div', {}, h('section', {}, h('h2', {}, t('company.questions')), h('p', { class: 'hint' }, c.peers.length ? t('company.strip_hint', { name: c.name, n: c.peers.length }) : t('company.strip_hint_alone', { name: c.name })), c.answers.map((a) => question(c, a))),
        warnings(c),
        c.kind !== 'bank' && c.kind !== 'insurer' && profit.some((p) => p.a !== null && p.b !== null) && h('section', {}, h('h2', {}, t('company.profit_cash')), pairs(profit, [t('line.net_income'), t('line.operating_cash_flow')], (v) => big(v, c.statement_currency), t('company.profit_cash'))),
        c.history.length > 10 && h('section', {}, h('h2', {}, t('company.price_history')), line(c.history, (v) => money(v, c.currency), t('company.price_history'), { axis: (v) => money(v, c.currency, v >= 10 ? 0 : 2) })),
        workings(c), statements(c)),
      h('div', {}, claudeSpot, newsSpot)));
  document.title = `${c.name} | Stocker`;
  const place = () => put(claudeSpot, claudePanel(c, null, held));
  place();
  api('holding/' + encodeURIComponent(c.symbol)).then((mine) => { if (mine.held && alive()) { held = true; place(); } }).catch(() => {});
  api('news/' + encodeURIComponent(c.symbol)).then((items) => { if (items.length && alive()) put(newsSpot, h('section', { class: 'news' }, h('h2', {}, t('company.news')), h('ul', {}, items.map((n) => h('li', {}, link(n.url, n.title), h('small', {}, `${n.publisher}, ${day(n.date, 'short')}`)))))); })
    .catch((error) => { if (alive()) put(newsSpot, h('section', { class: 'news' }, h('h2', {}, t('company.news')), h('p', { class: 'fine' }, explain(error)))); });
}
