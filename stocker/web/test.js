// The forward test on the Track record page: what Stocker and Claude said, and how it turned out.
import { api, day, explain, Failure, h, note, number, percent, problem, put, t } from './lib.js';
import { point } from './company.js';

const SIDES = ['claude', 'stocker'];
const MONTHS = [3, 6, 12];

function later(date, days) {
  const when = new Date(date + 'T12:00:00');
  when.setDate(when.getDate() + days);
  return when.toISOString().slice(0, 10);
}

function outcomes(test) {
  const cell = (side, m) => {
    const found = (test.results[m] || {})[side === 'list' ? 'claude' : side] || (side === 'list' && (test.results[m] || {}).stocker);
    if (!found) return h('td', {}, t('record.not_yet'));
    if (side === 'list') return h('td', {}, percent(found.list, 1, true));
    return h('td', {}, percent(found.average, 1, true), h('small', {}, t('test.cell', { ahead: number(found.ahead, 0), n: found.rounds, count: number(found.rounds, 0) })));
  };
  const lost = Object.values(test.results).flatMap((sides) => Object.values(sides)).reduce((sum, x) => sum + x.lost, 0);
  const year = test.results[12] || {};
  return [
    h('table', { class: 'plain-table' }, h('thead', {}, h('tr', {}, h('th', {}, t('test.col.who')), MONTHS.map((m) => h('th', {}, t('record.after', { n: m, count: m }))))),
      h('tbody', {}, [...SIDES, 'list'].map((side) => h('tr', {}, h('th', { scope: 'row' }, t('test.' + side)), MONTHS.map((m) => cell(side, m)))))),
    lost > 0 && h('p', { class: 'fine' }, t('test.lost', { n: lost, count: number(lost, 0) })),
    SIDES.filter((side) => year[side] && year[side].enough).map((side) => h('p', { class: 'mark' }, t(`test.${year[side].passed ? 'passed' : 'not_passed'}.${side}`))),
    !SIDES.some((side) => year[side] && year[side].enough) && h('p', { class: 'mark' }, t('test.early', { needed: number(test.needed, 0) })),
  ];
}

function reasons(view) {
  const c = view.content, part = (title, points, className) => points.length > 0 && [h('h4', { class: className }, title), h('ul', {}, points.map((p) => h('li', {}, point(p, view.figures))))];
  return [h('p', {}, point(c.summary, view.figures)), (c.case_for.length > 0 || c.case_against.length > 0) && h('details', {}, h('summary', {}, t('test.why')), part(t('claude.for'), c.case_for), part(t('claude.against'), c.case_against, 'risk'))];
}

function shownRound(round, open) {
  const picks = (side) => round.companies.filter((c) => c[side] && c[side].verdict === (side === 'stocker' ? 'attractive' : 'ahead')).length;
  const rank = (c) => (c.claude ? c.claude.chance : -1);
  const rows = [...round.companies].sort((a, b) => rank(b) - rank(a));
  return h('details', { class: 'more round', open }, h('summary', {}, t('test.round', { day: day(round.day) })),
    h('p', {}, t('test.round_picks', { total: number(round.count, 0), stocker: number(picks('stocker'), 0), claude: number(picks('claude'), 0) })),
    !round.open && (round.missing.stocker > 0 || round.missing.claude > 0) && h('p', { class: 'fine' }, t('test.round_missing', { stocker: number(round.missing.stocker, 0), claude: number(round.missing.claude, 0) })),
    h('div', { class: 'wide' }, h('table', { class: 'views' }, h('thead', {}, h('tr', {}, h('th', {}, t('col.company')), h('th', {}, 'Stocker'), h('th', { colspan: 2 }, t('test.chance')))),
      h('tbody', {}, rows.map((c) => h('tr', {}, h('th', { scope: 'row' }, h('a', { href: '#/company/' + encodeURIComponent(c.symbol) }, c.name), c.name !== c.symbol && h('small', {}, c.symbol)),
        h('td', {}, c.stocker ? h('span', { class: 'badge ' + c.stocker.verdict }, t('verdict.' + c.stocker.verdict)) : t('none')),
        c.claude ? [h('td', { class: 'chance' }, percent(c.claude.chance / 100, 0), h('small', {}, t('test.stance.' + c.claude.verdict))), h('td', { class: 'reasons' }, reasons(c.claude))] : h('td', { colspan: 2 }, round.open ? t('test.waiting') : t('none'))))))));
}

export function testSection() {
  const box = h('section', { class: 'forward' }, h('h2', {}, t('test.title')), h('p', { class: 'loading' }, t('test.loading')));
  const opened = new Set();
  let timer = null;

  const act = async (what, body) => {
    try { draw(await api('test/' + what, { method: 'POST', body })); } catch (error) { note(explain(error), 'bad'); refresh(); }
  };
  const refresh = async () => {
    try { const test = await api('test'); if (box.isConnected) draw(test); } catch (error) { if (box.isConnected) put(box, h('h2', {}, t('test.title')), problem(error, refresh)); }
  };

  // Drawing again under a pressed mouse button would lose the click.
  function again(wait) {
    timer = setTimeout(() => { if (box.isConnected) box.matches(':active') ? again(200) : refresh(); }, wait);
  }

  function progress(run) {
    const pause = h('button', { class: 'plain', onclick: () => { pause.disabled = true; pause.textContent = t('test.pausing'); act('pause'); } }, t('test.pause'));
    return h('div', { class: 'working', role: 'status' }, h('p', {}, t('test.running.' + run.side, { done: number(run.done, 0), total: number(run.total, 0) })),
      h('progress', { max: Math.max(run.total, 1), value: run.done }), run.at.length > 0 && h('p', { class: 'fine' }, t('test.now', { symbols: run.at.join(', ') })), run.side === 'claude' && h('div', { class: 'buttons' }, pause));
  }

  function steps(test, newest) {
    const run = test.running;
    if (run && run.running) return progress(run);
    const failed = run ? Object.entries(run.failed) : [];
    const button = (what, text, main) => h('button', { class: main ? 'main' : 'plain', onclick: (e) => { e.target.disabled = true; act(what); } }, text);
    const missing = newest && newest.open ? newest.missing : { stocker: 0, claude: 0 };
    return [
      run && run.stopped && h('p', { class: 'mark', role: 'alert' }, explain(new Failure(run.stopped))),
      failed.length > 0 && h('details', {}, h('summary', { class: 'bad' }, t('test.failed', { n: failed.length, count: number(failed.length, 0) })), h('ul', {}, failed.map(([symbol, error]) => h('li', {}, `${symbol}: `, explain(new Failure(error)))))),
      missing.stocker > 0 && h('div', { class: 'buttons' }, button('stocker', t('test.rate_rest', { n: missing.stocker, count: number(missing.stocker, 0) }))),
      missing.claude > 0 && [h('div', { class: 'buttons' }, button('claude', t('test.ask', { n: missing.claude, count: number(missing.claude, 0) }), true)), h('p', { class: 'fine' }, t('test.ask_why', { day: day(newest.closes) }))],
      test.may_start ? [h('div', { class: 'buttons' }, button('begin', t(newest ? 'test.begin_next' : 'test.begin_first'), true)), h('p', { class: 'fine' }, t('test.begin_why'))] : h('p', { class: 'fine' }, t('test.next', { day: day(test.next) })),
    ];
  }

  function draw(test) {
    clearTimeout(timer);
    const editing = box.querySelector('textarea');
    // While a round runs the page is drawn again and again, so what the user is typing or has opened stays.
    const typed = editing && editing.value !== editing.defaultText ? editing.value : null;
    const listOpen = editing && editing.closest('details').open;
    box.querySelectorAll('details.round').forEach((d) => { if (d.open) opened.add(d.dataset.round); else opened.delete(d.dataset.round); });
    const inner = new Set([...box.querySelectorAll('.reasons details[open]')].map((d) => d.closest('tr').dataset.key));
    const newest = test.rounds[0], text = test.symbols.join(', ');
    const words = h('textarea', { rows: 5, value: typed ?? text, 'aria-label': t('test.edit_label') });
    words.defaultText = text;
    const save = h('button', { class: 'plain' }, t('test.save')), wrong = h('p', { class: 'bad', role: 'alert' });
    const form = h('form', { onsubmit: async (e) => {
      e.preventDefault(); save.disabled = true; save.textContent = t('test.saving'); wrong.textContent = '';
      try { const now = await api('test/list', { body: { symbols: words.value } }); words.value = words.defaultText = now.symbols.join(', '); draw(now); note(t('settings.saved'), 'good'); } catch (error) { wrong.textContent = explain(error); save.disabled = false; save.textContent = t('test.save'); }
    } }, h('label', {}, t('test.edit_label'), words), wrong, h('div', { class: 'buttons' }, save));
    const rounds = test.rounds.map((round) => {
      const shown = shownRound(round, opened.has(String(round.id)));
      shown.dataset.round = String(round.id);
      shown.querySelectorAll('tbody tr').forEach((row) => {
        row.dataset.key = `${round.id} ${row.querySelector('a').getAttribute('href')}`;
        if (inner.has(row.dataset.key)) row.querySelector('.reasons details').open = true;
      });
      return shown;
    });
    put(box, h('h2', {}, t('test.title')), h('p', { class: 'intro' }, t('test.what')), steps(test, newest),
      newest && (Object.keys(test.results).length ? outcomes(test) : h('p', { class: 'fine' }, t('test.first_results', { day: day(later(test.rounds[test.rounds.length - 1].day, 91)) }))),
      rounds, h('details', { class: 'more', open: listOpen }, h('summary', {}, t('test.edit', { n: test.symbols.length, count: number(test.symbols.length, 0) })), h('p', {}, t('test.edit_why')), form, h('p', { class: 'fine' }, t('test.rules'))));
    if (test.running && test.running.running) again(2500);
  }
  refresh();
  return box;
}
