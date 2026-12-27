// The frame: side list, addresses and start.
import { api, explain, h, loadWords, note, price, put, state, t } from './lib.js';
import { smallRuler } from './draw.js';
import { companyPage } from './company.js';
import { portfolioPage } from './portfolio.js';
import { alertsPage, companiesPage, comparePage, economyPage, ideasPage, recordPage, settingsPage } from './pages.js';

const page = document.getElementById('page'), side = document.getElementById('side');
const PLACES = ['portfolio', 'companies', 'ideas', 'economy', 'record'];
let turn = 0;

function theme() {
  const chosen = state.settings.theme;
  document.documentElement.dataset.theme = chosen === 'light' || chosen === 'dark' ? chosen : matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function drawSide() {
  const [where, what] = here(), active = where === 'company' || where === 'compare' ? 'companies' : where;
  const entry = (name, extra) => h('a', { href: '#/' + name, 'aria-current': active === name ? 'page' : null }, t('nav.' + name), extra);
  const followed = state.followed;
  put(side, h('p', { class: 'brand' }, 'Stocker'), h('div', { class: 'places' }, PLACES.map((name) => entry(name))),
    h('h2', {}, t('nav.followed')),
    h('div', { class: 'followed' }, followed === null ? h('p', {}, t('nav.loading')) : followed.length === 0 ? h('p', {}, t('nav.none')) : followed.map((c) => h('a', { href: '#/company/' + encodeURIComponent(c.symbol), 'aria-current': where === 'company' && what === c.symbol ? 'page' : null, title: c.error ? t('nav.failed') : t('verdict.' + c.verdict) }, h('span', {}, c.name || c.symbol), h('span', { class: 'price' }, c.price ? price(c.price, c.currency) : t('none')), smallRuler(c.range || null, c.price)))),
    h('div', { class: 'places low' }, entry('alerts', state.unseen ? h('span', { class: 'count', 'aria-label': t('alerts.new', { n: state.unseen, count: state.unseen }) }, String(state.unseen)) : null), entry('settings')));
}

async function refreshSide() {
  try { state.followed = await api('companies'); } catch (error) { state.followed = []; note(explain(error), 'bad'); }
  drawSide();
}

async function refreshAlerts() {
  try { state.unseen = (await api('alerts')).unseen; drawSide(); } catch { /* the page itself reports failures */ }
}

const here = () => { const [, where = '', ...rest] = location.hash.split('/'); return [where || 'portfolio', decodeURIComponent(rest.join('/'))]; };

function show() {
  const mine = ++turn, alive = () => mine === turn, [where, what] = here();
  document.querySelectorAll('dialog').forEach((d) => d.close());
  drawSide(); page.scrollTop = 0; page.focus({ preventScroll: true });
  // Each page gets its own box, so an answer that comes late cannot land on another page.
  const root = h('div', { class: 'page ' + where });
  put(page, root);
  const pages = { portfolio: () => portfolioPage(root, alive), companies: () => companiesPage(root, alive), company: () => companyPage(root, what, alive), compare: () => comparePage(root, what, alive), ideas: () => ideasPage(root, alive), economy: () => economyPage(root, alive), record: () => recordPage(root, alive), alerts: () => alertsPage(root, alive), settings: () => settingsPage(root, alive, () => { theme(); show(); refreshSide(); }) };
  if (pages[where]) pages[where](); else location.hash = '#/portfolio';
}

function welcome() {
  if (state.settings.move_problem) note(t('moved.failed', { detail: state.settings.move_problem }), 'bad');
  const m = state.settings.moved;
  if (!m || state.settings.moved_seen) return;
  const close = () => { box.remove(); api('settings', { body: { moved_seen: true } }).catch((error) => note(explain(error), 'bad')); };
  const box = h('dialog', { class: 'sheet' }, h('h2', {}, t('moved.title')), h('p', {}, t('moved.text', { holdings: m.holdings, watched: m.watched, predictions: m.predictions })), h('p', { class: 'fine' }, t('moved.backup', { path: m.backup })),
    m.skipped.length > 0 && [h('p', { class: 'bad' }, t('moved.skipped')), h('ul', {}, m.skipped.map((x) => h('li', {}, x)))], h('div', { class: 'buttons' }, h('button', { class: 'main', onclick: close }, t('moved.ok'))));
  box.addEventListener('cancel', close); document.body.append(box); box.showModal();
}

async function start() {
  try { state.settings = await api('settings'); } catch (error) { state.settings = { language: 'en' }; await loadWords('en'); put(page, h('p', { class: 'bad' }, explain(error))); return; }
  await loadWords(state.settings.language); theme();
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', theme);
  addEventListener('hashchange', show);
  document.addEventListener('followed', refreshSide); document.addEventListener('traded', () => { refreshSide(); show(); });
  document.addEventListener('seen', () => { state.unseen = 0; drawSide(); });
  show(); welcome(); refreshSide(); refreshAlerts(); setInterval(refreshAlerts, 300000);
}

start();
