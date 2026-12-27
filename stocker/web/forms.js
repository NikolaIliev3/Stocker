// The form for purchases, sales, dividends and money moved in or out.
import { api, explain, h, note, state, t } from './lib.js';

const KINDS = ['buy', 'sell', 'dividend', 'deposit', 'withdrawal'];

export function symbolField(value, chosen) {
  const list = h('ul', { class: 'found', role: 'listbox', hidden: true });
  const input = h('input', { type: 'text', autocomplete: 'off', spellcheck: 'false', maxlength: 60, role: 'combobox', 'aria-expanded': 'false', 'aria-autocomplete': 'list', placeholder: t('search.hint'), value: value || '' });
  let timer, turn = 0, at = -1;
  const close = () => { list.hidden = true; input.setAttribute('aria-expanded', 'false'); at = -1; };
  const pick = (item) => { turn += 1; input.value = item.symbol; close(); chosen(item.symbol, item.name); };
  input.addEventListener('input', () => {
    clearTimeout(timer);
    const mine = ++turn, words = input.value.trim();
    if (words.length < 1) return close();
    timer = setTimeout(async () => {
      try {
        const items = await api('search?q=' + encodeURIComponent(words));
        if (mine !== turn) return;
        at = -1;
        list.replaceChildren(...(items.length ? items.map((item) => { const row = h('li', { role: 'option', onpointerdown: (e) => { e.preventDefault(); pick(item); } }, h('b', {}, item.symbol), ' ', item.name, h('small', {}, item.exchange)); row.item = item; return row; }) : [h('li', { class: 'none' }, t('search.none'))]));
      } catch (error) { if (mine === turn) list.replaceChildren(h('li', { class: 'none' }, explain(error))); }
      list.hidden = false; input.setAttribute('aria-expanded', 'true');
    }, 250);
  });
  input.addEventListener('keydown', (event) => {
    const rows = [...list.children].filter((r) => r.item);
    if (event.key === 'Escape' && !list.hidden) { event.stopPropagation(); event.preventDefault(); close(); }
    else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      if (!rows.length) return;
      event.preventDefault(); at = (at + (event.key === 'ArrowDown' ? 1 : -1) + rows.length) % rows.length;
      rows.forEach((r, i) => r.setAttribute('aria-selected', String(i === at)));
    } else if (event.key === 'Enter' && !list.hidden && rows.length) { event.preventDefault(); pick((rows[at] || rows[0]).item); }
    else if (event.key === 'Enter' && input.value.trim()) { event.preventDefault(); turn += 1; clearTimeout(timer); close(); chosen(input.value.trim().toUpperCase()); }
  });
  input.addEventListener('blur', close);
  return { box: h('div', { class: 'search' }, input, list), input };
}

const today = () => { const now = new Date(); return new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10); };

export function recordTrade(start = {}) {
  const dialog = h('dialog', { class: 'sheet' }), message = h('p', { class: 'bad', role: 'alert' });
  let kind = start.kind || 'buy', confirmed = false;
  const symbol = symbolField(start.symbol, () => { fields.shares.focus(); });
  const text = (name, value) => h('input', { type: 'text', inputmode: 'decimal', name, autocomplete: 'off', value: value ?? '' });
  const fields = { day: h('input', { type: 'date', name: 'day', max: today(), min: '1980-01-01', value: today() }), shares: text('shares'), price: text('price', start.price ? String(Math.round(start.price * 100) / 100) : ''), fee: text('fee'), amount: text('amount'), currency: h('select', { name: 'currency' }, ['USD', 'EUR'].map((c) => h('option', { value: c, selected: c === state.settings.currency }, c))), note: h('input', { type: 'text', name: 'note', maxlength: 500 }) };
  const label = (name, control) => h('label', { 'data-for': name }, t('field.' + name), control);
  const rows = { symbol: label('symbol', symbol.box), day: label('day', fields.day), shares: label('shares', fields.shares), price: label('price', fields.price), fee: label('fee', fields.fee), amount: label('amount', fields.amount), currency: label('currency', fields.currency), note: label('note', fields.note) };
  const uses = { buy: ['symbol', 'day', 'shares', 'price', 'fee', 'note'], sell: ['symbol', 'day', 'shares', 'price', 'fee', 'note'], dividend: ['symbol', 'day', 'amount', 'note'], deposit: ['day', 'amount', 'currency', 'note'], withdrawal: ['day', 'amount', 'currency', 'note'] };
  const hint = h('p', { class: 'fine' }), save = h('button', { class: 'main', type: 'submit' });
  const choices = h('fieldset', { class: 'choices' }, h('legend', {}, t('form.what')), KINDS.map((k) => h('label', {}, h('input', { type: 'radio', name: 'kind', value: k, checked: k === kind, onchange: () => { kind = k; confirmed = false; message.textContent = ''; arrange(); } }), h('span', {}, t('kind.' + k)))));
  const arrange = () => { for (const [name, row] of Object.entries(rows)) row.hidden = !uses[kind].includes(name); hint.textContent = t('form.hint.' + kind); save.textContent = t('form.save.' + kind); };
  const form = h('form', { novalidate: true, onsubmit: async (event) => {
    event.preventDefault();
    const entry = { kind, confirmed };
    for (const name of uses[kind]) entry[name] = name === 'symbol' ? symbol.input.value : fields[name].value;
    save.disabled = true; message.textContent = '';
    try {
      await api('transactions', { body: entry });
      dialog.close(); note(t('form.saved.' + kind), 'good'); document.dispatchEvent(new Event('traded'));
    } catch (error) {
      message.textContent = explain(error);
      if (error.code === 'price_unlikely') { confirmed = true; save.textContent = t('form.save_anyway'); }
      const wrong = error.params && (error.params.field === 'symbol' ? symbol.input : fields[error.params.field]);
      if (wrong) wrong.focus();
    }
    save.disabled = false;
  } }, h('h2', {}, t('form.title')), choices, Object.values(rows), hint, message, h('div', { class: 'buttons' }, save, h('button', { type: 'button', class: 'plain', onclick: () => dialog.close() }, t('form.cancel'))));
  for (const field of [symbol.input, fields.price, fields.day]) field.addEventListener('input', () => { if (confirmed) { confirmed = false; arrange(); } });
  dialog.append(form); arrange(); document.body.append(dialog);
  dialog.addEventListener('close', () => dialog.remove());
  dialog.showModal();
  (start.symbol ? fields.shares : symbol.input).focus();
}

export function confirmed(question, yes) {
  return new Promise((done) => {
    let answer = false;
    const dialog = h('dialog', { class: 'sheet small' }, h('p', {}, question), h('div', { class: 'buttons' }, h('button', { class: 'main danger', onclick: () => { answer = true; dialog.close(); } }, yes), h('button', { class: 'plain', onclick: () => dialog.close() }, t('form.cancel'))));
    dialog.addEventListener('close', () => { dialog.remove(); done(answer); });
    document.body.append(dialog); dialog.showModal();
  });
}
