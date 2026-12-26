/* The cover page and the links between the pages. No browser is necessary for this. */
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

const BOOK = path.join(__dirname, '..');
const PAGES = ['index.html', 'prompts-and-rag.html', 'agents.html', 'context-layer.html'];
const docs = Object.fromEntries(PAGES.map(p =>
  [p, new JSDOM(fs.readFileSync(path.join(BOOK, p), 'utf8')).window.document]));

let fail = 0;
function check(name, bad) {
  if (bad.length) fail++;
  console.log(`  ${bad.length ? 'FAIL' : 'ok  '} ${name}${bad.length ? '  -> ' + bad.slice(0, 5).join(', ') : ''}`);
}

console.log('\n=== cover and links between pages ===');
check('the cover has a card for each pamphlet',
  PAGES.slice(1).filter(p => !docs['index.html'].querySelector(`.card h2 a[href="${p}"]`)));

const bad = [];
let n = 0;
for (const p of PAGES) {
  for (const a of docs[p].querySelectorAll('a[href]')) {
    const m = /^([\w-]*\.html)?(?:#(.+))?$/.exec(a.getAttribute('href'));
    if (!m || a.getAttribute('href').startsWith('#/')) continue;
    const target = docs[m[1] || p];
    n++;
    if (!target || (m[2] && !target.getElementById(m[2]))) bad.push(`${p}: ${a.getAttribute('href')}`);
  }
}
check(`all ${n} local links have a target`, bad);

const moved = JSON.parse(/var moved = (\{.*?\});/.exec(docs['index.html'].documentElement.innerHTML)[1]);
check('old links to 15 chapters still work', Object.keys(moved).length !== 15 ? ['number of chapters'] :
  Object.values(moved).filter(u => { const [f, id] = u.split('#'); return !docs[f] || !docs[f].getElementById(id); }));
check('the redirect reads #/ch05 and #ch05', ['#/ch05', '#ch05/x'].filter(h => {
  const w = new JSDOM(fs.readFileSync(path.join(BOOK, 'index.html'), 'utf8')).window.document.documentElement.innerHTML;
  const re = new RegExp(/var m = \/(.*?)\/\.exec/.exec(w)[1]);
  return !(re.exec(h) || [])[1];
}));
process.exit(fail ? 1 : 0);
