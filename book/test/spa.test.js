/* Headless tests for one pamphlet page.
 *
 *     node spa.test.js prompts-and-rag.html
 *
 * Loads the built page in jsdom and exercises routing, anchors, chapter navigation,
 * cross-reference clicks, search, mode switching, and widget mounting. `npm test` runs it
 * for the three pamphlets, and then cover.test.js.
 *
 * jsdom stubs canvas and does not meaningfully run KaTeX, so widget *drawing*, math
 * rendering, and CSS layout are out of scope here — see README.md.
 */

const fs = require('fs');
const path = require('path');
const { JSDOM, VirtualConsole } = require('jsdom');

const PAGE = process.argv[2];
const FILE = path.join(__dirname, '..', PAGE || '');
if (!PAGE || !fs.existsSync(FILE)) {
  console.error('usage: node spa.test.js <page>.html — run `python3 book/build.py` first.');
  process.exit(2);
}
const html = fs.readFileSync(FILE, 'utf8');

let pass = 0, fail = 0;
const errors = [];
function check(name, cond, detail) {
  if (cond) { pass++; console.log(`  ok   ${name}`); }
  else { fail++; console.log(`  FAIL ${name}${detail ? '  -> ' + detail : ''}`); }
}

const vc = new VirtualConsole();
vc.on('jsdomError', e => errors.push('jsdomError: ' + e.message));
vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));

const dom = new JSDOM(html, {
  runScripts: 'dangerously',
  pretendToBeVisual: true,
  url: 'https://example.github.io/context-engineering-training/' + PAGE,
  virtualConsole: vc,
  beforeParse(win) {
    // canvas is not implemented in jsdom; stub it so widgets mount without throwing
    win.HTMLCanvasElement.prototype.getContext = function () {
      const noop = () => {};
      return new Proxy({}, {
        get: (t, k) => {
          if (k === 'measureText') return () => ({ width: 10 });
          if (k === 'canvas') return null;
          return typeof k === 'string' ? (t[k] !== undefined ? t[k] : noop) : noop;
        },
        set: () => true,
      });
    };
    Object.defineProperty(win.HTMLElement.prototype, 'clientWidth',
      { get() { return 700; }, configurable: true });
    Object.defineProperty(win.HTMLElement.prototype, 'offsetTop',
      { get() { return 100; }, configurable: true });
    win.scrollTo = () => {};
    win.matchMedia = win.matchMedia || (q => ({
      matches: false, media: q, addEventListener() {}, removeEventListener() {},
    }));
  },
});

const { window } = dom;
const doc = window.document;
const visible = () => [...doc.querySelectorAll('#content > .chapter')].filter(c => !c.hidden);
const go = hash => {
  window.location.hash = hash;
  window.dispatchEvent(new window.HashChangeEvent('hashchange'));
};

setTimeout(() => {
  console.log('\n=== ' + PAGE + ' ===\n--- structure ---');
  const ids = [...doc.querySelectorAll('#content > .chapter')].map(c => c.id);
  const nChapters = ids.length, last = ids[nChapters - 1];
  const a = ids[2], b = ids[3];                      // two chapters in the middle
  check('chapters present', nChapters >= 7, `found ${nChapters}`);
  check('search index inlined',
        Array.isArray(window.__BOOK_INDEX__) && window.__BOOK_INDEX__.length > 100,
        `${(window.__BOOK_INDEX__ || []).length} records`);
  check('no script errors on load', errors.length === 0, errors.slice(0, 3).join(' | '));

  console.log('\n--- default route ---');
  check('exactly one chapter visible', visible().length === 1,
        `${visible().length}: ${visible().map(c => c.id).join(',')}`);
  check('landed on the first chapter', visible()[0] && visible()[0].id === 'start',
        visible()[0] && visible()[0].id);
  check('hash normalized to a route', window.location.hash === '#/start', window.location.hash);

  console.log('\n--- routing ---');
  go('#/' + b);
  check('a route shows its chapter', visible()[0] && visible()[0].id === b, visible().map(c => c.id).join(','));
  const h1 = doc.querySelector(`#${b} h1`).firstChild.textContent.trim();
  check('document title updated', doc.title.startsWith(h1), doc.title);

  console.log('\n--- plain anchors ---');
  const deep = doc.querySelector(`#${a} h2[id]`).id;
  go('#' + a);
  check('a plain anchor resolves', visible()[0] && visible()[0].id === a);
  check('the hash is rewritten', window.location.hash === '#/' + a, window.location.hash);
  go('#' + deep);
  check('a deep anchor finds its chapter', visible()[0] && visible()[0].id === a);
  check('deep anchor becomes a two-part route', window.location.hash === `#/${a}/${deep}`, window.location.hash);
  go('#/does-not-exist');
  check('unknown route falls back', visible()[0] && visible()[0].id === 'start');

  console.log('\n--- chapter navigation ---');
  go('#/' + b);
  const prev = doc.getElementById('prev-chapter');
  const next = doc.getElementById('next-chapter');
  check('prev points at the chapter before', prev.getAttribute('href') === '#/' + a, prev.getAttribute('href'));
  check('next points at the chapter after', next.getAttribute('href') === '#/' + ids[4], next.getAttribute('href'));
  go('#/start');
  check('prev hidden on the first chapter', prev.hidden === true);
  go('#/' + last);
  check('next hidden on the last chapter', next.hidden === true);

  console.log('\n--- cross-reference click and back ---');
  go('#/start');
  const xref = doc.querySelector('#start a.xref[href^="#"]');
  const goal = xref && xref.getAttribute('href').slice(1);
  if (xref) {
    xref.dispatchEvent(new window.MouseEvent('click', { bubbles: true, cancelable: true }));
    window.dispatchEvent(new window.HashChangeEvent('hashchange'));
    check('clicking an xref routes to its chapter', visible()[0] && visible()[0].id === goal);
    const back = doc.getElementById('back-btn');
    check('back button appears', back.hidden === false);
    back.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
    window.dispatchEvent(new window.HashChangeEvent('hashchange'));
    check('back returns to the origin chapter', visible()[0] && visible()[0].id === 'start');
  } else {
    check('found an xref to click', false, 'no link in the start page');
  }

  console.log('\n--- search ---');
  const box = doc.getElementById('toc-filter');
  const results = doc.getElementById('search-results');
  box.value = 'interviewer';
  box.dispatchEvent(new window.Event('input'));
  setTimeout(() => {
    check('search returns hits',
          !results.hidden && results.querySelectorAll('.search-hit').length > 0,
          `${results.querySelectorAll('.search-hit').length} hits`);
    const first = results.querySelector('.search-hit');
    check('hit links to a route', first && /^#\//.test(first.getAttribute('href')));
    check('hit highlights the term', /<mark>/.test(results.innerHTML));
    check('toc hidden while searching', doc.getElementById('toc').hidden === true);

    box.value = 'zzzznotaword';
    box.dispatchEvent(new window.Event('input'));
    setTimeout(() => {
      check('empty search reports no matches', /No matches/.test(results.innerHTML));
      box.value = '';
      box.dispatchEvent(new window.Event('input'));
      setTimeout(() => {
        check('clearing search restores the toc', doc.getElementById('toc').hidden === false);

        console.log('\n--- continuous mode ---');
        const mode = doc.getElementById('mode-toggle');
        mode.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
        check('continuous shows every chapter', visible().length === nChapters,
              `${visible().length}/${nChapters}`);
        check('body carries the continuous class', doc.body.classList.contains('continuous'));
        check('chapter nav hidden in continuous mode',
              doc.getElementById('chapter-nav').hidden === true);
        mode.dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
        check('toggling back restores one chapter', visible().length === 1,
              `${visible().length} visible`);

        console.log('\n--- theme ---');
        doc.getElementById('theme-toggle')
           .dispatchEvent(new window.MouseEvent('click', { bubbles: true }));
        check('theme attribute set',
              ['light', 'dark'].includes(doc.documentElement.getAttribute('data-theme')),
              doc.documentElement.getAttribute('data-theme'));

        console.log('\n--- widgets ---');
        const broken = [...doc.querySelectorAll('[data-widget]')]
          .filter(el => /missing widget|failed/.test(el.textContent));
        check('no widget missing or failed', broken.length === 0,
              broken.map(e => e.textContent.slice(0, 60)).join(' | '));
        const nWidgets = doc.querySelectorAll('[data-widget]').length;
        check('widgets mounted a canvas each', doc.querySelectorAll('.widget canvas').length >= Math.min(1, nWidgets),
              `${doc.querySelectorAll('.widget canvas').length} canvases`);

        console.log('\n--- interview questions ---');
        const chapters = ids.filter(id => !['start', 'reference'].includes(id));
        const noAsk = chapters.filter(id => !doc.querySelector(`#${id} .box.interview`));
        check('every chapter has an interview question', noAsk.length === 0, noAsk.join(', '));
        const round = chapters[chapters.length - 1];
        const nQuick = doc.querySelectorAll(`#${round} details.quick`).length;
        check('the last chapter is an interview round', nQuick >= 15, `${nQuick} short questions`);
        check('the reference lists each box',
              doc.querySelectorAll('#reference td a[href^="#iq-"]').length === doc.querySelectorAll('.box.interview').length);
        check('answers stay folded until opened',
              [...doc.querySelectorAll('details')].every(d => !d.open),
              'a details element is open by default');

        console.log(`\n${pass} passed, ${fail} failed`);
        if (errors.length) {
          console.log('\nruntime errors captured:');
          errors.slice(0, 8).forEach(e => console.log('  ' + e));
        }
        process.exit(fail ? 1 : 0);
      }, 200);
    }, 200);
  }, 200);
}, 600);
