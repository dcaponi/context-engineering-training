/* Layout of the tablet edition. book/tablet.py loads this in headless Chrome.
   1. Render the mathematics.   2. Make wide blocks fit.   3. Divide each exercise into pages
   and give each question a workspace. Messages that start with TABLET! become warnings. */
(function () {
  'use strict';

  var MM = 96 / 25.4;
  var PAGE_H = 189 * MM;          // --page-h in tablet.css
  var MIN_WORK = 24 * MM;         // two or three lines of handwriting
  var MAX_WORK = 100 * MM;
  var HANDWRITING = 1.7;          // handwriting needs this much more height than print
  var REPEAT_MAX = 42 * MM;       // repeat the given numbers on a new page if they fit in this

  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
  function height(el) {           // with its margins
    var cs = getComputedStyle(el);
    return el.getBoundingClientRect().height + parseFloat(cs.marginTop) + parseFloat(cs.marginBottom);
  }
  function warn(msg) { console.log('TABLET!' + msg); }

  function math() {
    renderMathInElement(document.getElementById('content'), {
      delimiters: [
        { left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true },
        { left: '$', right: '$', display: false }, { left: '\\(', right: '\\)', display: false }
      ],
      ignoredTags: ['script', 'style', 'pre', 'code'],
      throwOnError: false
    });
    // Keep a full stop or a bracket on the same line as the short formula that it touches.
    $all('.katex').forEach(function (k) {
      if (k.closest('.katex-display') || k.getBoundingClientRect().width > 40 * MM) return;
      var outer = k.parentElement.childNodes.length === 1 && k.parentElement.tagName === 'SPAN' ? k.parentElement : k;
      var next = outer.nextSibling, prev = outer.previousSibling;
      var after = next && next.nodeType === 3 && /^[.,;:!?)\]’”"'-]+/.exec(next.data);
      var before = prev && prev.nodeType === 3 && /[(\[“"]$/.exec(prev.data);
      if (!after && !before) return;
      var keep = document.createElement('span');
      keep.className = 'nowrap';
      outer.parentNode.insertBefore(keep, outer);
      if (before) { keep.append(before[0]); prev.data = prev.data.slice(0, -1); }
      keep.appendChild(outer);
      if (after) { keep.append(after[0]); next.data = next.data.slice(after[0].length); }
    });
    $all('.katex-error').forEach(function (e) { warn('math error: ' + e.textContent.slice(0, 80)); });
  }

  // Decrease the font of a block that is wider than its column.
  function fit() {
    $all('.given, pre, .katex-display, table').forEach(function (el) {
      var box = el.matches('table') ? el.parentElement : el;
      var size = parseFloat(getComputedStyle(el).fontSize), start = size;
      function tooWide() {
        if (el.matches('table')) return el.getBoundingClientRect().width > box.clientWidth + 1;
        if (el.matches('.given, pre')) {                 // scrollWidth ignores the right padding
          var cs = getComputedStyle(el), r = document.createRange();
          r.selectNodeContents(el);
          return r.getBoundingClientRect().width > el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight) + 1;
        }
        return el.scrollWidth > el.clientWidth + 1;
      }
      while (tooWide() && size > 7) { size -= 0.25; el.style.fontSize = size + 'px'; }
      if (tooWide()) {
        if (el.matches('.given, pre')) el.style.whiteSpace = 'pre-wrap';
        warn('too wide at the smallest size: ' + el.textContent.trim().slice(0, 70).replace(/\s+/g, ' '));
      } else if (size < 8.4 && size < start) {      // 8.4 px = 6.3 pt
        warn('small text (' + (size * 0.75).toFixed(1) + ' pt): ' + el.textContent.trim().slice(0, 60).replace(/\s+/g, ' '));
      }
    });
  }

  function answerHeight(key) {
    var el = $all('.ans-part').filter(function (a) { return a.dataset.key === key; })[0];
    return el ? el.getBoundingClientRect().height : 0;
  }

  function paginate(ex) {
    var head = ex.querySelector('.ex-head'), intro = ex.querySelector('.ex-intro');
    var qs = $all(':scope > .q', ex);
    var shared = {};              // several questions can share one unnumbered answer
    qs.forEach(function (q) { shared[q.dataset.answer] = (shared[q.dataset.answer] || 0) + 1; });

    var items = qs.map(function (q) {
      var want = answerHeight(q.dataset.answer) / shared[q.dataset.answer] * HANDWRITING;
      var work = Math.max(MIN_WORK, Math.min(MAX_WORK, want));
      return { q: q, text: height(q) - height(q.querySelector('.work')) + 5 * MM, work: work };
    });
    var headH = height(head), introH = intro.childNodes.length ? height(intro) : 0;
    var givens = $all('.given', intro);
    var givensH = givens.reduce(function (s, g) { return s + height(g); }, 0);
    var again = givensH > 0 && givensH < REPEAT_MAX;

    var pages = [], page, used;
    function open(first) {
      page = document.createElement('div');
      page.className = 'xpage';
      if (first) {
        page.appendChild(head); page.appendChild(intro);
        used = headH + introH;
      } else {
        var h = head.cloneNode(true);
        $all('.ex-tag', h).forEach(function (t) { t.remove(); });
        h.querySelector('.ex-name').insertAdjacentHTML('beforeend', ' (continued)');
        page.appendChild(h);
        used = headH;
        if (again) { givens.forEach(function (g) { page.appendChild(g.cloneNode(true)); }); used += givensH; }
      }
      pages.push(page);
    }
    open(true);
    if (used > PAGE_H) warn('the text of ' + ex.id + ' is longer than one page');
    items.forEach(function (it) {
      var need = it.text + it.work;
      var room = PAGE_H - used;
      // A question may take a smaller space than it wants, down to the minimum, to stay here.
      if (need > room && it.text + Math.max(MIN_WORK, it.work * 0.75) > room) { open(false); }
      if (used + it.text + MIN_WORK > PAGE_H) warn('a question of ' + ex.id + ' does not fit on a page');
      used += Math.min(need, PAGE_H - used);
      it.q.querySelector('.work').style.flexGrow = it.work;
      it.q.style.flexGrow = it.work;
      page.appendChild(it.q);
    });
    pages.forEach(function (p) { ex.appendChild(p); });
  }

  function pageNumbers() {
    $all('.pg').forEach(function (s) {
      var n = window.PAGES[s.dataset.dest];
      if (n) s.textContent = n;
    });
  }

  window.addEventListener('load', function () {
    math();
    document.fonts.ready.then(function () {
      window.BookWidgets.mount();
      pageNumbers();
      fit();
      $all('.exercise').forEach(paginate);
      $all('.xpage').forEach(function (p) {
        if (p.scrollHeight > p.clientHeight + 2) warn('page overflow in ' + p.parentElement.id);
      });
      console.log('TABLET ready');
    });
  });
})();
