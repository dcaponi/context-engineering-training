/* Layout of the tablet edition. book/tablet.py loads this in headless Chrome.
   1. Render the mathematics.   2. Make wide blocks fit.   3. Write the page numbers.
   Messages that start with TABLET! become warnings. */
(function () {
  'use strict';

  var MM = 96 / 25.4;

  function $all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }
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
      console.log('TABLET ready');
    });
  });
})();
