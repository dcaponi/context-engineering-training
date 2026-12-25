/* ==========================================================================
   Context Engineering by Hand — book runtime
   Inlined into index.html by build.py. Edit here, not there.

   Three jobs:
     1. navigation  — scroll-spy TOC, filter, theme, "back to where you were"
     2. math        — KaTeX auto-render over the whole document
     3. widgets     — in widgets.js, mounted from here
   ========================================================================== */
(function () {
  'use strict';

  var $  = function (s, r) { return (r || document).querySelector(s); };
  var W = window.BookWidgets;
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* ======================================================================
     1. Navigation
     ====================================================================== */

  var sidebar = $('#sidebar');
  var body = document.body;

  /* -- theme -------------------------------------------------------------- */
  var THEME_KEY = 'ctxbook-theme';
  function applyTheme(t) {
    if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
    else document.documentElement.removeAttribute('data-theme');
    W.markStale();
    W.redrawVisible();
  }
  try { applyTheme(localStorage.getItem(THEME_KEY)); } catch (e) { /* private mode */ }

  var themeBtn = $('#theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var cur = document.documentElement.getAttribute('data-theme');
      var systemDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
      var next;
      if (!cur) next = systemDark ? 'light' : 'dark';
      else if (cur === 'dark') next = 'light';
      else next = 'dark';
      applyTheme(next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
    });
  }
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function () {
    if (!document.documentElement.getAttribute('data-theme')) W.redrawAll();
  });

  /* -- mobile TOC --------------------------------------------------------- */
  var tocToggle = $('#toc-toggle');
  if (tocToggle) {
    tocToggle.addEventListener('click', function () {
      var open = body.classList.toggle('toc-open');
      tocToggle.setAttribute('aria-expanded', String(open));
    });
  }
  if (sidebar) {
    sidebar.addEventListener('click', function (e) {
      if (e.target.closest('a') && window.innerWidth < 1088) body.classList.remove('toc-open');
    });
  }

  /* -- scroll-spy --------------------------------------------------------- */
  var links = {};
  $$('.toc-link').forEach(function (a) {
    var id = a.getAttribute('href').slice(1);
    links[id] = a;
  });
  var allSpyTargets = $$('h1[id], h2[id], h3[id]').filter(function (h) { return links[h.id]; });
  var spyTargets = allSpyTargets;

  function refreshSpyTargets() {
    // headings inside a hidden chapter have offsetTop 0 and would confuse the spy
    spyTargets = allSpyTargets.filter(function (h) {
      var sec = h.closest('.chapter');
      return !sec || !sec.hidden;
    });
  }
  var activeLink = null;
  var expandedSec = null;

  function setActive(id) {
    var a = links[id];
    if (!a || a === activeLink) return;
    if (activeLink) activeLink.classList.remove('active');
    a.classList.add('active');
    activeLink = a;

    // reveal the third-level entries for whichever section you are reading, and
    // collapse the previous one, so the sidebar stays short in a long chapter
    var sec = a.closest('.toc-sec');
    if (sec !== expandedSec) {
      if (expandedSec) expandedSec.classList.remove('expanded');
      if (sec) sec.classList.add('expanded');
      expandedSec = sec;
    }

    // keep the active entry visible without yanking the whole page
    var top = a.offsetTop, view = sidebar.scrollTop, h = sidebar.clientHeight;
    if (top < view + 60 || top > view + h - 60) sidebar.scrollTop = top - h / 2;
  }

  var progressBar = $('#reading-progress-bar');
  var toTop = $('#to-top');

  function onScroll() {
    refreshSpyTargets();
    var y = window.scrollY + 90;
    var current = spyTargets.length ? spyTargets[0].id : null;
    for (var i = 0; i < spyTargets.length; i++) {
      if (spyTargets[i].offsetTop <= y) current = spyTargets[i].id;
      else break;
    }
    if (current) setActive(current);

    var max = document.documentElement.scrollHeight - window.innerHeight;
    if (progressBar) progressBar.style.width = (max > 0 ? (window.scrollY / max) * 100 : 0) + '%';
    if (toTop) toTop.hidden = window.scrollY < 800;
  }

  var ticking = false;
  window.addEventListener('scroll', function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () { onScroll(); ticking = false; });
  }, { passive: true });

  if (toTop) {
    toTop.addEventListener('click', function () { window.scrollTo({ top: 0, behavior: 'smooth' }); });
  }

  /* -- "back to where you were" ------------------------------------------
     Jumping to an earlier chapter to re-read a definition should not cost
     you your place. Any in-page jump remembers the scroll position it left. */
  var backBtn = $('#back-btn');
  var returnTo = null;
  var backTimer = null;

  document.addEventListener('click', function (e) {
    var a = e.target.closest('a[href^="#"]');
    if (!a) return;
    var raw = a.getAttribute('href').slice(1);
    if (!raw) return;

    // route-shaped links (#/ch03[/anchor]) are handled by the hashchange listener
    if (raw.charAt(0) === '/') {
      returnTo = { chapter: currentChapter, y: window.scrollY };
      showBack();
      return;
    }

    var target = document.getElementById(raw);
    if (!target) return;
    if (a.classList.contains('anchor-link')) return;   // copying a link, not traveling

    e.preventDefault();
    returnTo = { chapter: currentChapter, y: window.scrollY };
    showBack();
    location.hash = routeFor(raw);
  });

  function showBack() {
    if (!backBtn) return;
    backBtn.hidden = false;
    clearTimeout(backTimer);
    backTimer = setTimeout(function () { backBtn.hidden = true; }, 20000);
  }

  if (backBtn) {
    backBtn.addEventListener('click', function () {
      if (!returnTo) return;
      var dest = returnTo;
      returnTo = null;
      backBtn.hidden = true;
      if (dest.chapter && dest.chapter !== currentChapter) {
        try { history.replaceState(null, '', '#/' + dest.chapter); }
        catch (e) { location.hash = '#/' + dest.chapter; }
        showChapter(dest.chapter, null, { keepScroll: true });
      }
      window.scrollTo({ top: dest.y, behavior: 'smooth' });
    });
  }


  /* ======================================================================
     1b. Router — a hash-routed SPA that also works from file://
     ======================================================================

     Routes look like  #/ch03  or  #/ch03/ch03-global-max-pooling
     Legacy anchors    #ch03   or  #ch03-global-max-pooling      still work and
     are rewritten, so every link written before the router existed survives.

     All chapters stay in the DOM. Navigation hides and shows sections rather
     than fetching, which keeps the whole book in one file — the thing that makes
     it work equally from a GitHub Pages URL and from a local file:// path, with
     no server and no build step beyond build.py.
  */

  var chapters = $$('#content > .chapter');
  var chapterIds = chapters.map(function (c) { return c.id; });
  var byId = {};
  chapters.forEach(function (c) { byId[c.id] = c; });

  var MODE_KEY = 'ctxbook-mode';
  var continuous = false;
  try { continuous = localStorage.getItem(MODE_KEY) === 'continuous'; } catch (e) {}

  var currentChapter = null;

  function anchorChapter(id) {
    // an element id belongs to whichever chapter section contains it
    var el = document.getElementById(id);
    if (!el) return null;
    var sec = el.closest('.chapter');
    return sec ? sec.id : null;
  }

  function parseHash() {
    var h = (location.hash || '').replace(/^#/, '');
    if (!h) return { chapter: chapterIds[0], anchor: null };

    if (h.charAt(0) === '/') {                       // #/chapter[/anchor]
      var parts = h.slice(1).split('/');
      var ch = parts[0] || chapterIds[0];
      return { chapter: byId[ch] ? ch : chapterIds[0], anchor: parts[1] || null };
    }
    // legacy: #ch03 or #ch03-some-heading
    if (byId[h]) return { chapter: h, anchor: null };
    var owner = anchorChapter(h);
    if (owner) return { chapter: owner, anchor: h };
    return { chapter: chapterIds[0], anchor: null };
  }

  function routeFor(id) {
    var owner = byId[id] ? id : anchorChapter(id);
    if (!owner) return '#/' + chapterIds[0];
    return owner === id ? '#/' + owner : '#/' + owner + '/' + id;
  }

  var chapterNav = $('#chapter-nav');
  var prevLink = $('#prev-chapter');
  var nextLink = $('#next-chapter');

  function updateChapterNav(id) {
    var i = chapterIds.indexOf(id);
    if (!prevLink || !nextLink) return;
    if (i > 0) {
      prevLink.href = '#/' + chapterIds[i - 1];
      prevLink.innerHTML = '<span class="nav-dir">← Previous</span><span class="nav-title">' +
        byId[chapterIds[i - 1]].querySelector('h1').firstChild.textContent.trim() + '</span>';
      prevLink.hidden = false;
    } else prevLink.hidden = true;

    if (i > -1 && i < chapterIds.length - 1) {
      nextLink.href = '#/' + chapterIds[i + 1];
      nextLink.innerHTML = '<span class="nav-dir">Next →</span><span class="nav-title">' +
        byId[chapterIds[i + 1]].querySelector('h1').firstChild.textContent.trim() + '</span>';
      nextLink.hidden = false;
    } else nextLink.hidden = true;

    chapterNav.hidden = continuous;
  }

  function showChapter(id, anchor, opts) {
    opts = opts || {};
    if (!byId[id]) id = chapterIds[0];

    // Always reassert visibility. Skipping this when id === currentChapter looks
    // like a cheap optimization but breaks the continuous-mode toggle, which
    // changes what should be visible without changing which chapter is current.
    chapters.forEach(function (c) {
      c.hidden = continuous ? false : (c.id !== id);
    });
    currentChapter = id;

    // recompute widget canvases that were hidden (clientWidth was 0 while hidden)
    if (!opts.noRedraw) W.redrawVisible();

    updateChapterNav(id);
    document.title = (byId[id].querySelector('h1').firstChild.textContent.trim()
                      || 'Book') + ' · ' + BOOK_TITLE;

    if (!opts.keepScroll) {
      var target = anchor && document.getElementById(anchor);
      if (target) {
        if (typeof target.scrollIntoView === 'function') {
          target.scrollIntoView({ behavior: opts.smooth ? 'smooth' : 'auto', block: 'start' });
        } else if (typeof target.offsetTop === 'number') {
          window.scrollTo({ top: Math.max(0, target.offsetTop - 20), behavior: 'auto' });
        }
        flash(target);
      } else {
        window.scrollTo({ top: 0, behavior: 'auto' });
      }
    }
    onScroll();
  }

  function flash(el) {
    el.classList.remove('flash');
    void el.offsetWidth;                 // restart the animation
    el.classList.add('flash');
    setTimeout(function () { el.classList.remove('flash'); }, 1800);
  }

  function onRoute(opts) {
    var r = parseHash();
    // normalize a legacy hash into the canonical route without adding history
    var canonical = r.anchor ? '#/' + r.chapter + '/' + r.anchor : '#/' + r.chapter;
    if (location.hash !== canonical) {
      // replaceState can be restricted on file:// in some browsers; falling back to
      // assigning the hash costs an extra history entry but always works
      try { history.replaceState(null, '', canonical); }
      catch (e) { location.hash = canonical; }
    }
    showChapter(r.chapter, r.anchor, opts);
  }

  window.addEventListener('hashchange', function () { onRoute({ smooth: false }); });

  var BOOK_TITLE = document.title;

  /* continuous-mode toggle: restores the single-scroll reading experience, which
     is what makes Cmd+F work across the whole book */
  var modeBtn = $('#mode-toggle');
  function applyMode() {
    if (modeBtn) {
      modeBtn.textContent = continuous ? '▤ Continuous' : '▤ One chapter';
      modeBtn.title = continuous
        ? 'Showing every chapter — Cmd+F searches the whole book'
        : 'Showing one chapter at a time';
    }
    document.body.classList.toggle('continuous', continuous);
    showChapter(currentChapter || parseHash().chapter, null, { keepScroll: true });
  }
  if (modeBtn) {
    modeBtn.addEventListener('click', function () {
      continuous = !continuous;
      try { localStorage.setItem(MODE_KEY, continuous ? 'continuous' : 'single'); } catch (e) {}
      applyMode();
    });
  }

  /* ----------------------------------------------------------------------
     Search across every chapter, since one-chapter-at-a-time breaks Cmd+F
     ---------------------------------------------------------------------- */

  var searchBox = $('#toc-filter');
  var searchResults = $('#search-results');
  var tocEl = $('#toc');
  var INDEX = window.__BOOK_INDEX__ || [];

  function escapeHtml(t) {
    return t.replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function runSearch(q) {
    var terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) return [];
    var hits = [];
    for (var i = 0; i < INDEX.length && hits.length < 400; i++) {
      var rec = INDEX[i];
      var hay = (rec.x + ' ' + rec.h + ' ' + rec.t).toLowerCase();
      var score = 0, ok = true;
      for (var j = 0; j < terms.length; j++) {
        var at = hay.indexOf(terms[j]);
        if (at === -1) { ok = false; break; }
        score += 1;
        if (rec.h.toLowerCase().indexOf(terms[j]) !== -1) score += 3;   // heading match
        if (rec.t.toLowerCase().indexOf(terms[j]) !== -1) score += 1;   // chapter title
      }
      if (ok) hits.push({ rec: rec, score: score });
    }
    hits.sort(function (a, b) { return b.score - a.score; });
    return hits.slice(0, 30);
  }

  function snippet(text, terms) {
    var lower = text.toLowerCase();
    var at = -1;
    for (var i = 0; i < terms.length && at === -1; i++) at = lower.indexOf(terms[i]);
    if (at === -1) at = 0;
    var start = Math.max(0, at - 40);
    var frag = (start > 0 ? '…' : '') + text.slice(start, start + 150) +
               (text.length > start + 150 ? '…' : '');
    var out = escapeHtml(frag);
    terms.forEach(function (t) {
      out = out.replace(new RegExp('(' + t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'ig'),
                        '<mark>$1</mark>');
    });
    return out;
  }

  function renderSearch(q) {
    if (!searchResults) return;
    var terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) {
      searchResults.hidden = true;
      if (tocEl) tocEl.hidden = false;
      return;
    }
    var hits = runSearch(q);
    if (tocEl) tocEl.hidden = true;
    searchResults.hidden = false;
    if (!hits.length) {
      searchResults.innerHTML = '<p class="search-empty">No matches for “' +
        escapeHtml(q) + '”.</p>';
      return;
    }
    searchResults.innerHTML =
      '<p class="search-count">' + hits.length + ' result' + (hits.length === 1 ? '' : 's') + '</p>' +
      hits.map(function (h) {
        var r = h.rec;
        return '<a class="search-hit" href="' + routeFor(r.a) + '">' +
               '<span class="search-chapter">' + escapeHtml(r.t) + '</span>' +
               '<span class="search-heading">' + escapeHtml(r.h) + '</span>' +
               '<span class="search-snippet">' + snippet(r.x, terms) + '</span></a>';
      }).join('');
  }

  if (searchBox) {
    var searchTimer = null;
    searchBox.addEventListener('input', function () {
      clearTimeout(searchTimer);
      var q = searchBox.value.trim();
      searchTimer = setTimeout(function () { renderSearch(q); }, 90);
    });
    searchBox.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { searchBox.value = ''; renderSearch(''); searchBox.blur(); }
      if (e.key === 'Enter') {
        var first = searchResults && searchResults.querySelector('.search-hit');
        if (first) first.click();
      }
    });
  }

  // "/" focuses search, like every documentation site
  document.addEventListener('keydown', function (e) {
    if (e.key === '/' && document.activeElement !== searchBox &&
        !/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) {
      e.preventDefault();
      if (searchBox) searchBox.focus();
    }
    if (continuous) return;
    if (e.key === 'ArrowLeft' && e.altKey && prevLink && !prevLink.hidden) prevLink.click();
    if (e.key === 'ArrowRight' && e.altKey && nextLink && !nextLink.hidden) nextLink.click();
  });

  /* ======================================================================
     2. Math
     ====================================================================== */

  function renderMath() {
    if (!window.renderMathInElement) return;
    window.renderMathInElement(document.getElementById('content'), {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '\\[', right: '\\]', display: true },
        { left: '$',  right: '$',  display: false },
        { left: '\\(', right: '\\)', display: false }
      ],
      ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code', 'option'],
      throwOnError: false
    });
    W.markStale();
    W.redrawVisible();   // KaTeX changed the layout, so canvas widths moved
    onScroll();
  }

  function init() {
    applyMode();          // sets body class and shows the right chapters
    onRoute({ smooth: false });
    W.mount();            // after routing, so visible canvases have a width
    W.redrawVisible();
    onScroll();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

  window.addEventListener('load', renderMath);
})();
