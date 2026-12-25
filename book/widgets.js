/* ==========================================================================
   Context Engineering by Hand — the live figures
   Inlined into index.html by build.py, before book.js. The tablet edition loads this file
   too, with BOOK_STATIC set, and prints each figure at its first setting.

       <div class="widget" data-widget="name"></div>
   ========================================================================== */
window.BookWidgets = (function () {
  'use strict';

  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var clamp = function (v, lo, hi) { return Math.max(lo, Math.min(hi, v)); };

  var widgets = [];       // { el, draw }
  var REGISTRY = {};

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function palette() {
    return {
      ink: css('--ink'), soft: css('--ink-soft'), faint: css('--ink-faint'),
      rule: css('--rule'), ruleStrong: css('--rule-strong'),
      bg: css('--bg-raised'), sunken: css('--bg-sunken'),
      accent: css('--accent'), concept: css('--concept'),
      byhand: css('--byhand'), notebook: css('--notebook'), warn: css('--warn')
    };
  }

  /* -- tiny canvas plotting helper --------------------------------------- */
  function Plot(canvas, opts) {
    opts = opts || {};
    var dpr = window.BOOK_DPR || window.devicePixelRatio || 1;
    var cssW = canvas.clientWidth || canvas.parentElement.clientWidth || 600;
    var cssH = opts.height || 220;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    canvas.style.height = cssH + 'px';
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    var pad = Object.assign({ l: 42, r: 12, t: 12, b: 28 }, opts.pad || {});
    var W = cssW, H = cssH;
    var p = palette();

    var xr = opts.xrange || [0, 1];
    var yr = opts.yrange || [0, 1];

    var self = {
      ctx: ctx, W: W, H: H, pad: pad, p: p,
      X: function (x) { return pad.l + (x - xr[0]) / (xr[1] - xr[0]) * (W - pad.l - pad.r); },
      Y: function (y) { return H - pad.b - (y - yr[0]) / (yr[1] - yr[0]) * (H - pad.t - pad.b); },
      invX: function (px) { return xr[0] + (px - pad.l) / (W - pad.l - pad.r) * (xr[1] - xr[0]); },
      xrange: xr, yrange: yr
    };

    self.axes = function (o) {
      o = o || {};
      ctx.strokeStyle = p.rule; ctx.lineWidth = 1;
      ctx.font = '10px ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = p.faint;

      var xt = o.xticks || 5, yt = o.yticks || 4, i, v;
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (i = 0; i <= yt; i++) {
        v = yr[0] + (yr[1] - yr[0]) * i / yt;
        var y = self.Y(v);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
        ctx.fillText(o.yfmt ? o.yfmt(v) : v.toFixed(o.ydec === undefined ? 1 : o.ydec), pad.l - 6, y);
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (i = 0; i <= xt; i++) {
        v = xr[0] + (xr[1] - xr[0]) * i / xt;
        var x = self.X(v);
        ctx.fillText(o.xfmt ? o.xfmt(v) : v.toFixed(o.xdec === undefined ? 1 : o.xdec), x, H - pad.b + 6);
      }
      // zero lines
      ctx.strokeStyle = p.ruleStrong; ctx.lineWidth = 1;
      if (yr[0] < 0 && yr[1] > 0) {
        ctx.beginPath(); ctx.moveTo(pad.l, self.Y(0)); ctx.lineTo(W - pad.r, self.Y(0)); ctx.stroke();
      }
      if (xr[0] < 0 && xr[1] > 0) {
        ctx.beginPath(); ctx.moveTo(self.X(0), pad.t); ctx.lineTo(self.X(0), H - pad.b); ctx.stroke();
      }
      if (o.xlabel) {
        ctx.fillStyle = p.faint; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
        ctx.fillText(o.xlabel, (pad.l + W - pad.r) / 2, H - 1);
      }
    };

    self.curve = function (f, color, width, dash) {
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = width || 2;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      var n = 260, started = false;
      for (var i = 0; i <= n; i++) {
        var x = xr[0] + (xr[1] - xr[0]) * i / n;
        var y = f(x);
        if (!isFinite(y)) { started = false; continue; }
        y = clamp(y, yr[0] - 10, yr[1] + 10);
        if (!started) { ctx.moveTo(self.X(x), self.Y(y)); started = true; }
        else ctx.lineTo(self.X(x), self.Y(y));
      }
      ctx.stroke();
      ctx.restore();
    };

    self.dot = function (x, y, color, r) {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(self.X(x), self.Y(y), r || 4.5, 0, 6.284); ctx.fill();
    };

    self.line = function (x1, y1, x2, y2, color, width, dash) {
      ctx.save();
      ctx.strokeStyle = color; ctx.lineWidth = width || 1;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(self.X(x1), self.Y(y1)); ctx.lineTo(self.X(x2), self.Y(y2)); ctx.stroke();
      ctx.restore();
    };

    self.label = function (text, x, y, color, align) {
      ctx.fillStyle = color; ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = align || 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(text, self.X(x), self.Y(y));
    };

    self.legend = function (items, atBottom) {
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      var x = pad.l + 8, y = atBottom ? H - pad.b - 10 : pad.t + 10;
      items.forEach(function (it) {
        ctx.fillStyle = it[1];
        ctx.fillRect(x, y - 4, 14, 3);
        ctx.fillStyle = p.soft;
        ctx.fillText(it[0], x + 20, y);
        x += 26 + ctx.measureText(it[0]).width;
      });
    };

    return self;
  }

  /* -- widget scaffolding ------------------------------------------------- */

  function build(el, spec) {
    // spec: { title, height, controls: [...], draw(ctx, vals), readout(vals) }
    var title = document.createElement('div');
    title.className = 'widget-title';
    title.textContent = spec.title;
    el.appendChild(title);

    var canvas = document.createElement('canvas');
    el.appendChild(canvas);

    var vals = {};
    var controls = document.createElement('div');
    controls.className = 'controls';

    (spec.controls || []).forEach(function (c) {
      vals[c.name] = c.value;
      var wrap = document.createElement('div');
      wrap.className = 'control';

      if (c.type === 'button') {
        var btn = document.createElement('button');
        btn.textContent = c.label;
        btn.addEventListener('click', function () { c.onclick(vals, draw); });
        wrap.appendChild(btn);
      } else if (c.type === 'select') {
        var lab = document.createElement('label');
        lab.textContent = c.label;
        var sel = document.createElement('select');
        c.options.forEach(function (o) {
          var opt = document.createElement('option');
          opt.value = o[0]; opt.textContent = o[1];
          if (o[0] === c.value) opt.selected = true;
          sel.appendChild(opt);
        });
        sel.addEventListener('change', function () { vals[c.name] = sel.value; draw(); });
        wrap.appendChild(lab); wrap.appendChild(sel);
      } else if (c.type === 'check') {
        var l2 = document.createElement('label');
        var cb = document.createElement('input');
        cb.type = 'checkbox'; cb.checked = !!c.value;
        cb.addEventListener('change', function () { vals[c.name] = cb.checked; draw(); });
        l2.appendChild(cb); l2.appendChild(document.createTextNode(' ' + c.label));
        wrap.appendChild(l2);
      } else {
        var l3 = document.createElement('label');
        l3.textContent = c.label;
        var input = document.createElement('input');
        input.type = 'range';
        input.min = c.min; input.max = c.max; input.step = c.step; input.value = c.value;
        var out = document.createElement('output');
        var show = function () { out.textContent = c.fmt ? c.fmt(vals[c.name]) : String(vals[c.name]); };
        input.addEventListener('input', function () {
          vals[c.name] = parseFloat(input.value);
          show(); draw();
        });
        show();
        wrap.appendChild(l3); wrap.appendChild(input); wrap.appendChild(out);
      }
      controls.appendChild(wrap);
    });

    if (controls.children.length) el.appendChild(controls);

    var readout = null;
    if (spec.readout) {
      readout = document.createElement('div');
      readout.className = 'readout';
      el.appendChild(readout);
    }

    // On paper nobody can move a slider, so print the values of the controls as text.
    function describe() {
      controls.textContent = (spec.controls || []).filter(function (c) { return c.type !== 'button'; }).map(function (c) {
        return c.label + ': ' + (c.type === 'check' ? (c.value ? 'yes' : 'no') : c.fmt ? c.fmt(c.value) : c.value);
      }).join('  ·  ');
    }

    function draw() {
      // ranges may be functions of the current control values, so a widget can
      // rescale its axes without rebuilding the plot inside its own draw()
      var pick = function (r) { return typeof r === 'function' ? r(vals) : r; };
      var plot = Plot(canvas, {
        height: spec.height || 220, pad: spec.pad,
        xrange: pick(spec.xrange), yrange: pick(spec.yrange)
      });
      spec.draw(plot, vals, canvas);
      if (readout) readout.innerHTML = spec.readout(vals);
    }

    if (window.BOOK_STATIC) describe();
    var rec = { el: el, draw: draw, drawn: false, stale: false };
    widgets.push(rec);
    var sec = el.closest('.chapter');
    if (!sec || !sec.hidden) { draw(); rec.drawn = true; }
    return draw;
  }

  function redrawAllWidgets() {
    widgets.forEach(function (w) {
      try { w.draw(); } catch (e) { /* keep the page alive */ }
    });
  }

  function redrawVisibleWidgets() {
    widgets.forEach(function (w) {
      var sec = w.el.closest('.chapter');
      if (sec && sec.hidden) return;             // canvas has no width while hidden
      if (w.drawn && !w.stale) return;
      try { w.draw(); w.drawn = true; w.stale = false; } catch (e) {}
    });
  }

  function markWidgetsStale() {
    widgets.forEach(function (w) { w.stale = true; });
  }

  var resizeTimer = null;
  window.addEventListener('resize', function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      markWidgetsStale();
      redrawVisibleWidgets();
    }, 120);
  });

  function barChart(canvas, height, labels, values, colors, opts) {
    opts = opts || {};
    var dpr = window.BOOK_DPR || window.devicePixelRatio || 1;
    var W = canvas.clientWidth || 600, H = height;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.height = H + 'px';
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    var p = palette();

    var padL = 8, padR = 8, padT = 16, padB = 34;
    var n = values.length;
    var slot = (W - padL - padR) / n;
    var bw = Math.min(slot * 0.72, 64);
    var max = opts.max || Math.max.apply(null, values.concat([1e-6]));

    ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
    for (var i = 0; i < n; i++) {
      var cx = padL + slot * (i + 0.5);
      var h = (values[i] / max) * (H - padT - padB);
      ctx.fillStyle = colors[i] || p.accent;
      ctx.globalAlpha = opts.alpha ? opts.alpha[i] : 1;
      var y = H - padB - h;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(cx - bw / 2, y, bw, h, [4, 4, 0, 0]);
      else ctx.rect(cx - bw / 2, y, bw, h);
      ctx.fill();
      ctx.globalAlpha = 1;

      ctx.fillStyle = p.soft; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(opts.vfmt ? opts.vfmt(values[i]) : values[i].toFixed(2), cx, y - 3);
      ctx.fillStyle = p.faint; ctx.textBaseline = 'top';
      ctx.fillText(labels[i], cx, H - padB + 6);
    }
    ctx.strokeStyle = p.rule;
    ctx.beginPath(); ctx.moveTo(padL, H - padB); ctx.lineTo(W - padR, H - padB); ctx.stroke();
  }

  function softmax(logits, T) {
    var m = Math.max.apply(null, logits);
    var ex = logits.map(function (z) { return Math.exp((z - m) / T); });
    var s = ex.reduce(function (a, b) { return a + b; }, 0);
    return ex.map(function (e) { return e / s; });
  }

  REGISTRY['softmax'] = function (el) {
    var labels = ['cat', 'dog', 'fox', 'owl', 'ant'];
    var logits = [2.4, 1.9, 0.6, -0.4, -1.2];
    build(el, {
      title: 'Temperature: the same scores, a different distribution',
      height: 210,
      controls: [
        { name: 'T', label: 'temperature T', type: 'range', min: 0.1, max: 4, step: 0.05, value: 1,
          fmt: function (v) { return v.toFixed(2); } }
      ],
      draw: function (g, v, canvas) {
        var probs = softmax(logits, v.T);
        var p = palette();
        var cols = probs.map(function (_, i) { return i === 0 ? p.accent : p.concept; });
        barChart(canvas, 210, labels, probs, cols, { max: 1, vfmt: function (x) { return x.toFixed(3); } });
      },
      readout: function (v) {
        var probs = softmax(logits, v.T);
        var H = -probs.reduce(function (a, p) { return a + (p > 0 ? p * Math.log(p) : 0); }, 0);
        return 'logits z = [' + logits.join(', ') + ']   T = <b>' + v.T.toFixed(2) + '</b>\n' +
          'p = [' + probs.map(function (x) { return x.toFixed(3); }).join(', ') + ']   ' +
          'entropy = <b>' + H.toFixed(3) + '</b>\n' +
          'A low temperature always selects the top token. A high temperature makes all tokens equal. The order never changes.';
      }
    });
  };

  /* ----------------------------------------------------------------------
     Helpers for the widgets of this book
     ---------------------------------------------------------------------- */

  function pct(x, d) { return (100 * x).toFixed(d === undefined ? 0 : d) + '%'; }
  function money(x) { return '$' + (x >= 100 ? x.toFixed(0) : x >= 1 ? x.toFixed(2) : x.toFixed(3)); }
  function range(name, label, min, max, step, value, f) {
    return { name: name, label: label, type: 'range', min: min, max: max, step: step, value: value,
             fmt: f || function (v) { return String(v); } };
  }
  function check(name, label, value) { return { name: name, label: label, type: 'check', value: value }; }

  /* -- chapter 01: how much of a score is noise -------------------------- */
  REGISTRY['eval-noise'] = function (el) {
    function se(v) { return Math.sqrt(v.p * (1 - v.p) / v.n); }
    build(el, {
      title: 'How wide is the noise around a score?',
      height: 190, xrange: [0, 1], yrange: [0, 1.1],
      controls: [range('p', 'accuracy', 0.05, 0.99, 0.01, 0.78, function (x) { return pct(x); }),
                 range('n', 'test messages', 10, 2000, 10, 240)],
      draw: function (g, v) {
        var s = se(v);
        g.axes({ xticks: 10, yticks: 1, xfmt: function (x) { return pct(x); }, yfmt: function () { return ''; }, xlabel: 'accuracy that you could measure' });
        g.curve(function (x) { return Math.exp(-0.5 * Math.pow((x - v.p) / s, 2)); }, g.p.accent, 2.5);
        g.line(v.p - 1.96 * s, 0.12, v.p + 1.96 * s, 0.12, g.p.warn, 4);
      },
      readout: function (v) {
        var s = se(v);
        return 'standard error = <b>' + s.toFixed(3) + '</b>   95% interval: <b>' + pct(Math.max(0, v.p - 1.96 * s), 1) + '</b> to <b>' + pct(Math.min(1, v.p + 1.96 * s), 1) + '</b>\n' +
          'Four times as many messages make the interval half as wide.';
      }
    });
  };

  /* -- chapter 02: cost of an agent loop --------------------------------- */
  REGISTRY['cache-cost'] = function (el) {
    function none(v, n) { return n * v.P + v.d * n * (n + 1) / 2; }
    function hit(v, n) {
      if (!v.on) return none(v, n);
      var c = 1.25 * (v.P + v.d);
      for (var k = 2; k <= n; k++) c += v.read * (v.P + (k - 1) * v.d) + 1.25 * v.d;
      return c;
    }
    build(el, {
      title: 'Input cost of an agent loop, in units of one normal input token',
      height: 240, pad: { l: 58 },
      xrange: function (v) { return [1, v.n]; }, yrange: function (v) { return [0, none(v, v.n) * 1.08]; },
      controls: [range('P', 'fixed prefix (tokens)', 1000, 20000, 500, 6000), range('d', 'new tokens per turn', 100, 3000, 100, 800),
                 range('n', 'turns', 2, 60, 1, 20), range('read', 'price of a cache read', 0.02, 0.5, 0.01, 0.1, function (x) { return x.toFixed(2) + '×'; }),
                 check('on', 'the prefix stays the same', true)],
      draw: function (g, v) {
        g.axes({ xticks: 5, yticks: 4, xdec: 0, yfmt: function (y) { return Math.round(y / 1000) + 'k'; }, xlabel: 'turn' });
        g.curve(function (x) { return none(v, x); }, g.p.faint, 2, [5, 4]);
        g.curve(function (x) { return hit(v, Math.round(x)); }, g.p.accent, 2.5);
        g.legend([['no cache', g.p.faint], ['cache', g.p.accent]]);
      },
      readout: function (v) {
        var a = none(v, v.n), b = hit(v, v.n);
        return 'no cache <b>' + Math.round(a).toLocaleString() + '</b>   cache <b>' + Math.round(b).toLocaleString() + '</b>   saving <b>' + pct(1 - b / a) + '</b>\n' +
          (v.on ? 'Without a cache, the cost increases with the square of the number of turns.' : 'One changed token at the start of the prompt, and all of the saving is gone.');
      }
    });
  };

  /* -- chapter 03: saturation and length --------------------------------- */
  REGISTRY['bm25-saturation'] = function (el) {
    function part(tf, k1, b, ratio) { return tf * (k1 + 1) / (tf + k1 * (1 - b + b * ratio)); }
    build(el, {
      title: 'What is the tenth repetition of a word worth?',
      height: 230, xrange: [0, 12], yrange: function (v) { return [0, Math.max(3.2, v.k1 + 1.3)]; },
      controls: [range('k1', 'k₁', 0, 3, 0.1, 1.2, function (x) { return x.toFixed(1); }), range('b', 'b', 0, 1, 0.05, 0.75, function (x) { return x.toFixed(2); }),
                 range('r', 'document length / average', 0.25, 4, 0.25, 2, function (x) { return x.toFixed(2); })],
      draw: function (g, v) {
        g.axes({ xticks: 6, yticks: 4, xdec: 0, xlabel: 'how often the word is in the document' });
        g.line(0, v.k1 + 1, 12, v.k1 + 1, g.p.faint, 1, [4, 3]);
        g.curve(function (x) { return x === 0 ? 0 : part(x, v.k1, v.b, 1); }, g.p.concept, 2, [6, 4]);
        g.curve(function (x) { return x === 0 ? 0 : part(x, v.k1, v.b, v.r); }, g.p.accent, 2.5);
        g.legend([['average length', g.p.concept], ['this length', g.p.accent]]);
      },
      readout: function (v) {
        return 'one occurrence <b>' + part(1, v.k1, v.b, v.r).toFixed(2) + '</b>   two <b>' + part(2, v.k1, v.b, v.r).toFixed(2) + '</b>   ten <b>' +
          part(10, v.k1, v.b, v.r).toFixed(2) + '</b>   the limit is k₁ + 1 = <b>' + (v.k1 + 1).toFixed(1) + '</b>\n' +
          (v.k1 === 0 ? 'With k₁ = 0, only the presence of the word counts.' : v.b === 0 ? 'With b = 0, the length of the document has no effect.' : 'A document that is longer than the average needs more repetitions for the same score.');
      }
    });
  };

  /* -- chapter 04: context precision -------------------------------------- */
  REGISTRY['context-precision'] = function (el) {
    build(el, {
      title: 'Context precision: the same chunks, in a different order',
      height: 170,
      controls: [1, 2, 3, 4, 5].map(function (i) { return check('c' + i, 'chunk ' + i + ' is useful', i === 1 || i === 3); }),
      draw: function (g, v, canvas) {
        var rel = [v.c1, v.c2, v.c3, v.c4, v.c5], n = 0, p = palette();
        var vals = rel.map(function (r, i) { if (r) n++; return n / (i + 1); });
        barChart(canvas, 170, rel.map(function (r, i) { return 'P@' + (i + 1); }), vals,
          rel.map(function (r) { return r ? p.accent : p.rule; }), { max: 1 });
      },
      readout: function (v) {
        var rel = [v.c1, v.c2, v.c3, v.c4, v.c5], n = 0, s = 0, terms = [];
        rel.forEach(function (r, i) { if (r) { n++; s += n / (i + 1); terms.push(n + '/' + (i + 1)); } });
        return n ? '(' + terms.join(' + ') + ') / ' + n + ' = <b>' + (s / n).toFixed(3) + '</b>\nOnly the bars of the useful chunks count. Move a useful chunk up, and the score increases.'
                 : 'No useful chunk: the score is <b>0</b>.';
      }
    });
  };

  /* -- chapter 05: reciprocal rank fusion --------------------------------- */
  REGISTRY['rrf'] = function (el) {
    build(el, {
      title: 'Reciprocal rank fusion of two lists',
      height: 200,
      controls: [range('k', 'k', 1, 100, 1, 60), range('ab', 'rank of A in BM25', 1, 20, 1, 1), range('ad', 'rank of A in dense', 1, 20, 1, 18),
                 range('bb', 'rank of B in BM25', 1, 20, 1, 6), range('bd', 'rank of B in dense', 1, 20, 1, 5)],
      draw: function (g, v, canvas) {
        var p = palette(), a = 1 / (v.k + v.ab) + 1 / (v.k + v.ad), b = 1 / (v.k + v.bb) + 1 / (v.k + v.bd);
        barChart(canvas, 200, ['document A', 'document B'], [a, b], [p.accent, p.concept], { max: 1.25 * Math.max(a, b), vfmt: function (x) { return x.toFixed(4); } });
      },
      readout: function (v) {
        var a = 1 / (v.k + v.ab) + 1 / (v.k + v.ad), b = 1 / (v.k + v.bb) + 1 / (v.k + v.bd);
        return 'A = 1/' + (v.k + v.ab) + ' + 1/' + (v.k + v.ad) + ' = <b>' + a.toFixed(4) + '</b>   B = 1/' + (v.k + v.bb) + ' + 1/' + (v.k + v.bd) + ' = <b>' + b.toFixed(4) + '</b>\n' +
          'Winner: <b>' + (a > b ? 'A' : 'B') + '</b>. A small k rewards one excellent position. A large k rewards two good ones.';
      }
    });
  };

  /* -- chapter 06: the DPO loss ------------------------------------------- */
  REGISTRY['dpo'] = function (el) {
    var sig = function (x) { return 1 / (1 + Math.exp(-x)); };
    build(el, {
      title: 'The DPO loss, and how hard it pushes',
      height: 220, xrange: [-40, 40], yrange: [0, 4],
      controls: [range('m', 'margin gained over the reference', -40, 40, 1, 0), range('beta', 'β', 0.02, 0.5, 0.02, 0.1, function (x) { return x.toFixed(2); })],
      draw: function (g, v) {
        g.axes({ xticks: 8, yticks: 4, xdec: 0, xlabel: 'margin (nats)' });
        var f = function (m) { return -Math.log(sig(v.beta * m)); };
        g.curve(f, g.p.accent, 2.5); g.dot(v.m, f(v.m), g.p.warn, 5);
      },
      readout: function (v) {
        return 'loss = −ln σ(' + v.beta.toFixed(2) + ' × ' + v.m + ') = <b>' + (-Math.log(sig(v.beta * v.m))).toFixed(3) + '</b>   push = σ(−βm) = <b>' + sig(-v.beta * v.m).toFixed(3) + '</b>\n' +
          (v.m === 0 ? 'At the start, the model is the reference. The loss is ln 2 = 0.693 for each pair.' : v.m > 0 ? 'The model already prefers the better answer. Each further step pushes less.' : 'The model prefers the worse answer. This pair pushes hard.');
      }
    });
  };

  /* -- chapter 07: memory for training ------------------------------------ */
  REGISTRY['qlora-memory'] = function (el) {
    function parts(v) {
      var P = v.n * 1e9, a = P * v.share / 100;
      return [['full fine-tuning', 16 * P], ['LoRA, 16-bit base', 2 * P + 16 * a], ['QLoRA, 4-bit base', 0.516 * P + 16 * a]].map(function (x) { return [x[0], x[1] / 1e9]; });
    }
    build(el, {
      title: 'Memory for weights, gradients and optimizer (GB)',
      height: 220,
      controls: [range('n', 'parameters (billions)', 0.5, 70, 0.5, 8), range('share', 'trainable share (%)', 0.1, 5, 0.1, 0.5, function (x) { return x.toFixed(1); }),
                 range('gb', 'memory of the machine (GB)', 8, 192, 8, 24)],
      draw: function (g, v, canvas) {
        var p = palette(), x = parts(v);
        barChart(canvas, 220, x.map(function (a) { return a[0]; }), x.map(function (a) { return a[1]; }),
          x.map(function (a) { return a[1] <= v.gb * 0.8 ? p.accent : p.rule; }), { vfmt: function (y) { return y.toFixed(1); } });
      },
      readout: function (v) {
        var ok = parts(v).filter(function (a) { return a[1] <= v.gb * 0.8; }).map(function (a) { return a[0]; });
        return 'fits in 80% of ' + v.gb + ' GB: <b>' + (ok.join(', ') || 'nothing') + '</b>\nActivations come on top. They increase with the batch size and the sequence length.';
      }
    });
  };

  /* -- chapter 08: what the tool list costs ------------------------------- */
  REGISTRY['tool-cost'] = function (el) {
    function tok(v) { return v.turns * (v.tools * v.size + 500) + 400 * v.turns * (v.turns - 1) / 2; }
    build(el, {
      title: 'Input tokens of one task, and what they are',
      height: 210,
      controls: [range('tools', 'tools', 1, 100, 1, 40), range('size', 'tokens per tool', 50, 500, 10, 120), range('turns', 'model calls in the task', 1, 20, 1, 5)],
      draw: function (g, v, canvas) {
        var p = palette(), t = v.turns * v.tools * v.size;
        barChart(canvas, 210, ['tool definitions', 'prompt', 'calls and results'], [t, 500 * v.turns, 400 * v.turns * (v.turns - 1) / 2], [p.warn, p.concept, p.accent],
          { vfmt: function (x) { return Math.round(x).toLocaleString(); } });
      },
      readout: function (v) {
        var t = v.turns * v.tools * v.size, a = tok(v);
        return 'all input <b>' + Math.round(a).toLocaleString() + '</b> tokens. The tool definitions are <b>' + pct(t / a) + '</b> of them.\n' +
          'The model reads the complete list in each call. A cache makes this cheaper, but the model must still select from all of them.';
      }
    });
  };

  /* -- chapter 09: compounding errors -------------------------------------- */
  REGISTRY['chain-success'] = function (el) {
    var f = function (p, c, n) { return Math.pow(p + (1 - p) * c * p, n); };
    build(el, {
      title: 'The chance that all steps are correct',
      height: 230, xrange: [1, 40], yrange: [0, 1],
      controls: [range('p', 'chance that one step is correct', 0.7, 0.999, 0.001, 0.95, function (x) { return x.toFixed(3); }), range('n', 'steps', 1, 40, 1, 20),
                 range('c', 'errors that a check finds', 0, 1, 0.05, 0.8, function (x) { return pct(x); })],
      draw: function (g, v) {
        g.axes({ xticks: 3, yticks: 4, xdec: 0, yfmt: function (y) { return pct(y); }, xlabel: 'steps' });
        g.curve(function (n) { return f(v.p, 0, n); }, g.p.warn, 2, [5, 4]);
        g.curve(function (n) { return f(v.p, v.c, n); }, g.p.accent, 2.5);
        g.dot(v.n, f(v.p, 0, v.n), g.p.warn, 5); g.dot(v.n, f(v.p, v.c, v.n), g.p.accent, 5);
        g.legend([['no check', g.p.warn], ['check + one retry', g.p.accent]], true);
      },
      readout: function (v) {
        return 'no check: ' + v.p.toFixed(3) + '^' + v.n + ' = <b>' + pct(f(v.p, 0, v.n), 1) + '</b>   with the check: <b>' + pct(f(v.p, v.c, v.n), 1) + '</b>\n' +
          'A check that finds most errors is worth more than a slightly better model.';
      }
    });
  };

  /* -- chapter 10: act or ask ----------------------------------------------- */
  REGISTRY['act-or-ask'] = function (el) {
    build(el, {
      title: 'Act, or ask a person?',
      height: 220, xrange: [0, 1], yrange: function (v) { return [0, Math.max(v.err, v.ask * 1.5)]; }, pad: { l: 52 },
      controls: [range('p', 'chance that the system is correct', 0, 1, 0.01, 0.85, function (x) { return x.toFixed(2); }), range('err', 'cost of an error ($)', 1, 500, 1, 20),
                 range('ask', 'cost of a question ($)', 0.5, 20, 0.5, 2)],
      draw: function (g, v) {
        g.axes({ xticks: 5, yticks: 4, ydec: 0, xlabel: 'chance that the system is correct' });
        g.line(0, v.err, 1, 0, g.p.warn, 2.5); g.line(0, v.ask, 1, v.ask, g.p.concept, 2.5);
        g.dot(v.p, (1 - v.p) * v.err, g.p.warn, 5);
        g.legend([['expected cost of an act', g.p.warn], ['cost of a question', g.p.concept]]);
      },
      readout: function (v) {
        var act = (1 - v.p) * v.err, th = Math.max(0, 1 - v.ask / v.err);
        return 'act: (1 − ' + v.p.toFixed(2) + ') × ' + v.err + ' = <b>' + act.toFixed(2) + '</b>   ask: <b>' + v.ask.toFixed(2) + '</b>   →   <b>' + (act < v.ask ? 'act' : 'ask') + '</b>\n' +
          'The threshold is 1 − ' + v.ask + '/' + v.err + ' = <b>' + th.toFixed(3) + '</b>.';
      }
    });
  };

  REGISTRY['pattern-chooser'] = function (el) {
    build(el, {
      title: 'Describe your project, and read the parts that it needs',
      height: 60,
      controls: [check('exact', 'exact rules solve it', false), check('labels', 'the answer is one of a few labels', false), check('ex', 'I have 500 or more examples', false),
                 check('facts', 'it needs private facts', true), check('big', 'more than 50,000 tokens of facts', false), check('num', 'it calculates', false),
                 check('acts', 'it changes something', false), check('known', 'the steps are always the same', false), check('irr', 'an error is hard to undo', false), check('style', 'a special style that a prompt cannot give', false)],
      draw: function (g, v, canvas) {
        var n = plan(v).length, p = palette(), c = g.ctx;
        for (var i = 0; i < 7; i++) { c.fillStyle = i < n ? p.accent : p.rule; c.fillRect(12 + i * (g.W - 24) / 7, 24, (g.W - 24) / 7 - 6, 12); }
      },
      readout: function (v) { return 'Start with: <b>' + plan(v).join('</b> + <b>') + '</b>\nEach extra part is a part that can fail. Remove an answer that you are not sure about, and look at what disappears.'; }
    });
    function plan(v) {
      if (v.exact) return ['ordinary code'];
      var a = [v.labels && v.ex ? 'a small classifier' : 'one prompt'];
      if (v.facts) a.push(v.big ? 'RAG' : 'the documents in the prompt, cached');
      if (v.num) a.push('code for the calculations');
      if (v.acts) { a.push('tools'); a.push(v.known ? 'a workflow' : 'an agent loop'); }
      if (v.irr) a.push('a policy gate and a person');
      if (v.style && v.ex) a.push('a LoRA adapter');
      return a;
    }
  };

  /* -- chapter 13: one question, sixteen answers. The values are SQL results from ctx/warehouse.py -- */
  REGISTRY['one-number'] = function (el) {
    var V = { '0000': 192582000, '0001': 189990500, '0010': 183048500, '0011': 177659500, '0100': 166638000, '0101': 165419500, '0110': 157104500, '0111': 153088500,
              '1000': 1925820, '1001': 1899905, '1010': 1830485, '1011': 1776595, '1100': 1666380, '1101': 1654195, '1110': 1571045, '1111': 1530885 };
    function dollars(x) { return '$' + x.toLocaleString('en-US'); }
    function answer(v) { return V[[v.cents, v.cancelled, v.test, v.fiscal].map(function (x) { return x ? 1 : 0; }).join('')]; }
    build(el, {
      title: 'What was our revenue in fiscal Q3 2026?',
      height: 150,
      controls: [check('cents', 'amt is in cents', false), check('cancelled', 'cancelled orders do not count', false),
                 check('test', 'status T is a test order', false), check('fiscal', 'fiscal Q3 is August to October', false)],
      draw: function (g, v, canvas) {
        var p = palette();
        barChart(canvas, 150, ['the answer', 'the correct answer'], [answer(v), V['1111']], [answer(v) === V['1111'] ? p.concept : p.warn, p.concept], { vfmt: dollars });
      },
      readout: function (v) {
        var a = answer(v), r = a / V['1111'];
        return 'The answer is <b>' + dollars(a) + '</b>. ' + (r === 1 ? 'It is <b>correct</b>.' : r > 10 ? 'That is <b>' + Math.round(r) + ' times</b> the correct value.' : 'That is <b>' + ((r - 1) * 100).toFixed(1) + '%</b> too high.') +
          '\nEach of the 16 combinations is a valid query. Only one is the revenue.';
      }
    });
  };

  /* -- chapter 11: what does a review rule cost ----------------------------- */
  REGISTRY['review-queue'] = function (el) {
    function cost(v) {
      var bad = 1000 * v.err, slip = bad * (1 - v.catch), queue = bad * v.catch + (1000 - bad) * v.fa;
      return { slip: slip, queue: queue, person: queue * v.min / 60 * 40, error: slip * v.cost, all: 1000 * v.min / 60 * 40 };
    }
    build(el, {
      title: 'Cost of 1,000 invoices',
      height: 210,
      controls: [range('err', 'documents with an error', 0.01, 0.5, 0.01, 0.12, function (x) { return pct(x); }), range('catch', 'errors that the checks find', 0, 1, 0.01, 0.9, function (x) { return pct(x); }),
                 range('fa', 'correct documents sent to a person', 0, 0.5, 0.01, 0.1, function (x) { return pct(x); }), range('cost', 'cost of an error that passes ($)', 5, 500, 5, 60), range('min', 'minutes per review', 1, 10, 1, 3)],
      draw: function (g, v, canvas) {
        var c = cost(v), p = palette();
        barChart(canvas, 210, ['a person reads all', 'review queue', 'errors that pass'], [c.all, c.person, c.error], [p.rule, p.concept, p.warn], { vfmt: money });
      },
      readout: function (v) {
        var c = cost(v);
        return 'to a person: <b>' + Math.round(c.queue) + '</b>   errors that pass: <b>' + Math.round(c.slip) + '</b>   total <b>' + money(c.person + c.error) + '</b> against <b>' + money(c.all) + '</b>\n' +
          'A person costs 40 dollars per hour here, and makes no errors. The second part is optimistic.';
      }
    });
  };

  /* -- chapter 12: the policy ------------------------------------------------ */
  REGISTRY['policy'] = function (el) {
    function why(v) {
      if (!v.known) return 'the sender is not a known person';
      if (!v.clear) return 'it is not clear which meeting';
      if (v.external) return 'a customer meeting moves only with your approval';
      if (!v.mine) return 'another person is the organizer';
      if (v.hours < 4) return 'the meeting starts in less than 4 hours';
      if (!v.free) return 'there is no free time that follows the rules';
      return null;
    }
    build(el, {
      title: 'A colleague asks to move a meeting. Act, or ask?',
      height: 60,
      controls: [check('known', 'the sender is known', true), check('clear', 'the meeting is clear', true), check('external', 'a customer is in the meeting', false),
                 check('mine', 'Sam is the organizer', true), check('free', 'there is a free slot', true), range('hours', 'hours until the meeting', 0, 48, 1, 6)],
      draw: function (g, v) {
        var c = g.ctx, w = why(v);
        c.fillStyle = w ? g.p.warn : g.p.notebook; c.fillRect(12, 14, g.W - 24, 32);
        c.fillStyle = g.p.bg; c.font = 'bold 14px ui-sans-serif, sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
        c.fillText(w ? 'ASK' : 'ACT', g.W / 2, 31);
      },
      readout: function (v) { var w = why(v); return w ? 'Ask Sam, because <b>' + w + '</b>.' : 'No rule matches. <b>Move the meeting</b>, write a line to the log, and keep the undo.'; }
    });
  };

  function mount() {
    $$('[data-widget]').forEach(function (el) {
      var name = el.getAttribute('data-widget'), fn = REGISTRY[name];
      if (!fn) { el.innerHTML = '<div class="widget-title">missing widget: ' + name + '</div>'; return; }
      try { fn(el); }
      catch (e) { el.innerHTML = '<div class="widget-title">widget "' + name + '" failed: ' + e.message + '</div>'; }
    });
  }

  return { mount: mount, redrawAll: redrawAllWidgets, redrawVisible: redrawVisibleWidgets,
           markStale: markWidgetsStale, names: Object.keys(REGISTRY) };
})();
