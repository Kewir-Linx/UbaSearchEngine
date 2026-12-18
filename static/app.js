/* UBaSearch front-end.
 *
 * Talks to:  GET /api/search?q=...&model=bm25|tfidf|boolean&stem=1|0&k=10
 * Expected JSON:
 * {
 *   "query": "...", "took_ms": 12.4, "total": 87,
 *   "terms": ["wing", "slipstream"],            // processed query terms (strings, or {term, dropped})
 *   "results": [{ "id": 1, "title": "...", "authors": "...", "source": "...",
 *                 "snippet": "...", "abstract": "...", "score": 7.31 }]
 * }
 * If the API is unreachable (e.g. page opened without Flask), a small built-in
 * sample collection and a client-side BM25 / TF-IDF / Boolean engine take over
 * so the interface can still be explored. A "Demo data" chip tells you when that happens.
 */
(function () {
  'use strict';

  var API = '/api/search';
  var COLORS = ['blue', 'red', 'yellow', 'green'];
  var MODEL_NAMES = { bm25: 'BM25', tfidf: 'TF-IDF', boolean: 'Boolean' };
  var SUGGESTIONS = [
    'boundary layer flat plate',
    'aeroelastic models of heated aircraft',
    '"shock wave" AND nose',
    'heat conduction NOT turbulent'
  ];

  var $ = function (s, r) { return (r || document).querySelector(s); };
  var el = {
    form: $('#form'), q: $('#q'), clear: $('#clearBtn'), slash: $('#slashHint'), go: $('.go'),
    history: $('#history'), seg: $('#modelSeg'), stem: $('#stemToggle'), suggest: $('#suggest'),
    area: $('#resultsArea'), list: $('#list'), stat: $('#statline'), terms: $('#terms'),
    more: $('#moreBtn'), demo: $('#demoChip'), theme: $('#themeBtn'), home: $('#home'),
    kvModel: $('#kvModel'), kvStem: $('#kvStem'), kvTime: $('#kvTime')
  };

  var state = { model: 'bm25', stem: true, k: 10, q: '', demo: false, req: 0, shown: 0 };
  var reduced = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ───────── helpers ───────── */
  function store(key, val) {
    try { if (val === undefined) return localStorage.getItem(key); localStorage.setItem(key, val); } catch (e) {}
    return null;
  }
  function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function reEsc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
  function icon(name) { return '<svg class="ic"><use href="#i-' + name + '"/></svg>'; }

  function highlight(text, terms) {
    var safe = esc(text);
    var t = (terms || []).filter(function (x) { return x && x.length > 1; }).map(reEsc);
    if (!t.length) return safe;
    var re = new RegExp('\\b(' + t.join('|') + ')[a-z0-9]*', 'gi');
    return safe.replace(re, function (m) { return '<mark>' + m + '</mark>'; });
  }

  function countUp(node, to) {
    if (reduced || to < 2) { node.textContent = to; return; }
    var t0 = performance.now(), dur = 500;
    (function tick(t) {
      var p = Math.min(1, (t - t0) / dur);
      node.textContent = Math.round(to * (1 - Math.pow(1 - p, 3)));
      if (p < 1) requestAnimationFrame(tick);
    })(t0);
  }

  /* ───────── theme ───────── */
  function setTheme(t) {
    document.documentElement.setAttribute('data-theme', t);
    store('uba-theme', t);
    var m = document.querySelector('meta[name="theme-color"]');
    if (m) m.setAttribute('content', t === 'dark' ? '#0E1014' : '#FFF6DA');
  }
  el.theme.addEventListener('click', function () {
    var next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    if (document.startViewTransition && !reduced) document.startViewTransition(function () { setTheme(next); });
    else setTheme(next);
  });

  /* ───────── segmented model control ───────── */
  function placeThumb() {
    var on = el.seg.querySelector('[aria-checked="true"]');
    var thumb = el.seg.querySelector('.seg-thumb');
    if (!on) return;
    thumb.style.width = on.offsetWidth + 'px';
    thumb.style.transform = 'translateX(' + (on.offsetLeft - 4) + 'px)';
    el.seg.setAttribute('data-m', state.model);
  }
  function setModel(m, run) {
    state.model = m;
    el.seg.querySelectorAll('button').forEach(function (b) { b.setAttribute('aria-checked', String(b.dataset.model === m)); });
    placeThumb();
    if (run && state.q) search(state.q, true);
  }
  el.seg.addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (b) setModel(b.dataset.model, true);
  });
  el.stem.addEventListener('click', function () {
    state.stem = !state.stem;
    el.stem.setAttribute('aria-checked', String(state.stem));
    if (state.q) search(state.q, true);
  });
  window.addEventListener('resize', placeThumb);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(placeThumb);

  /* ───────── suggestions ───────── */
  SUGGESTIONS.forEach(function (s, i) {
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'pill'; b.textContent = s;
    b.style.setProperty('--i', i); b.style.setProperty('--c', 'var(--' + COLORS[i % 4] + ')');
    b.addEventListener('click', function () { el.q.value = s; syncBox(); search(s); });
    el.suggest.appendChild(b);
  });

  /* ───────── placeholder typewriter ───────── */
  var typer = { id: 0, on: true };
  function typeLoop(i, c, del) {
    if (!typer.on) return;
    var s = SUGGESTIONS[i];
    el.q.placeholder = s.slice(0, c) + (c % 2 ? '' : '');
    var next = 70;
    if (!del && c === s.length) { del = true; next = 1600; }
    else if (del && c === 0) { del = false; i = (i + 1) % SUGGESTIONS.length; next = 350; }
    else c += del ? -1 : 1;
    if (del && next === 70) next = 28;
    typer.id = setTimeout(function () { typeLoop(i, c, del); }, next);
  }
  function startTyper() { if (reduced || typer.on && typer.id) return; typer.on = true; typeLoop(0, 0, false); }
  function stopTyper() { typer.on = false; clearTimeout(typer.id); typer.id = 0; el.q.placeholder = 'Search the collection'; }

  /* ───────── search box behaviour ───────── */
  function syncBox() {
    var has = el.q.value.length > 0;
    el.form.classList.toggle('has-text', has);
    el.clear.hidden = !has;
  }
  el.q.addEventListener('input', function () { syncBox(); hideHistory(); });
  var hideT = 0;
  el.q.addEventListener('focus', function () { clearTimeout(hideT); stopTyper(); if (!el.q.value) showHistory(); });
  el.q.addEventListener('blur', function () {
    hideT = setTimeout(hideHistory, 120);
    if (!el.q.value && !state.q) startTyper();
  });
  el.clear.addEventListener('click', function () { el.q.value = ''; syncBox(); el.q.focus(); });
  document.addEventListener('keydown', function (e) {
    var tag = (document.activeElement && document.activeElement.tagName) || '';
    if (e.key === '/' && tag !== 'INPUT' && tag !== 'TEXTAREA') { e.preventDefault(); el.q.focus(); el.q.select(); }
    if (e.key === 'Escape') { hideHistory(); if (document.activeElement === el.q) { if (el.q.value) { el.q.value = ''; syncBox(); } else el.q.blur(); } }
  });
  el.form.addEventListener('submit', function (e) { e.preventDefault(); var v = el.q.value.trim(); if (v) { el.q.blur(); search(v); } });
  el.home.addEventListener('click', function (e) { e.preventDefault(); reset(); });

  /* history */
  function getHistory() { try { return JSON.parse(store('uba-history') || '[]'); } catch (e) { return []; } }
  function pushHistory(q) {
    var h = getHistory().filter(function (x) { return x !== q; });
    h.unshift(q); store('uba-history', JSON.stringify(h.slice(0, 6)));
  }
  function showHistory() {
    var h = getHistory(); if (!h.length) return;
    el.history.innerHTML = '<div class="history-head">Recent</div>' + h.map(function (q) {
      return '<button type="button" role="option" data-q="' + esc(q) + '">' + icon('history') + '<span>' + esc(q) + '</span></button>';
    }).join('');
    el.history.hidden = false;
  }
  function hideHistory() { el.history.hidden = true; }
  el.history.addEventListener('mousedown', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    e.preventDefault(); el.q.value = b.dataset.q; syncBox(); hideHistory(); el.q.blur(); search(b.dataset.q);
  });

  /* ───────── data layer ───────── */
  function fetchJSON(url, ms) {
    var ctl = ('AbortController' in window) ? new AbortController() : null;
    var timer = setTimeout(function () { if (ctl) ctl.abort(); }, ms);
    return fetch(url, { signal: ctl ? ctl.signal : undefined, headers: { Accept: 'application/json' } })
      .then(function (r) {
        clearTimeout(timer);
        if (r.status === 400) {            // the server rejected the query (e.g. bad Boolean syntax)
          return r.json().then(function (j) { var e = new Error('bad query'); e.apiError = (j && j.error) || 'Invalid query'; throw e; });
        }
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.json();
      });
  }

  function runQuery(q) {
    var params = new URLSearchParams({ q: q, model: state.model, stem: state.stem ? '1' : '0', k: String(state.k) });
    return fetchJSON(API + '?' + params.toString(), 5000)
      .then(function (d) { if (!d || !Array.isArray(d.results)) throw new Error('bad payload'); state.demo = false; return d; })
      .catch(function (err) {
        if (err && err.apiError) { state.demo = false; return { error: err.apiError, results: [], terms: [] }; }
        state.demo = true;
        return new Promise(function (res) { setTimeout(function () { res(Demo.search(q, state.model, state.stem, state.k)); }, reduced ? 0 : 380); });
      });
  }

  /* ───────── search flow ───────── */
  function search(q, keepOpenState) {
    var append = false;
    if (q !== state.q || !keepOpenState) { if (q !== state.q) state.k = 10; }
    state.q = q;
    if (el.q.value !== q) { el.q.value = q; syncBox(); }
    stopTyper();
    document.body.classList.add('has-results');
    el.area.hidden = false;
    el.go.classList.add('busy');
    var id = ++state.req;
    if (!state.shown) el.list.innerHTML = '<div class="skel"></div><div class="skel"></div><div class="skel"></div>';
    syncUrl();

    runQuery(q).then(function (data) {
      if (id !== state.req) return;
      el.go.classList.remove('busy');
      el.demo.hidden = !state.demo;
      if (!data.error) pushHistory(q);
      render(data, append);
    });
  }

  function reset() {
    state.req++; state.q = ''; state.shown = 0; state.k = 10;
    document.body.classList.remove('has-results');
    el.area.hidden = true; el.list.innerHTML = ''; el.q.value = ''; syncBox();
    el.go.classList.remove('busy');
    syncUrl(); window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
    startTyper();
  }

  function syncUrl() {
    try {
      var u = new URL(location.href);
      if (state.q) { u.searchParams.set('q', state.q); u.searchParams.set('model', state.model); u.searchParams.set('stem', state.stem ? '1' : '0'); }
      else ['q', 'model', 'stem'].forEach(function (k) { u.searchParams.delete(k); });
      history.replaceState(null, '', u.toString());
    } catch (e) {}
  }

  /* ───────── rendering ───────── */
  function normTerms(data) {
    return (data.terms || []).map(function (t) { return typeof t === 'string' ? { term: t, dropped: false } : t; });
  }

  function render(data) {
    if (data.error) {
      state.shown = 0;
      el.list.innerHTML = '<div class="empty">' + icon('search-x') + '<h3>Check your query</h3><p>' + esc(data.error) + '</p></div>';
      el.stat.innerHTML = '';
      el.terms.innerHTML = '<span class="panel-sub">No terms.</span>';
      el.more.hidden = true;
      return;
    }
    var results = data.results || [];
    var terms = normTerms(data);
    var hl = (data.highlight && data.highlight.length ? data.highlight : terms.filter(function (t) { return !t.dropped; }).map(function (t) { return t.term; }));
    var start = state.shown < results.length && state.shown > 0 && state.k > 10 ? state.shown : 0;
    var top = results.length ? Math.max.apply(null, results.map(function (r) { return r.score || 0; })) || 1 : 1;

    if (!results.length) {
      el.list.innerHTML = '<div class="empty">' + icon('search-x') + '<h3>No matches</h3><p>Nothing in the collection fits <b>' + esc(state.q) +
        '</b>. Try fewer words, switch the ranking model, or turn stemming on.</p></div>';
    } else {
      el.list.innerHTML = results.map(function (r, i) {
        var c = COLORS[i % 4];
        var isNew = i >= start;
        var pct = Math.max(6, Math.round(((r.score || 0) / top) * 100));
        var abstract = r.abstract && r.abstract !== r.snippet ? r.abstract : '';
        var meta = ['<span>' + icon('file-text') + 'Doc ' + esc(r.id) + '</span>'];
        if (r.authors) meta.push('<span>' + esc(r.authors) + '</span>');
        if (r.source) meta.push('<span>' + esc(String(r.source).slice(0, 70)) + '</span>');
        return '<article class="card c-' + c + (isNew ? ' enter' : '') + '" style="--i:' + (i - start) + '">' +
          '<div class="rank">' + String(i + 1).padStart(2, '0') + '</div>' +
          '<div class="body">' +
            '<div class="meta">' + meta.join('') + '</div>' +
            '<h3>' + highlight(r.title || 'Untitled', hl) + '</h3>' +
            '<p class="snip">' + highlight(r.snippet || '', hl) + '</p>' +
            (abstract ? '<div class="full-wrap"><div><p class="full">' + highlight(abstract, hl) + '</p></div></div>' : '') +
            '<div class="foot-row">' +
              '<span class="score"><span class="bar" style="--w:' + (state.model === 'boolean' ? 100 : pct) + '%"><i></i></span>' +
              (state.model === 'boolean' ? 'match' : (r.score || 0).toFixed(2)) + '</span>' +
              (abstract ? '<button class="expand" type="button" aria-expanded="false">Read abstract' + icon('chevron-down') + '</button>' : '') +
            '</div>' +
          '</div></article>';
      }).join('');
    }
    state.shown = results.length;

    // stat line
    var total = data.total != null ? data.total : results.length;
    el.stat.innerHTML = '<span class="badge m-' + state.model + '">' + MODEL_NAMES[state.model] + '</span>' +
      '<span>Top <strong id="nShown">0</strong> of <strong id="nTotal">0</strong> matches</span><span class="dot"></span>' +
      '<span>' + icon('clock').replace('class="ic"', 'class="ic" style="vertical-align:-2px"') + ' <strong>' + (data.took_ms != null ? Number(data.took_ms).toFixed(1) : '0') + '</strong> ms</span>';
    countUp($('#nShown'), results.length); countUp($('#nTotal'), total);

    // side panel
    el.terms.innerHTML = terms.length ? terms.map(function (t, i) {
      return '<span class="term' + (t.dropped ? ' dropped' : '') + '" style="--i:' + i + ';--c:var(--' + COLORS[i % 4] + ')">' + esc(t.term) + '</span>';
    }).join('') : '<span class="panel-sub">No terms.</span>';
    el.kvModel.textContent = MODEL_NAMES[state.model];
    el.kvStem.textContent = state.stem ? 'On' : 'Off';
    el.kvTime.textContent = (data.took_ms != null ? Number(data.took_ms).toFixed(1) : '0') + ' ms';

    el.more.hidden = !(results.length >= state.k && state.k < 50);
    if (start === 0) window.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
  }

  el.list.addEventListener('click', function (e) {
    var b = e.target.closest('.expand'); if (!b) return;
    var card = b.closest('.card'); var open = card.classList.toggle('open');
    b.setAttribute('aria-expanded', String(open));
    b.firstChild.nodeValue = open ? 'Hide abstract' : 'Read abstract';
  });
  el.more.addEventListener('click', function () { state.k += 10; search(state.q, true); });

  /* ───────── ambient motion ───────── */
  (function parallax() {
    if (reduced || !window.matchMedia('(hover: hover)').matches) return;
    var shapes = Array.prototype.slice.call(document.querySelectorAll('.shape'));
    var tick = false, mx = 0, my = 0;
    window.addEventListener('mousemove', function (e) {
      mx = e.clientX / innerWidth - .5; my = e.clientY / innerHeight - .5;
      if (tick) return; tick = true;
      requestAnimationFrame(function () {
        shapes.forEach(function (s) {
          var d = parseFloat(s.dataset.depth || 10);
          s.style.setProperty('--px', (mx * d * 2).toFixed(1) + 'px');
          s.style.setProperty('--py', (my * d * 2).toFixed(1) + 'px');
        });
        tick = false;
      });
    }, { passive: true });
  })();
  window.addEventListener('scroll', function () { document.body.classList.toggle('scrolled', scrollY > 8); }, { passive: true });

  /* ───────── Demo engine (fallback when no API) ───────── */
  var Demo = (function () {
    var DOCS = [
      [1, 'experimental investigation of the aerodynamics of a wing in a slipstream', 'brenckman, m.', 'j. ae. scs. 25, 1958', 'an experimental study of a wing in a propeller slipstream was made in order to determine the spanwise distribution of the lift increase due to slipstream. the results show that the lift increase is largest where the slipstream passes over the wing.'],
      [2, 'simple shear flow past a flat plate in an incompressible fluid of small viscosity', 'ting-yili', 'rensselaer polytechnic institute', 'in the study of high-speed viscous flow past a two-dimensional body it is usually necessary to consider a curved shock wave emitting from the nose of the body. the boundary layer on the plate is treated for small viscosity.'],
      [3, 'the boundary layer in simple shear flow past a flat plate', 'm. b. glauert', 'university of manchester', 'the boundary-layer equations are presented for steady incompressible flow with no pressure gradient. solutions are found for the velocity profile and the skin friction on a flat plate.'],
      [4, 'heat conduction in the laminar boundary layer on a flat plate with variable wall temperature', 'lighthill, m. j.', 'proc. roy. soc. 1950', 'the rate of heat transfer from a flat plate in a laminar boundary layer is calculated when the wall temperature varies along the plate. heat conduction into the plate is neglected in the first approximation.'],
      [5, 'aeroelastic problems of high speed aircraft structures', 'fung, y. c.', 'j. aero. sci. 1955', 'structural and aeroelastic problems associated with flight at high speed are reviewed, including flutter, divergence and the effects of aerodynamic heating on the stiffness of lifting surfaces.'],
      [6, 'similarity laws for aeroelastic models of heated wings', 'molyneux, w. g.', 'aeronautical research council', 'the similarity laws that must be obeyed when constructing aeroelastic models of heated high speed aircraft are derived. scaling of temperature, stiffness and aerodynamic load is considered.'],
      [7, 'shock wave interaction with a turbulent boundary layer', 'liepmann, h. w.', 'j. ae. scs. 1946', 'experiments on the interaction of a normal shock wave with a boundary layer show that separation occurs when the pressure rise exceeds a critical value. turbulent layers resist separation better than laminar ones.'],
      [8, 'theory of supersonic flow past a slender body of revolution', 'von karman, t.', 'california institute of technology', 'a method is given for calculating the pressure distribution over a pointed body of revolution in supersonic flow. the attached shock wave at the nose is treated to first order.'],
      [9, 'flutter of swept wings at transonic speeds', 'barmby, j. g.', 'naca report', 'flutter speeds of swept wings are examined through a series of wind tunnel tests. sweepback raises the flutter speed in the subsonic range but the effect weakens near mach one.'],
      [10, 'effects of aerodynamic heating on the strength of aircraft structures', 'heldenfels, r. r.', 'naca technical note', 'aerodynamic heating at high mach numbers produces thermal stresses and reduces the strength of the skin. the temperature distribution in a heated wing structure is analysed.'],
      [11, 'laminar boundary layer behind a moving shock wave', 'mirels, h.', 'naca technical note', 'the laminar boundary layer on a flat plate behind a shock wave moving through a tube is analysed. heat transfer and skin friction are compared with steady flow values.'],
      [12, 'lift and moment of a wing oscillating in an incompressible flow', 'theodorsen, t.', 'naca report', 'the unsteady lift and pitching moment on an oscillating aerofoil are determined using potential theory. the wake influence is included through a circulation function of reduced frequency.'],
      [13, 'transition from laminar to turbulent flow on a flat plate', 'schubauer, g. b.', 'j. res. nbs', 'measurements of velocity fluctuations in the boundary layer reveal the growth of small disturbances before the onset of turbulence on a flat plate. the critical reynolds number depends on free stream turbulence.'],
      [14, 'pressure distribution on a cone at supersonic speed with an attached shock', 'taylor, g. i.', 'proc. roy. soc.', 'the shock wave attached to the nose of a cone in supersonic flow is analysed. the pressure on the cone surface is found by integrating the conical flow equations.'],
      [15, 'viscous drag of a flat plate in compressible flow', 'chapman, d. r.', 'naca report', 'skin friction drag on a flat plate in compressible flow is calculated for laminar and turbulent boundary layers. the effect of heat transfer at the wall on drag is considered.'],
      [16, 'structural dynamics of thin wings under thermal loading', 'budiansky, b.', 'j. aero. sci.', 'natural frequencies of thin wings fall as the temperature rises because the thermal stresses reduce the effective stiffness. a simple method for estimating the change is presented.'],
      [17, 'jet in a slipstream: lift augmentation by blowing over the wing', 'davidson, i. m.', 'aeronautical research council', 'blowing a jet over the flap increases the lift coefficient. measurements in a propeller slipstream show that the augmented lift depends on the momentum of the jet.'],
      [18, 'heat transfer to a blunt nose at hypersonic speed', 'fay, j. a.', 'j. aero. sci. 1958', 'the stagnation point heat transfer on a blunt body in hypersonic flow is derived from boundary layer theory. a strong detached shock wave stands ahead of the nose.'],
      [19, 'turbulent skin friction on a flat plate with pressure gradient', 'clauser, f. h.', 'j. aero. sci.', 'turbulent boundary layers in a pressure gradient are studied through measurements of velocity profiles. the skin friction is correlated with a shape parameter of the profile.'],
      [20, 'vibration of a cantilever plate heated non-uniformly', 'gossard, m. l.', 'naca technical note', 'the vibration of a cantilever plate with a non-uniform temperature distribution is studied. the plate models a wing of small thickness subject to aerodynamic heating.']
    ].map(function (d) { return { id: d[0], title: d[1], authors: d[2], source: d[3], abstract: d[4] }; });

    var STOP = new Set('a an and are as at be been by for from has have in is it its of on or that the their there this those these to was were which with what how do does into than then also can'.split(' '));
    function stemmer(w) { return w.length > 4 ? w.replace(/(ational|ically)$/, 'ate').replace(/(ing|edly|ed|es|ly|s)$/, '') : w; }
    function words(t) { return (t.toLowerCase().match(/[a-z0-9]+/g) || []); }
    function analyse(text, stem) { return words(text).filter(function (w) { return !STOP.has(w); }).map(function (w) { return stem ? stemmer(w) : w; }); }
    var cache = {};
    function build(stem) {
      var key = stem ? 's' : 'n'; if (cache[key]) return cache[key];
      var df = {}, docs = DOCS.map(function (d) {
        var toks = analyse(d.title + ' ' + d.abstract, stem), tf = {};
        toks.forEach(function (t) { tf[t] = (tf[t] || 0) + 1; });
        Object.keys(tf).forEach(function (t) { df[t] = (df[t] || 0) + 1; });
        return { d: d, tf: tf, len: toks.length, norm: 0, text: ' ' + words(d.title + ' ' + d.abstract).join(' ') + ' ' };
      });
      var N = docs.length, avg = docs.reduce(function (a, x) { return a + x.len; }, 0) / N;
      docs.forEach(function (x) { var s = 0; Object.keys(x.tf).forEach(function (t) { var w = (1 + Math.log(x.tf[t])) * Math.log(N / df[t]); s += w * w; }); x.norm = Math.sqrt(s) || 1; });
      return (cache[key] = { df: df, docs: docs, N: N, avg: avg });
    }
    function bm25(ix, qt) {
      return ix.docs.map(function (x) {
        var s = 0; qt.forEach(function (t) {
          var f = x.tf[t]; if (!f) return; var n = ix.df[t];
          s += Math.log(1 + (ix.N - n + .5) / (n + .5)) * (f * 2.5) / (f + 1.5 * (.25 + .75 * x.len / ix.avg));
        }); return s;
      });
    }
    function tfidf(ix, qt) {
      var q = {}; qt.forEach(function (t) { q[t] = (q[t] || 0) + 1; });
      var qn = 0, qw = {}; Object.keys(q).forEach(function (t) { if (!ix.df[t]) return; qw[t] = (1 + Math.log(q[t])) * Math.log(ix.N / ix.df[t]); qn += qw[t] * qw[t]; });
      qn = Math.sqrt(qn) || 1;
      return ix.docs.map(function (x) {
        var s = 0; Object.keys(qw).forEach(function (t) { if (x.tf[t]) s += qw[t] * (1 + Math.log(x.tf[t])) * Math.log(ix.N / ix.df[t]); });
        return s / (qn * x.norm);
      });
    }
    function booleanMatch(ix, raw, stem) {
      var toks = []; raw.replace(/"([^"]+)"|(\S+)/g, function (m, p, w) { toks.push(p ? { p: words(p).join(' ') } : { w: w }); });
      var cur = null, op = 'AND', neg = false, pos = [];
      toks.forEach(function (t) {
        if (t.w === 'AND' || t.w === 'OR') { op = t.w; return; }
        if (t.w === 'NOT') { neg = true; return; }
        var set = new Set();
        if (t.p) { ix.docs.forEach(function (x, i) { if (x.text.indexOf(' ' + t.p + ' ') > -1) set.add(i); }); pos.push.apply(pos, analyse(t.p, stem)); }
        else { var a = analyse(t.w, stem)[0]; if (a) { pos.push(a); ix.docs.forEach(function (x, i) { if (x.tf[a]) set.add(i); }); } else return; }
        if (neg) { var all = new Set(); ix.docs.forEach(function (_, i) { if (!set.has(i)) all.add(i); }); set = all; neg = false; }
        if (cur === null) cur = set;
        else if (op === 'OR') set.forEach(function (i) { cur.add(i); });
        else cur = new Set(Array.from(cur).filter(function (i) { return set.has(i); }));
        op = 'AND';
      });
      return { set: cur || new Set(), pos: pos };
    }
    function snippet(text, hl) {
      var sents = text.split(/(?<=\.)\s+/), best = sents[0], bs = -1;
      sents.forEach(function (s) { var l = s.toLowerCase(), c = hl.reduce(function (a, t) { return a + (t.length > 1 && l.indexOf(t) > -1 ? 1 : 0); }, 0); if (c > bs) { bs = c; best = s; } });
      return best.length > 230 ? best.slice(0, 227).replace(/\s+\S*$/, '') + '…' : best;
    }
    function search(q, model, stem, k) {
      var t0 = performance.now(), ix = build(stem), qt, scores, idx;
      var raw = words(q).map(function (w) { return { term: stem ? stemmer(w) : w, dropped: STOP.has(w) }; });
      var terms = raw.filter(function (t) { return !/^(and|or|not)$/.test(t.term); });
      if (model === 'boolean') {
        var m = booleanMatch(ix, q, stem); qt = m.pos; scores = bm25(ix, qt);
        idx = Array.from(m.set);
      } else {
        qt = analyse(q.replace(/"/g, ' ').replace(/\b(AND|OR|NOT)\b/g, ' '), stem);
        scores = model === 'tfidf' ? tfidf(ix, qt) : bm25(ix, qt);
        idx = scores.map(function (s, i) { return s > 0 ? i : -1; }).filter(function (i) { return i >= 0; });
      }
      idx.sort(function (a, b) { return scores[b] - scores[a] || a - b; });
      var hl = qt.length ? qt : [];
      var out = idx.slice(0, k).map(function (i) {
        var d = ix.docs[i].d; return { id: d.id, title: d.title, authors: d.authors, source: d.source, abstract: d.abstract, snippet: snippet(d.abstract, hl), score: model === 'boolean' ? 1 : scores[i] };
      });
      return { query: q, took_ms: performance.now() - t0, total: idx.length, terms: terms, highlight: hl, results: out };
    }
    return { search: search };
  })();

  /* ───────── boot ───────── */
  syncBox();
  placeThumb();
  startTyper();
  (function fromUrl() {
    try {
      var p = new URL(location.href).searchParams;
      var m = p.get('model'); if (m && MODEL_NAMES[m]) setModel(m, false);
      if (p.get('stem') === '0') { state.stem = false; el.stem.setAttribute('aria-checked', 'false'); }
      var q = p.get('q'); if (q) search(q.slice(0, 300));
    } catch (e) {}
  })();
})();