(function () {
  'use strict';

  var realFetch = window.fetch.bind(window);
  var BASE = location.pathname.replace(/\/(index\.html|demo\.html|map)?$/, '');
  var DATA = BASE + '/static_demo/data/';
  var NO_TOGGLES = 'This static replay scores every source as recorded; turning sources off needs the full app.';

  var files = {};
  function load(name) {
    if (!files[name]) {
      files[name] = realFetch(DATA + name, { cache: 'no-cache' }).then(function (r) {
        if (!r.ok) throw new Error('recorded data ' + name + ': HTTP ' + r.status);
        return r.json();
      });
      files[name].catch(function () { delete files[name]; });
    }
    return files[name];
  }

  function clone(v) { return v == null ? v : JSON.parse(JSON.stringify(v)); }

  var cur = null;
  var acc = null;

  function clearAll(D) {
    acc = { checked: 0, limited: 0, ms: [], routed: new Set() };
    cur = { scene: null, step: 0, state: D.reset.state, help: D.reset.help };
  }

  function counters() {
    var n = acc.ms.length, sum = 0;
    for (var i = 0; i < n; i++) sum += acc.ms[i];
    return {
      posts_checked: acc.checked,
      help_routed: acc.routed.size,
      posts_limited: acc.limited,
      avg_check_ms: n ? Math.round(sum / n * 10) / 10 : null
    };
  }

  function stateNow() {
    var st = clone(cur.state);
    st.counters = counters();
    return st;
  }

  function fold(sceneId, rec) {
    var p = rec.post || {};
    if (p.checked) { acc.checked += 1; acc.ms.push(Number(p.ms) || 0); }
    if (p.limited) acc.limited += 1;
    ((rec.state && rec.state.pins) || []).forEach(function (pin) {
      acc.routed.add(sceneId + '|' + pin.cell + '|' + pin.service);
    });
  }

  function answer(status, body) {
    return new Response(JSON.stringify(body), {
      status: status,
      headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' }
    });
  }

  function route(D, method, rel, query) {
    var post = method === 'POST';
    if (rel === '/demo/reset') {
      if (!post) return answer(405, { detail: 'Method Not Allowed' });
      clearAll(D);
      return answer(200, stateNow());
    }
    var m = /^\/demo\/scene\/(-?\d+)$/.exec(rel);
    if (m) {
      if (!post) return answer(405, { detail: 'Method Not Allowed' });
      var n = String(Number(m[1])), sc = D.scenes[n];
      if (!sc) return answer(404, { detail: 'No scene ' + n + '; scenes are [' + Object.keys(D.scenes).join(', ') + '].' });
      cur = { scene: n, step: 0, state: sc.load, help: sc.help };
      return answer(200, stateNow());
    }
    if (rel === '/demo/step') {
      if (!post) return answer(405, { detail: 'Method Not Allowed' });
      var s = cur.scene !== null ? D.scenes[cur.scene] : null;
      if (!s || cur.step >= s.steps.length) return answer(200, { post: null, state: stateNow() });
      var rec = s.steps[cur.step];
      cur.step += 1;
      fold(Number(cur.scene), rec);
      cur.state = rec.state;
      cur.help = rec.help;
      return answer(200, { post: clone(rec.post), state: stateNow() });
    }
    if (rel === '/demo/state') return answer(200, stateNow());
    if (rel === '/help') return answer(200, clone(cur.help));
    if (rel === '/cells') {
      if ((query.get('exclude') || '').split(',').filter(Boolean).length) return answer(400, { detail: NO_TOGGLES });
      var name = D.cells[cur.state.scenario];
      if (!name) return answer(503, { detail: 'no recorded scores for scenario ' + cur.state.scenario });
      return load(name).then(function (fc) { return answer(200, fc); });
    }
    return answer(404, { detail: 'Not available in the static replay: ' + rel });
  }

  var API = /^\/(demo\/|help$|cells$)/;

  window.fetch = function (input, init) {
    var url;
    try { url = new URL(typeof input === 'string' ? input : (input && input.url) || String(input), location.href); }
    catch (e) { return realFetch(input, init); }
    if (url.origin !== location.origin) return realFetch(input, init);
    var path = url.pathname;
    if (BASE && path.indexOf(BASE + '/') !== 0) return realFetch(input, init);
    var rel = path.slice(BASE.length);
    if (!API.test(rel)) return realFetch(input, init);
    var method = String((init && init.method) || (input && input.method) || 'GET').toUpperCase();
    return load('demo.json').then(function (D) {
      if (!cur) clearAll(D);
      return route(D, method, rel, url.searchParams);
    });
  };

  function lockSources(root) {
    var boxes = root.querySelectorAll ? root.querySelectorAll('input[type=checkbox][data-src]') : [];
    for (var i = 0; i < boxes.length; i++) {
      if (!boxes[i].disabled) { boxes[i].disabled = true; boxes[i].title = NO_TOGGLES; }
    }
  }
  document.addEventListener('click', function (e) {
    var t = e.target;
    if (t && t.matches && t.matches('input[type=checkbox][data-src]')) { e.preventDefault(); e.stopPropagation(); }
  }, true);
  document.addEventListener('DOMContentLoaded', function () {
    var body = document.getElementById('src-body');
    if (!body || !window.MutationObserver) return;
    lockSources(body);
    new MutationObserver(function () { lockSources(body); }).observe(body, { childList: true, subtree: true });
  });
})();
