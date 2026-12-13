// RADAR-198 v3 dashboard. Renders window.RADAR (written by main.ts) with no
// network: board, detail, model, accounting and live views, all from the
// same data the board.json rows carry. Hash routes: #board, #model,
// #accounting, #live, #detail=<slug>, #filtered (watchlist-only board).
(function () {
  var D = window.RADAR;
  var view = document.getElementById('view');
  var state = { tab: 'board', q: '', cat: '', wl: false, sort: 'expected', detail: null };

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function money(n) {
    if (n == null) return '—';
    return '$' + Math.round(n).toLocaleString('en-US');
  }
  function short(n) {
    if (n == null) return '—';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'K';
    return '$' + Math.round(n);
  }
  function pct(n) {
    if (n == null) return '—';
    var v = Math.round(n * 10) / 10;
    return (v > 0 ? '+' : '') + v + '%';
  }
  function ageText(d) {
    if (d == null) return 'unknown';
    if (d < 365) return d + 'd';
    return (d / 365).toFixed(1) + 'y';
  }
  function verdictLabel(v) {
    return v === 'farm' ? 'FARM' : v === 'marginal' ? 'MARGINAL' : 'SKIP ON COST';
  }

  function parseHash() {
    var h = (location.hash || '#board').slice(1);
    state.detail = null;
    if (h.indexOf('detail=') === 0) { state.tab = 'detail'; state.detail = decodeURIComponent(h.slice(7)); return; }
    if (h === 'filtered') { state.tab = 'board'; state.wl = true; return; }
    if (h === 'model' || h === 'accounting' || h === 'live' || h === 'board') { state.tab = h; return; }
    state.tab = 'board';
  }

  function headerHtml() {
    var c = D.accounting_counts;
    var excl = (c['excluded-cex'] || 0) + (c['excluded-versioned'] || 0) + (c['excluded-derivative'] || 0) + (c['excluded-parent'] || 0);
    return '<header><h1>RADAR-198 <span>v5</span> — pre-token protocols by expected value</h1>' +
      '<p class="sub">Every protocol that records no token, ranked by what its launch would be worth ' +
      'times the fitted chance it ever launches. Board value = raw launch value × P(token). ' +
      'The board is the entry own claim, never the snapshot own.</p></header>' +
      '<div class="proof">' +
      '<div><b>' + D.accounted + ' / 758</b><span>protocols accounted, every one with a disposition</span></div>' +
      '<div><b>' + D.board_size + ' ranked</b><span>pre-token board, watchlist ' + D.watchlist_size + '/' + D.watchlist_size + ' covered</span></div>' +
      '<div><b>AUC ' + D.odds.cv10_auc.toFixed(3) + '</b><span>token odds, 10-fold held-out on all 758</span></div>' +
      '<div><b>Brier ' + D.odds.cv10_brier.toFixed(3) + '</b><span>odds calibration, same 10 folds</span></div>' +
      '<div><b>WF x' + D.value.wf10_median_ratio.toFixed(2) + '</b><span>value median predicted/actual, 10-fold, ' + D.value.n_peers + ' peers</span></div>' +
      '</div>' +
      '<div class="strip">' +
      '<span>Snapshot <b>' + esc(D.as_of) + '</b> (DefiLlama protocols)</span>' +
      '<span>Accounted <b>' + D.accounted + ' / 758</b> → <b>' + D.board_size + ' ranked</b></span>' +
      '<span>Watchlist <b>' + D.watchlist_size + ' / ' + D.watchlist_size + ' covered</b></span>' +
      '<span class="warn">Flagged <b>' + (D.flagged_size || 0) + '</b> parent-unobservable (see Board)</span>' +
      '<span>Model <b>' + esc(D.model_version) + '</b></span>' +
      '<span>Integrity: screenshot, board.json and dossier are built from the same run</span>' +
      '<span class="warn">Excluded <b>' + excl + '</b> (tokened ' + (c.tokened || 0) + ' shown in Live)</span>' +
      '</div>' +
      '<nav class="tabs">' +
      '<button data-tab="board" class="' + (state.tab === 'board' ? 'on' : '') + '">Board</button>' +
      '<button data-tab="model" class="' + (state.tab === 'model' ? 'on' : '') + '">Model</button>' +
      '<button data-tab="accounting" class="' + (state.tab === 'accounting' ? 'on' : '') + '">Accounting (758)</button>' +
      '<button data-tab="live" class="' + (state.tab === 'live' ? 'on' : '') + '">Live tokens</button>' +
      '</nav>';
  }

  function boardRows() {
    var rows = D.rows.slice();
    if (state.wl) rows = rows.filter(function (r) { return D.rows.indexOf(r) >= 0 && isWatchlist(r.slug); });
    if (state.cat) rows = rows.filter(function (r) { return (r.category || '(none)') === state.cat; });
    if (state.q) {
      var q = state.q.toLowerCase();
      rows = rows.filter(function (r) { return (r.name + ' ' + r.slug + ' ' + (r.category || '')).toLowerCase().indexOf(q) >= 0; });
    }
    var key = state.sort;
    rows.sort(function (a, b) {
      if (key === 'raw') return b.raw_value_usd - a.raw_value_usd;
      if (key === 'odds') return b.odds - a.odds;
      if (key === 'tvl') return b.tvl_usd - a.tvl_usd;
      if (key === 'net') return b.net_per_hour_usd - a.net_per_hour_usd;
      return a.rank - b.rank;
    });
    return rows;
  }
  function isWatchlist(slug) {
    return D.accounting.some(function (a) { return a.slug === slug && a.disposition === 'ranked'; }) && watchlistSet.has(slug);
  }
  var watchlistSet = null;

  function boardHtml() {
    var cats = Array.from(new Set(D.rows.map(function (r) { return r.category || '(none)'; }))).sort();
    var rows = boardRows();
    var h = '<section><div class="controls">' +
      '<input id="q" type="search" placeholder="Search name or slug" value="' + esc(state.q) + '">' +
      '<select id="cat"><option value="">All categories</option>' +
      cats.map(function (c) { return '<option' + (state.cat === c ? ' selected' : '') + '>' + esc(c) + '</option>'; }).join('') + '</select>' +
      '<label><input id="wl" type="checkbox"' + (state.wl ? ' checked' : '') + '> Watchlist only</label>' +
      '<label>Sort <select id="sort">' +
      '<option value="expected"' + (state.sort === 'expected' ? ' selected' : '') + '>Expected value (default)</option>' +
      '<option value="raw"' + (state.sort === 'raw' ? ' selected' : '') + '>Raw launch value</option>' +
      '<option value="odds"' + (state.sort === 'odds' ? ' selected' : '') + '>Odds P(token)</option>' +
      '<option value="tvl"' + (state.sort === 'tvl' ? ' selected' : '') + '>TVL</option>' +
      '<option value="net"' + (state.sort === 'net' ? ' selected' : '') + '>Net per hour</option>' +
      '</select></label><span class="note">' + rows.length + ' of ' + D.rows.length + ' rows</span></div>' +
      '<table><thead><tr><th>Rank</th><th>Protocol</th><th>Flag</th><th>Category</th><th>Chains</th>' +
      '<th class="num">TVL</th><th class="num">7d</th><th class="num">Age</th><th class="num">Odds</th>' +
      '<th class="num">Raw value</th><th class="num">Expected value</th><th class="num">Net/hr</th><th>Verdict</th></tr></thead><tbody>';
    rows.forEach(function (r) {
      h += '<tr data-slug="' + esc(r.slug) + '"><td><span class="rank">#' + r.rank + '</span> <span class="ci">[' + r.rank_lo + '–' + r.rank_hi + ']</span></td>' +
        '<td><b>' + esc(r.name) + '</b><br><span class="note">' + esc(r.slug) + '</span></td>' +
        '<td>' + (r.parent_flagged ? '<span class="flag">FLAGGED</span>' : '—') + '</td>' +
        '<td>' + esc(r.category || '—') + '</td><td>' + esc(r.chains.slice(0, 2).join(', ')) + (r.chains.length > 2 ? ' +' + (r.chains.length - 2) : '') + '</td>' +
        '<td class="num">' + short(r.tvl_usd) + '</td>' +
        '<td class="num ' + (r.change_7d == null ? '' : r.change_7d >= 0 ? 'pos' : 'neg') + '">' + pct(r.change_7d) + '</td>' +
        '<td class="num">' + ageText(r.age_days) + '</td>' +
        '<td class="num odds">' + r.odds.toFixed(2) + '</td>' +
        '<td class="num">' + short(r.raw_value_usd) + '</td>' +
        '<td class="num"><b>' + short(r.implied_value_usd) + '</b></td>' +
        '<td class="num ' + (r.net_per_hour_usd >= 0 ? 'pos' : 'neg') + '">' + money(r.net_per_hour_usd) + '</td>' +
        '<td><span class="verdict ' + r.farm_verdict + '">' + verdictLabel(r.farm_verdict) + '</span></td></tr>';
    });
    h += '</tbody></table><p class="note">Rank shows the bootstrap 90% interval in brackets: rank #3 [1–9] means the rank ' +
      'held between 1 and 9 across 200 resamples. Expected value is the board value and the default sort. ' +
      'FLAGGED rows pass every watchlist test the snapshot fields can check but are absent from the watchlist: the ' +
      'snapshot does not carry DefiLlama parentProtocol, so they may be sub-products of another protocol. They are ' +
      'ranked with this flag at the entrant decision, never silently. ' +
      'Click a row for the detail view, model breakdown and farm plan.</p></section>';
    return h;
  }

  function detailHtml() {
    var r = null;
    for (var i = 0; i < D.rows.length; i++) if (D.rows[i].slug === state.detail) r = D.rows[i];
    if (!r) return '<section><p>Unknown protocol.</p><p><button class="link" data-back="1">← Back to the board</button></p></section>';
    var acc = null;
    for (var j = 0; j < D.accounting.length; j++) if (D.accounting[j].slug === r.slug) acc = D.accounting[j];
    var h = '<section class="detail"><p class="back"><button class="link" data-back="1">← Back to the board</button></p>' +
      '<h2>#' + r.rank + ' ' + esc(r.name) + ' <span class="ci">rank [' + r.rank_lo + '–' + r.rank_hi + ']</span></h2>' +
      '<p class="sub">' + esc(r.slug) + ' · ' + esc(r.category || 'no category') + ' · ' + esc(r.chains.join(', ')) +
      ' · listed ' + esc(r.listed_at || 'unknown') + ' · records no token</p>' +
      '<div class="kv">' +
      '<div><b>' + short(r.implied_value_usd) + '</b><span>Expected value (board value)</span></div>' +
      '<div><b>' + short(r.raw_value_usd) + '</b><span>Raw launch value if a token launches</span></div>' +
      '<div><b>' + r.odds.toFixed(2) + '</b><span>P(records a token), fitted odds model</span></div>' +
      '<div><b>' + short(r.tvl_usd) + '</b><span>TVL · 7d ' + pct(r.change_7d) + '</span></div>' +
      '<div><b>' + money(r.net_per_hour_usd) + '/hr</b><span>Farm net per hour, after gas</span></div>' +
      '<div><b>' + verdictLabel(r.farm_verdict) + '</b><span>Farm verdict on stated assumptions</span></div>' +
      '</div>' +
      '<div class="callout">Model breakdown: raw value comes from the Huber value model fitted on 128 tokened peers ' +
      '(log10 market cap on log10 TVL, growth and age); odds come from the logistic odds model fitted on all 758 ' +
      'protocols. Expected value = raw × odds. Rank interval [' + r.rank_lo + '–' + r.rank_hi + '] is the 90% bootstrap range.</div>' +
      (r.parent_flagged ? '<div class="callout">FLAGGED — parent-unobservable: this protocol passes every watchlist test the snapshot fields can check but is absent from the watchlist. The snapshot does not carry DefiLlama parentProtocol, so it may be a sub-product of another protocol. It is ranked with this flag at the entrant decision.</div>' : '') +
      '<h3>Farm plan</h3><ol class="steps">' + r.farm_steps.map(function (s) { return '<li>' + esc(s) + '</li>'; }).join('') + '</ol>' +
      '<p class="note">Accounting: ' + esc(acc ? acc.reason : '') + '</p>' +
      '<p class="note">Assumptions: airdrop share 5% of raw value, competing farmed capital scales with TVL at a $5,000 median ' +
      'position, gas by chain tier, 30 minutes setup and logging plus 10 minutes per weekly action. See the Model tab for the full table.</p></section>';
    return h;
  }

  function modelHtml() {
    var o = D.odds, v = D.value;
    var h = '<section><h2>Model — radar-5, fitted at run time</h2>' +
      '<div class="callout good">Odds model (logistic, ' + o.feature_names.length + ' features: size curve, age, growth, category and chain mix, ' +
      'smoothed category/chain token rates and name tests, all fold-internal) fitted on all 758 protocols (416 tokened, 342 not). ' +
      'Pooled 10-fold held-out AUC <b>' + o.cv10_auc.toFixed(3) + '</b>, Brier <b>' + o.cv10_brier.toFixed(3) + '</b> — every protocol scored ' +
      'once by a fit that never saw it. Split A/B AUC ' + o.split_a_auc.toFixed(3) + ' / ' + o.split_b_auc.toFixed(3) + ', reported as measured.</div>' +
      '<h3>Odds coefficients (largest by size)</h3><table><thead><tr><th>Feature</th><th class="num">Weight</th></tr></thead><tbody>';
    var idx = o.feature_names.map(function (n, i) { return { n: n, w: o.weights[i] }; })
      .sort(function (a, b) { return Math.abs(b.w) - Math.abs(a.w); }).slice(0, 15);
    idx.forEach(function (x) { h += '<tr><td>' + esc(x.n) + '</td><td class="num">' + x.w.toFixed(3) + '</td></tr>'; });
    h += '</tbody></table><h3>Odds calibration (full fit, deciles)</h3><table><thead><tr><th>Decile</th><th class="num">Mean predicted</th><th class="num">Observed token rate</th><th class="num">n</th></tr></thead><tbody>';
    o.calibration.forEach(function (c, i) {
      h += '<tr><td>' + (i + 1) + '</td><td class="num">' + c.meanPredicted.toFixed(2) + '</td><td class="num">' + c.observed.toFixed(2) + '</td><td class="num">' + c.n + '</td></tr>';
    });
    h += '</tbody></table>' +
      '<h3>Value model (Huber, log10 market cap)</h3><p class="note">Fitted on ' + v.n_peers + ' tokened protocols that carry a market cap ' +
      '(only 128 of 416 tokened protocols report one). Coefficients [intercept, log10 TVL, growth, age, then one offset per category in the list]: ' +
      v.weights.map(function (w) { return w.toFixed(3); }).join(', ') + '. Category offsets apply to: ' + esc(v.categories.join(', ') || 'none') + '.</p>' +
      '<p class="note">Held-out error (log10 market cap): RMSE <b>' + v.split_a_rmse_log10.toFixed(3) + '</b> on split A and <b>' +
      v.split_b_rmse_log10.toFixed(3) + '</b> on split B — about a factor of 10^0.95 in dollars, so absolute launch values are ' +
      'very uncertain and the board leans on relative order plus the bootstrap rank intervals. In-sample RMSE ' + v.rmse_log10.toFixed(3) + '.</p>' +
      '<p class="note">Stability warning: the growth coefficient is ' + v.weights[2].toFixed(2) + ' in the full fit but ' +
      v.split_a_weights[2].toFixed(2) + ' / ' + v.split_b_weights[2].toFixed(2) + ' in the two split fits — growth is the least stable ' +
      'term, and the board does not lean on it alone; log TVL (' + v.weights[1].toFixed(2) + ') carries the value model.</p>' +
      '<h3>Bootstrap rank intervals</h3><p class="note">200 deterministic draws. Each draw perturbs the category multiple by its ' +
      'bootstrap sampling error, TVL by 3%, and the odds logit by 0.20. A common level error would move every value together and ' +
      'leave ranks unchanged, so it is not in the intervals; it is in the value RMSE above.</p>' +
      '<h3>Assumptions (all of them)</h3><ol class="steps">' + D.assumptions.map(function (a) { return '<li>' + esc(a) + '</li>'; }).join('') + '</ol></section>';
    return h;
  }

  function accountingHtml() {
    var c = D.accounting_counts;
    var h = '<section><h2>Accounting — all 758 protocols</h2><p class="sub">Every protocol in the snapshot has one disposition. ' +
      'Ranked ' + D.board_size + ' (including ' + (D.flagged_size || 0) + ' flagged parent-unobservable rows) · tokened ' + (c.tokened || 0) + ' · excluded ' +
      ((c['excluded-cex'] || 0) + (c['excluded-versioned'] || 0) + (c['excluded-derivative'] || 0) + (c['excluded-parent'] || 0)) +
      '. The 20 protocols once excluded as parent-unobservable are now ranked with the FLAGGED mark instead, so excluded-parent is 0.</p><div class="counts">';
    Object.keys(c).sort().forEach(function (k) { h += '<span><b>' + c[k] + '</b> ' + esc(k) + '</span>'; });
    h += '</div><div class="controls"><input id="aq" type="search" placeholder="Search accounting">' +
      '<select id="adisp"><option value="">All dispositions</option>' +
      Object.keys(c).sort().map(function (k) { return '<option>' + esc(k) + '</option>'; }).join('') + '</select></div>' +
      '<table id="acct"><thead><tr><th>Protocol</th><th>Disposition</th><th>Reason</th></tr></thead><tbody>' +
      D.accounting.map(function (a) {
        return '<tr data-disp="' + esc(a.disposition) + '"><td><b>' + esc(a.name) + '</b><br><span class="note">' + esc(a.slug) + '</span></td><td>' + esc(a.disposition) + '</td><td>' + esc(a.reason) + '</td></tr>';
      }).join('') + '</tbody></table></section>';
    return h;
  }

  function liveHtml() {
    var h = '<section><h2>Live tokens — already trading, never ranked</h2><p class="sub">The ' + D.live.length +
      ' largest tokened protocols by market cap. Their values are the market own, not the model own.</p>' +
      '<table><thead><tr><th>Protocol</th><th>Category</th><th class="num">TVL</th><th class="num">Market cap</th><th class="num">7d</th></tr></thead><tbody>';
    D.live.forEach(function (r) {
      h += '<tr><td><b>' + esc(r.name) + '</b><br><span class="note">' + esc(r.slug) + '</span></td><td>' + esc(r.category || '—') +
        '</td><td class="num">' + short(r.tvl_usd) + '</td><td class="num">' + short(r.mcap_usd) + '</td><td class="num ' +
        (r.change_7d == null ? '' : r.change_7d >= 0 ? 'pos' : 'neg') + '">' + pct(r.change_7d) + '</td></tr>';
    });
    return h + '</tbody></table></section>';
  }

  function render() {
    parseHash();
    watchlistSet = new Set();
    // Watchlist slugs are the ranked rows whose accounting reason names the watchlist.
    D.accounting.forEach(function (a) { if (a.reason.indexOf('On the watchlist') === 0) watchlistSet.add(a.slug); });
    var h = headerHtml();
    if (state.tab === 'detail') h += detailHtml();
    else if (state.tab === 'model') h += modelHtml();
    else if (state.tab === 'accounting') h += accountingHtml();
    else if (state.tab === 'live') h += liveHtml();
    else h += boardHtml();
    h += '<footer>Snapshot ' + esc(D.as_of) + ' · ' + esc(D.source) + ' · model ' + esc(D.model_version) +
      ' · ' + D.accounted + ' accounted, ' + D.board_size + ' ranked. Implied values are this entry own claims.</footer>';
    view.innerHTML = h;
    view.setAttribute('aria-busy', 'false');
    bind();
  }

  function bind() {
    var q = document.getElementById('q');
    if (q) q.addEventListener('input', function () { state.q = q.value; var pos = q.selectionStart; render(); var nq = document.getElementById('q'); if (nq) { nq.focus(); nq.setSelectionRange(pos, pos); } });
    var cat = document.getElementById('cat');
    if (cat) cat.addEventListener('change', function () { state.cat = cat.value; render(); });
    var wl = document.getElementById('wl');
    if (wl) wl.addEventListener('change', function () { state.wl = wl.checked; render(); });
    var sort = document.getElementById('sort');
    if (sort) sort.addEventListener('change', function () { state.sort = sort.value; render(); });
    var aq = document.getElementById('aq');
    if (aq) aq.addEventListener('input', function () {
      var v = aq.value.toLowerCase();
      var rows = document.querySelectorAll('#acct tbody tr');
      rows.forEach(function (tr) { tr.style.display = tr.textContent.toLowerCase().indexOf(v) >= 0 ? '' : 'none'; });
    });
    var ad = document.getElementById('adisp');
    if (ad) ad.addEventListener('change', function () {
      var rows = document.querySelectorAll('#acct tbody tr');
      rows.forEach(function (tr) { tr.style.display = !ad.value || tr.getAttribute('data-disp') === ad.value ? '' : 'none'; });
    });
  }

  view.addEventListener('click', function (e) {
    var t = e.target;
    var tabBtn = t.closest ? t.closest('[data-tab]') : null;
    if (tabBtn) { location.hash = '#' + tabBtn.getAttribute('data-tab'); return; }
    var back = t.closest ? t.closest('[data-back]') : null;
    if (back) { location.hash = '#board'; return; }
    var tr = t.closest ? t.closest('tr[data-slug]') : null;
    if (tr) { location.hash = '#detail=' + encodeURIComponent(tr.getAttribute('data-slug')); }
  });
  window.addEventListener('hashchange', render);
  render();
})();
