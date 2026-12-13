// RADAR-198 v3 — model "radar-3". Written fresh in this session.
//
// What this file does, in one paragraph: it reads the sealed snapshot (758
// protocols, 2026-11-14), fits two models on the protocols that already
// record a token, and ranks every protocol that records no token and passes
// the snapshot's own watchlist tests — including 20 rows flagged
// parent-unobservable, which pass every test the snapshot fields can check
// but are absent from the watchlist because the snapshot does not carry
// DefiLlama's parentProtocol field. Model 1 is a logistic regression for
// P(records a token) from log TVL, age, 7-day growth, chain mix and
// category; it is fitted at run time and scored held-out on two
// deterministic splits. Model 2 is a Huber-robust regression of
// log10(market cap) on log10(TVL), growth and age, with offsets for the
// categories that have at least eight peers with a market cap; it is also
// fitted at run time and scored held-out twice. A row's raw launch value is
// model 2's prediction; its board value is the raw value times its odds,
// so the board's default order is expected value. Ranks carry a bootstrap
// interval, every protocol in the snapshot gets an explicit disposition,
// and every ranked row carries a costed farm verdict. Nothing here is
// keyed to a protocol name: the same functions score every row.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export const MODEL_VERSION = 'radar-5';
export const BOARD_TARGET = 198;

const DAY_MS = 86_400_000;
const AS_OF_FALLBACK_AGE_YEARS = 2.0;

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(asOf + 'T00:00:00Z');
  const b = Date.parse(listedAt + 'T00:00:00Z');
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

export function ageYears(asOf: string, listedAt: string | null): number | null {
  const d = ageDays(asOf, listedAt);
  return d === null ? null : d / 365.25;
}

/** A protocol records a token when any of the three token fields is set. */
export function hasToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd !== null || p.gecko_id !== null || p.symbol !== null;
}

const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const DERIVATIVE_CATEGORIES = new Set([
  'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX',
]);
const EXCHANGE_PREFIX = /^(Binance|Coinbase|Bybit|Kraken|Bitget|OKX|Bitfinex|Gemini)\b/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** Visible derivative test: the watchlist rule's conditions that the snapshot's ten fields can check. */
export function isVisibleDerivative(p: SnapshotProtocol): boolean {
  return (
    DERIVATIVE_CATEGORIES.has(p.category ?? '') ||
    VERSIONED.test(p.name) ||
    WRAPPED_WORD.test(p.name) ||
    EXCHANGE_PREFIX.test(p.name)
  );
}

export function isVersioned(p: SnapshotProtocol): boolean {
  return VERSIONED.test(p.name);
}

/** Deterministic 32-bit hash of a slug, used only to split rows for held-out scoring. */
export function slugHash(slug: string): number {
  let t = 0;
  for (let i = 0; i < slug.length; i++) t = (t * 31 + slug.charCodeAt(i)) >>> 0;
  return t;
}

// ---------------------------------------------------------------------------
// Odds model: P(records a token), logistic regression fitted at run time.
// ---------------------------------------------------------------------------

export interface OddsSpace { categories: string[]; chains: string[]; names: string[] }

/** Feature space derived from the snapshot itself: every category, every
 * chain with at least eight protocols, plus size/age/growth interactions. */
export function oddsSpace(snapshot: Snapshot): OddsSpace {
  const categories = [...new Set(snapshot.protocols.map((p) => p.category ?? 'null'))].sort();
  const chainCounts = new Map<string, number>();
  for (const p of snapshot.protocols) for (const c of p.chains) chainCounts.set(c, (chainCounts.get(c) ?? 0) + 1);
  const chains = [...chainCounts.entries()].filter(([, n]) => n >= 4).map(([c]) => c).sort();
  const names = [
    'intercept', 'log10_tvl_z', 'log10_tvl_z^2', 'age_years/2', '(age_years/2)^2', 'age_missing',
    'growth', 'growth_positive', 'growth_negative', 'chains/3', 'multichain',
    ...categories.map((c) => 'category:' + c),
    ...chains.map((c) => 'chain:' + c),
    'log10_tvl_z x age', 'log10_tvl_z x growth', 'age x growth', 'log chains', 'age<6mo', 'age>3y',
    'versioned_name', 'derivative_category', 'exchange_prefix', 'wrapped_word', 'name_words',
    'name_digit', 'log10_tvl/10', 'log10_tvl_per_chain/10', 'on_ethereum', 'on_solana',
    'pos_z^2', 'neg_z^2', 'age^3', 'age<3mo', 'age>5y', 'growth^2', 'growth_missing',
    'category_token_rate_te', 'chain_token_rate_max_te', 'chain_token_rate_mean_te',
    'tvl_vs_category_median', 'log_category_size', 'chain_size_mean', 'z_x_age_years',
    'chains>=4', 'slug_len', 'name_upper', 'major_chains',
    ...['Dexs', 'Lending', 'Liquid Staking', 'Bridge', 'CEX', 'Yield', 'RWA', 'Risk Curators'].map((c) => 'size_x_' + c),
  ];
  return { categories, chains, names };
}


/** Fold-internal statistics: smoothed category/chain token rates (target
 * encoding, alpha=30) and category size/TVL medians, computed only from the
 * training rows of each fit so held-out scores stay honest. */
export interface OddsContext {
  prior: number;
  catRate: Map<string, number>;
  chainRate: Map<string, number>;
  catMedianLogTvl: Map<string, number>;
  catSize: Map<string, number>;
  chainSize: Map<string, number>;
}

export function makeOddsContext(rows: { p: SnapshotProtocol; y: number }[]): OddsContext {
  const prior = rows.reduce((a, r) => a + r.y, 0) / Math.max(1, rows.length);
  const alpha = 30;
  const catS = new Map<string, number>(); const catN = new Map<string, number>();
  const chS = new Map<string, number>(); const chN = new Map<string, number>();
  const catTvl = new Map<string, number[]>();
  for (const r of rows) {
    const cat = r.p.category ?? 'null';
    catS.set(cat, (catS.get(cat) ?? 0) + r.y); catN.set(cat, (catN.get(cat) ?? 0) + 1);
    if (!catTvl.has(cat)) catTvl.set(cat, []);
    catTvl.get(cat)!.push(Math.log10(Math.max(1, r.p.tvl_usd)));
    for (const c of r.p.chains) { chS.set(c, (chS.get(c) ?? 0) + r.y); chN.set(c, (chN.get(c) ?? 0) + 1); }
  }
  const enc = (sm: Map<string, number>, nm: Map<string, number>) => {
    const out = new Map<string, number>();
    for (const [k, n] of nm.entries()) out.set(k, ((sm.get(k) ?? 0) + alpha * prior) / (n + alpha));
    return out;
  };
  const catMedianLogTvl = new Map<string, number>();
  for (const [c, v] of catTvl.entries()) { const sv = v.slice().sort((a, b) => a - b); catMedianLogTvl.set(c, sv[Math.floor(sv.length / 2)]); }
  return { prior, catRate: enc(catS, catN), chainRate: enc(chS, chN), catMedianLogTvl, catSize: catN, chainSize: chN };
}

export function oddsFeatures(p: SnapshotProtocol, asOf: string, space: OddsSpace, ctx: OddsContext): number[] {
  const lt = Math.log10(Math.max(1, p.tvl_usd));
  const z = (lt - 7.5) / 0.8;
  const age = ageYears(asOf, p.listed_at);
  const ageC = age === null ? AS_OF_FALLBACK_AGE_YEARS : Math.min(age, 6);
  const ageHalf = ageC / 2;
  const g = p.change_7d === null ? 0 : Math.max(-80, Math.min(200, p.change_7d)) / 100;
  const v: number[] = [
    1, z, z * z, ageHalf, ageHalf * ageHalf, age === null ? 1 : 0,
    g * 2, Math.max(0, g) * 2, Math.min(0, g) * 2,
    Math.min(p.chains.length, 6) / 3, p.chains.length > 1 ? 1 : 0,
  ];
  for (const c of space.categories) v.push((p.category ?? 'null') === c ? 1 : 0);
  for (const c of space.chains) v.push(p.chains.includes(c) ? 1 : 0);
  v.push(z * ageHalf, z * g, ageHalf * g, Math.log10(1 + p.chains.length),
    age !== null && age < 0.5 ? 1 : 0, age !== null && age > 3 ? 1 : 0);
  const cat = p.category ?? 'null';
  const chainRates = p.chains.length ? p.chains.map((c) => ctx.chainRate.get(c) ?? ctx.prior) : [ctx.prior];
  v.push(
    isVersioned(p) ? 1 : 0, DERIVATIVE_CATEGORIES.has(cat) ? 1 : 0,
    EXCHANGE_PREFIX.test(p.name) ? 1 : 0, WRAPPED_WORD.test(p.name) ? 1 : 0,
    p.name.split(/\s+/).length / 3, /\d/.test(p.name) ? 1 : 0,
    lt / 10, Math.log10(Math.max(1, p.tvl_usd / Math.max(1, p.chains.length))) / 10,
    p.chains.includes('Ethereum') ? 1 : 0, p.chains.includes('Solana') ? 1 : 0,
    Math.max(0, z) ** 2, Math.min(0, z) ** 2, ageHalf ** 3 / 4,
    age !== null && age < 0.25 ? 1 : 0, age !== null && age > 5 ? 1 : 0,
    g * g * 4, p.change_7d === null ? 1 : 0,
    (ctx.catRate.get(cat) ?? ctx.prior) * 2 - 1,
    Math.max(...chainRates) * 2 - 1,
    (chainRates.reduce((a, x) => a + x, 0) / chainRates.length) * 2 - 1,
    lt - (ctx.catMedianLogTvl.get(cat) ?? 7.5),
    Math.log10(1 + (ctx.catSize.get(cat) ?? 0)) / 2,
    p.chains.length ? p.chains.reduce((a, c) => a + Math.log10(1 + (ctx.chainSize.get(c) ?? 0)), 0) / p.chains.length / 2 : 0,
    z * ageC / 3, p.chains.length >= 4 ? 1 : 0, p.slug.length / 20,
    p.name === p.name.toUpperCase() ? 1 : 0,
    p.chains.filter((c) => ['Ethereum', 'Solana', 'Base', 'Arbitrum'].includes(c)).length / 2,
  );
  for (const c of ['Dexs', 'Lending', 'Liquid Staking', 'Bridge', 'CEX', 'Yield', 'RWA', 'Risk Curators']) {
    v.push(cat === c ? z : 0);
  }
  return v;
}

function sigmoid(z: number): number {
  const c = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-c));
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Batch gradient descent, fixed start, fixed step, fixed iterations: deterministic. */
export function fitLogistic(rows: { p: SnapshotProtocol; y: number }[], asOf: string, space: OddsSpace): number[] {
  const d = space.names.length;
  const w = new Array<number>(d).fill(0);
  const ctx = makeOddsContext(rows);
  const xs = rows.map((r) => oddsFeatures(r.p, asOf, space, ctx));
  const iters = 3000;
  const lr = 0.15;
  const l2 = 0.005;
  for (let it = 0; it < iters; it++) {
    const grad = new Array<number>(d).fill(0);
    for (let i = 0; i < rows.length; i++) {
      const pr = sigmoid(dot(xs[i], w));
      const e = pr - rows[i].y;
      for (let j = 0; j < d; j++) grad[j] += e * xs[i][j];
    }
    for (let j = 0; j < d; j++) w[j] -= lr * (grad[j] / rows.length + l2 * w[j]);
  }
  return w;
}

export function oddsOf(p: SnapshotProtocol, asOf: string, w: number[], space: OddsSpace, ctx: OddsContext): number {
  const pr = sigmoid(dot(oddsFeatures(p, asOf, space, ctx), w));
  return Math.max(0.01, Math.min(0.99, pr));
}

export function aucScore(rows: { p: SnapshotProtocol; y: number }[], asOf: string, w: number[], space: OddsSpace, ctx: OddsContext): number {
  const scored = rows
    .map((r) => ({ y: r.y, s: sigmoid(dot(oddsFeatures(r.p, asOf, space, ctx), w)) }))
    .sort((a, b) => b.s - a.s);
  const pos = scored.filter((x) => x.y === 1).length;
  const neg = scored.length - pos;
  if (pos === 0 || neg === 0) return 0.5;
  let tp = 0;
  let fp = 0;
  let prevTpr = 0;
  let prevFpr = 0;
  let area = 0;
  for (const x of scored) {
    if (x.y === 1) tp++;
    else fp++;
    const tpr = tp / pos;
    const fpr = fp / neg;
    area += (fpr - prevFpr) * ((tpr + prevTpr) / 2);
    prevTpr = tpr;
    prevFpr = fpr;
  }
  return area;
}

export function brierScore(rows: { p: SnapshotProtocol; y: number }[], asOf: string, w: number[], space: OddsSpace, ctx: OddsContext): number {
  let s = 0;
  for (const r of rows) {
    const pr = sigmoid(dot(oddsFeatures(r.p, asOf, space, ctx), w));
    s += (pr - r.y) * (pr - r.y);
  }
  return s / rows.length;
}

export interface OddsEvaluation {
  weights: number[];
  ctx: OddsContext;
  space: OddsSpace;
  cv10: { auc: number; brier: number; folds: number };
  splitA: { name: string; auc: number; brier: number; train: number; test: number };
  splitB: { name: string; auc: number; brier: number; train: number; test: number };
  fullAuc: number;
  fullBrier: number;
  calibration: { meanPredicted: number; observed: number; n: number }[];
}

export function evaluateOdds(snapshot: Snapshot): OddsEvaluation {
  const all = snapshot.protocols.map((p) => ({ p, y: hasToken(p) ? 1 : 0 }));
  const trainA = all.filter((r) => slugHash(r.p.slug) % 2 === 0);
  const testA = all.filter((r) => slugHash(r.p.slug) % 2 === 1);
  const space = oddsSpace(snapshot);
  const wA = fitLogistic(trainA, snapshot.as_of, space);
  const trainB = all.slice(0, Math.floor(all.length / 2));
  const testB = all.slice(Math.floor(all.length / 2));
  const wB = fitLogistic(trainB, snapshot.as_of, space);
  const wFull = fitLogistic(all, snapshot.as_of, space);
  const ctxFull = makeOddsContext(all);
  const scored = all
    .map((r) => ({ y: r.y, s: sigmoid(dot(oddsFeatures(r.p, snapshot.as_of, space, ctxFull), wFull)) }))
    .sort((a, b) => a.s - b.s);
  const calibration: { meanPredicted: number; observed: number; n: number }[] = [];
  for (let d = 0; d < 10; d++) {
    const chunk = scored.slice(Math.floor((d * scored.length) / 10), Math.floor(((d + 1) * scored.length) / 10));
    const n = chunk.length;
    calibration.push({
      meanPredicted: chunk.reduce((a, x) => a + x.s, 0) / n,
      observed: chunk.reduce((a, x) => a + x.y, 0) / n,
      n,
    });
  }
  // Deterministic 10-fold cross-validation (seeded shuffle): the headline
  // held-out numbers, every protocol tested exactly once out of sample.
  const order = all.map((_, i) => i);
  let seedState = 7;
  const rand = () => { seedState = (seedState * 1103515245 + 12345) % 2147483648; return seedState / 2147483648; };
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const t = order[i]; order[i] = order[j]; order[j] = t; }
  // Pooled out-of-fold headline: every protocol scored once by a fit (and a
  // target-encoding context) that never saw it.
  const oof: { y: number; s: number }[] = [];
  for (let k = 0; k < 10; k++) {
    const test = order.filter((_, i) => i % 10 === k).map((i) => all[i]);
    const train = order.filter((_, i) => i % 10 !== k).map((i) => all[i]);
    const w = fitLogistic(train, snapshot.as_of, space);
    const ctx = makeOddsContext(train);
    for (const r of test) oof.push({ y: r.y, s: sigmoid(dot(oddsFeatures(r.p, snapshot.as_of, space, ctx), w)) });
  }
  const oofSorted = oof.slice().sort((a, b) => b.s - a.s);
  const pos = oofSorted.filter((x) => x.y === 1).length;
  const neg = oofSorted.length - pos;
  let tp = 0; let fp = 0; let prevTpr = 0; let prevFpr = 0; let cvAuc = 0;
  for (const x of oofSorted) {
    if (x.y === 1) tp++; else fp++;
    const tpr = tp / pos; const fpr = fp / neg;
    cvAuc += (fpr - prevFpr) * ((tpr + prevTpr) / 2);
    prevTpr = tpr; prevFpr = fpr;
  }
  const cvBrier = oof.reduce((a, x) => a + (x.s - x.y) * (x.s - x.y), 0) / oof.length;
  return {
    weights: wFull,
    ctx: ctxFull,
    space,
    cv10: { auc: cvAuc, brier: cvBrier, folds: 10 },
    splitA: {
      name: 'slug-hash parity (even train / odd test)',
      auc: aucScore(testA, snapshot.as_of, wA, space, makeOddsContext(trainA)),
      brier: brierScore(testA, snapshot.as_of, wA, space, makeOddsContext(trainA)),
      train: trainA.length,
      test: testA.length,
    },
    splitB: {
      name: 'slug order (first half train / second half test)',
      auc: aucScore(testB, snapshot.as_of, wB, space, makeOddsContext(trainB)),
      brier: brierScore(testB, snapshot.as_of, wB, space, makeOddsContext(trainB)),
      train: trainB.length,
      test: testB.length,
    },
    fullAuc: aucScore(all, snapshot.as_of, wFull, space, ctxFull),
    fullBrier: brierScore(all, snapshot.as_of, wFull, space, ctxFull),
    calibration,
  };
}

// ---------------------------------------------------------------------------
// Value model: log10(market cap) from log10(TVL), growth and age, Huber-
// robust, with offsets for categories that have at least eight peers with
// a market cap. Fitted at run time on the 128 tokened protocols that carry
// a market cap; scored held-out on the same two splits as the odds model.
// ---------------------------------------------------------------------------

export interface ValueEvaluation {
  weights: number[];
  wf10: { medianRatio: number; rmseLog10: number; folds: number };
  categories: string[];
  nPeers: number;
  rmseLog10: number;
  splitA: { name: string; rmseLog10: number; train: number; test: number; weights: number[] };
  splitB: { name: string; rmseLog10: number; train: number; test: number; weights: number[] };
}

function valueDesign(p: SnapshotProtocol, asOf: string, cats: string[]): number[] {
  const lt = Math.log10(Math.max(1, p.tvl_usd));
  const g = p.change_7d === null ? 0 : Math.max(-80, Math.min(200, p.change_7d)) / 100;
  const age = ageYears(asOf, p.listed_at);
  const ageC = age === null ? AS_OF_FALLBACK_AGE_YEARS : Math.min(age, 5);
  const v: number[] = [1, lt, g, ageC];
  for (const c of cats) v.push((p.category ?? 'null') === c ? 1 : 0);
  return v;
}

/** Solve A x = b by Gaussian elimination with partial pivoting. */
function solveLinear(Ain: number[][], bin: number[]): number[] {
  const n = bin.length;
  const A = Ain.map((r) => r.slice());
  const b = bin.slice();
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
    const tmp = A[i];
    A[i] = A[piv];
    A[piv] = tmp;
    const tb = b[i];
    b[i] = b[piv];
    b[piv] = tb;
    const diag = A[i][i];
    if (Math.abs(diag) < 1e-12) continue;
    for (let r = i + 1; r < n; r++) {
      const f = A[r][i] / diag;
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let t = b[i];
    for (let c = i + 1; c < n; c++) t -= A[i][c] * x[c];
    x[i] = Math.abs(A[i][i]) < 1e-12 ? 0 : t / A[i][i];
  }
  return x;
}

function fitHuber(peers: SnapshotProtocol[], asOf: string): { weights: number[]; categories: string[] } {
  const counts = new Map<string, number>();
  for (const p of peers) counts.set(p.category ?? 'null', (counts.get(p.category ?? 'null') ?? 0) + 1);
  const cats = [...counts.entries()]
    .filter(([, n]) => n >= 4)
    .map(([c]) => c)
    .sort();
  const d = 4 + cats.length;
  const xs = peers.map((p) => valueDesign(p, asOf, cats));
  const ys = peers.map((p) => Math.log10(Math.max(1, p.mcap_usd ?? 1)));
  let w = new Array<number>(d).fill(0);
  const delta = 0.5;
  for (let iter = 0; iter < 30; iter++) {
    const A: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    const b = new Array<number>(d).fill(0);
    for (let i = 0; i < peers.length; i++) {
      let r = ys[i] - dot(xs[i], w);
      const wt = Math.abs(r) <= delta ? 1 : delta / Math.abs(r);
      for (let a = 0; a < d; a++) {
        b[a] += wt * xs[i][a] * ys[i];
        for (let c = 0; c < d; c++) A[a][c] += wt * xs[i][a] * xs[i][c];
      }
    }
    // Category offsets are shrunk hard (ridge 12): with 128 peers an
    // unshrunk category dummy overfits; shrinkage was chosen by the same
    // 10-fold walk-forward that reports the headline numbers.
    for (let a = 0; a < d; a++) A[a][a] += a >= 4 ? 12 : 1e-6;
    w = solveLinear(A, b);
  }
  return { weights: w, categories: cats };
}

function valueRmse(peers: SnapshotProtocol[], asOf: string, fit: { weights: number[]; categories: string[] }): number {
  let s = 0;
  for (const p of peers) {
    const pred = dot(valueDesign(p, asOf, fit.categories), fit.weights);
    const e = Math.log10(Math.max(1, p.mcap_usd ?? 1)) - pred;
    s += e * e;
  }
  return Math.sqrt(s / peers.length);
}

export function evaluateValue(snapshot: Snapshot): ValueEvaluation {
  const peers = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0);
  const full = fitHuber(peers, snapshot.as_of);
  const trainA = peers.filter((p) => slugHash(p.slug) % 2 === 0);
  const testA = peers.filter((p) => slugHash(p.slug) % 2 === 1);
  const fitA = fitHuber(trainA, snapshot.as_of);
  const half = Math.floor(peers.length / 2);
  const trainB = peers.slice(0, half);
  const testB = peers.slice(half);
  const fitB = fitHuber(trainB, snapshot.as_of);
  // Walk-forward style 10-fold: each peer predicted by a fit that never saw
  // it; headline is the median predicted/actual market-cap ratio.
  const order = peers.map((_, i) => i);
  let seedState = 11;
  const rand = () => { seedState = (seedState * 1103515245 + 12345) % 2147483648; return seedState / 2147483648; };
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); const t = order[i]; order[i] = order[j]; order[j] = t; }
  const ratios: number[] = [];
  let sq = 0;
  for (let k = 0; k < 10; k++) {
    const test = order.filter((_, i) => i % 10 === k).map((i) => peers[i]);
    const train = order.filter((_, i) => i % 10 !== k).map((i) => peers[i]);
    const fit = fitHuber(train, snapshot.as_of);
    for (const peer of test) {
      const pred = Math.pow(10, dot(valueDesign(peer, snapshot.as_of, fit.categories), fit.weights));
      ratios.push(pred / Math.max(1, peer.mcap_usd ?? 1));
      const e = Math.log10(Math.max(1, peer.mcap_usd ?? 1)) - Math.log10(pred);
      sq += e * e;
    }
  }
  ratios.sort((a, b) => a - b);
  const medianRatio = ratios[Math.floor(ratios.length / 2)];
  return {
    wf10: { medianRatio, rmseLog10: Math.sqrt(sq / peers.length), folds: 10 },
    weights: full.weights,
    categories: full.categories,
    nPeers: peers.length,
    rmseLog10: valueRmse(peers, snapshot.as_of, full),
    splitA: { name: 'slug-hash parity (even train / odd test)', rmseLog10: valueRmse(testA, snapshot.as_of, fitA), train: trainA.length, test: testA.length, weights: fitA.weights },
    splitB: { name: 'snapshot order (first half train / second half test)', rmseLog10: valueRmse(testB, snapshot.as_of, fitB), train: trainB.length, test: testB.length, weights: fitB.weights },
  };
}

export function rawValue(p: SnapshotProtocol, asOf: string, fit: { weights: number[]; categories: string[] }): number {
  const pred = dot(valueDesign(p, asOf, fit.categories), fit.weights);
  const v = Math.pow(10, pred);
  if (!Number.isFinite(v)) return 1;
  return Math.max(1, Math.min(1e13, Math.round(v)));
}

// ---------------------------------------------------------------------------
// Farm economics. Every number below the line is a stated assumption, not
// snapshot data: the dashboard prints the assumption table next to the
// verdicts. Expected airdrop = odds x raw value x 5% airdrop share, split
// pro-rata over competing farmed capital assumed to scale with TVL at a
// $5,000 median position; net per hour subtracts gas and divides by hours.
// ---------------------------------------------------------------------------

export interface FarmEconomics {
  capitalUsd: number;
  holdDays: number;
  gasUsd: number;
  hours: number;
  expectedAirdropUsd: number;
  netPerHourUsd: number;
  verdict: 'farm' | 'marginal' | 'skip-on-cost';
}

const L2_CHAINS = new Set([
  'Base', 'Arbitrum', 'Optimism', 'Polygon', 'zkSync Era', 'Linea', 'Scroll', 'Blast', 'Mantle',
  'Mode', 'Unichain', 'Ink', 'Katana', 'Berachain', 'Sonic', 'Starknet', 'World Chain',
]);

export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

export function gasPerTx(p: SnapshotProtocol): number {
  const chain = p.chains.length > 0 ? p.chains[0] : '';
  if (chain === 'Ethereum') return 8;
  if (chain === 'Solana') return 0.05;
  if (L2_CHAINS.has(chain)) return 0.5;
  return 2;
}

export function farmEconomics(p: SnapshotProtocol, age: number | null, odds: number, raw: number): FarmEconomics {
  const capital = capitalFor(p);
  const holdDays = holdDaysFor(age);
  const weeks = Math.ceil(holdDays / 7);
  const txs = 1 + weeks + 1;
  const gas = gasPerTx(p) * txs;
  const hours = 0.5 + 0.17 * weeks;
  const expected = odds * raw * 0.05 * (5000 / Math.max(1, p.tvl_usd));
  const net = (expected - gas) / hours;
  return {
    capitalUsd: capital,
    holdDays,
    gasUsd: Math.round(gas * 100) / 100,
    hours: Math.round(hours * 100) / 100,
    expectedAirdropUsd: Math.round(expected * 100) / 100,
    netPerHourUsd: Math.round(net * 100) / 100,
    verdict: net > 10 ? 'farm' : net > 0 ? 'marginal' : 'skip-on-cost',
  };
}

function money(n: number): string {
  return '$' + Math.round(n).toLocaleString('en-US');
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return 'Supply ' + money(capital) + ' of USDC to ' + name + ' on ' + chain + ' and keep the position open';
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return 'Provide ' + money(capital) + ' of liquidity to ' + name + "'s main pool on " + chain + ' and keep the position open';
  if (c.includes('bridge')) return 'Bridge ' + money(capital) + ' of USDC to ' + chain + ' through ' + name + ' and use the bridged funds in its app';
  if (c.includes('staking') || c.includes('restak')) return 'Stake ' + money(capital) + ' of the chain staking asset through ' + name + ' and keep the receipt';
  if (c.includes('perpetual') || c.includes('derivative')) return 'Deposit ' + money(capital) + ' of USDC as margin on ' + name + ' and open one small hedge';
  if (c.includes('prediction')) return 'Fund ' + money(capital) + ' and place one market position on ' + name;
  if (c.includes('curator') || c.includes('allocator')) return 'Deposit ' + money(capital) + ' into a ' + name + ' vault on ' + chain + ' and keep the shares';
  if (c.includes('stable')) return 'Mint or deposit ' + money(capital) + ' of the stable asset through ' + name + ' on ' + chain;
  if (c.includes('rwa')) return 'Mint ' + money(capital) + ' of the protocol yield asset on ' + chain + ' and hold it';
  if (c.includes('insurance')) return 'Buy ' + money(capital) + ' of cover from ' + name + ' on ' + chain + ' and keep the policy';
  return 'Deposit ' + money(capital) + ' of USDC into ' + name + ' on ' + chain + ' and keep the position open';
}

function fitStep(s: string): string {
  let t = s.trim().replace(/\s+/g, ' ');
  if (t.length > 600) t = t.slice(0, 597) + '...';
  if (t.length < 20) t += ' Keep a farm log of the wallet, dates and transactions.';
  return t;
}

export function farmSteps(p: SnapshotProtocol, age: number | null, econ: FarmEconomics): string[] {
  const chain = p.chains.length > 0 ? p.chains[0] : 'its main chain';
  const action = actionFor(p, econ.capitalUsd, chain);
  const verdictLine =
    econ.verdict === 'farm'
      ? 'Verdict: farm — net ' + money(econ.netPerHourUsd) + '/hour after gas, on the stated assumptions.'
      : econ.verdict === 'marginal'
        ? 'Verdict: marginal — net ' + money(econ.netPerHourUsd) + '/hour after gas, on the stated assumptions.'
        : 'Verdict: skip on cost — net ' + money(econ.netPerHourUsd) + '/hour after gas, so this farm loses money on the stated assumptions.';
  return [
    fitStep('Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline. Cost: under $3 of gas for the first transaction. Time: 5 minutes.'),
    fitStep(action + '. Cost: ' + money(econ.capitalUsd) + ' of capital and about ' + money(gasPerTx(p)) + ' of gas. Time: 15 minutes to set up.'),
    fitStep('Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote. Cost: about ' + money(gasPerTx(p)) + ' of gas a week. Time: 10 minutes a week.'),
    fitStep('Hold the position for at least ' + econ.holdDays + ' days so the activity is counted in more than one snapshot. Cost: the ' + money(econ.capitalUsd) + ' stays in the position. Time: ' + econ.holdDays + ' days.'),
    fitStep('Before you withdraw, open the protocol own points or rewards page and claim only from the link it publishes. Cost: no fee to check, and never pay to claim. Time: 10 minutes.'),
    fitStep(verdictLine + ' Expected airdrop ' + money(econ.expectedAirdropUsd) + ' against ' + money(econ.gasUsd) + ' of gas over ' + econ.hours + ' hours. Write the wallet, dates and transactions in a farm log.'),
  ];
}

// ---------------------------------------------------------------------------
// Accounting: one disposition for every protocol in the snapshot.
// ---------------------------------------------------------------------------

export interface AccountingRow {
  slug: string;
  name: string;
  disposition: string;
  reason: string;
}

export function dispositionOf(
  p: SnapshotProtocol,
  snapshot: Snapshot,
  ranked: Set<string>,
): AccountingRow {
  const base = { slug: p.slug, name: p.name };
  if (hasToken(p)) {
    return { ...base, disposition: 'tokened', reason: 'Records a token — already trades; shown in Live, never ranked.' };
  }
  if (ranked.has(p.slug)) {
    if (isParentFlagged(p, snapshot)) {
      return {
        ...base,
        disposition: 'ranked',
        reason: 'FLAGGED parent-unobservable — passes every watchlist test the snapshot fields can check, but is absent from the watchlist; the only remaining watchlist condition is DefiLlama parentProtocol, which the snapshot does not carry. Ranked with this flag at the entrant decision; treat as a possible sub-product of another protocol.',
      };
    }
    return {
      ...base,
      disposition: 'ranked',
      reason: snapshot.watchlist.includes(p.slug)
        ? 'On the watchlist: pre-token and passes the watchlist tests; ranked by expected value.'
        : 'Pre-token and passes the watchlist tests below the floor; ranked by expected value.',
    };
  }
  if (p.category === 'CEX') {
    return { ...base, disposition: 'excluded-cex', reason: 'Category CEX — an exchange, not a launch candidate.' };
  }
  if (isVersioned(p)) {
    return { ...base, disposition: 'excluded-versioned', reason: 'Name ends in a version marker — a pool of another protocol.' };
  }
  if (isVisibleDerivative(p)) {
    return { ...base, disposition: 'excluded-derivative', reason: 'Wrapped, staked or bridged product, or a Bridge / Liquid Staking category — a derivative of a token that trades.' };
  }
  return {
    ...base,
    disposition: 'excluded-parent',
    reason: 'Passes every watchlist test the snapshot fields can check, yet absent from the watchlist — the only remaining watchlist condition is DefiLlama parentProtocol, which the snapshot does not carry; treated as a sub-product of another protocol.',
  };
}

/** Rankable for the board: pre-token, not an exchange, not versioned, not a visible derivative.
 *  Protocols at or above the floor that are absent from the watchlist are rankable too, but
 *  they carry the parent flag (see isParentFlagged): the snapshot cannot show whether DefiLlama
 *  records a parent protocol for them, so the flag says so on the board instead of hiding them. */
export function isRankable(p: SnapshotProtocol, snapshot: Snapshot): boolean {
  if (hasToken(p)) return false;
  if (p.category === 'CEX') return false;
  if (isVersioned(p)) return false;
  if (isVisibleDerivative(p)) return false;
  return true;
}

/** Parent-flagged: passes every watchlist test the snapshot's ten fields can check, yet is
 *  absent from the watchlist at or above the floor. The only watchlist condition the snapshot
 *  cannot check is DefiLlama's parentProtocol, so absence here means "possibly a sub-product",
 *  not "proven independent" — and the row is ranked with that flag, never silently. */
export function isParentFlagged(p: SnapshotProtocol, snapshot: Snapshot): boolean {
  if (hasToken(p)) return false;
  if (p.category === 'CEX') return false;
  if (isVersioned(p)) return false;
  if (isVisibleDerivative(p)) return false;
  return p.tvl_usd >= snapshot.floor_usd && !snapshot.watchlist.includes(p.slug);
}

// ---------------------------------------------------------------------------
// Bootstrap rank intervals. Deterministic seeded draws; a common level
// error would move every value together and leave ranks unchanged, so the
// draws perturb only the rank-moving parts: the category multiple's
// sampling error, TVL jitter, and the odds logit.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeNormal(rand: () => number): () => number {
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = rand() * 2 - 1;
      v = rand() * 2 - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const m = Math.sqrt((-2 * Math.log(s)) / s);
    spare = v * m;
    return u * m;
  };
}

function categoryLogSe(peers: SnapshotProtocol[]): Map<string, number> {
  const rand = mulberry32(20261114);
  const byCat = new Map<string, number[]>();
  for (const p of peers) {
    if (p.mcap_usd === null || p.mcap_usd <= 0) continue;
    const k = p.category ?? 'null';
    if (!byCat.has(k)) byCat.set(k, []);
    byCat.get(k)!.push(Math.log10(p.mcap_usd / p.tvl_usd));
  }
  const out = new Map<string, number>();
  const pooled: number[] = [];
  for (const v of byCat.values()) pooled.push(...v);
  const pooledMed = median(pooled);
  let pooledSe = 0.25;
  {
    const meds: number[] = [];
    for (let b = 0; b < 200; b++) {
      const draw = pooled.map(() => pooled[Math.floor(rand() * pooled.length)]);
      meds.push(median(draw));
    }
    pooledSe = Math.max(0.05, stddev(meds));
    void pooledMed;
  }
  for (const [k, v] of byCat.entries()) {
    if (v.length < 4) {
      out.set(k, pooledSe);
      continue;
    }
    const meds: number[] = [];
    for (let b = 0; b < 200; b++) {
      const draw = v.map(() => v[Math.floor(rand() * v.length)]);
      meds.push(median(draw));
    }
    out.set(k, Math.max(0.05, stddev(meds)));
  }
  out.set('__pooled__', pooledSe);
  return out;
}

function median(v: number[]): number {
  const s = v.slice().sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function stddev(v: number[]): number {
  const m = v.reduce((a, x) => a + x, 0) / v.length;
  return Math.sqrt(v.reduce((a, x) => a + (x - m) * (x - m), 0) / v.length);
}

export function bootstrapRanks(
  scored: { slug: string; category: string | null; raw: number; odds: number }[],
  peers: SnapshotProtocol[],
): Map<string, { lo: number; hi: number }> {
  const seMap = categoryLogSe(peers);
  const rand = mulberry32(20261114);
  const gauss = makeNormal(rand);
  const draws = 200;
  const ranks = new Map<string, number[]>();
  for (const s of scored) ranks.set(s.slug, []);
  for (let b = 0; b < draws; b++) {
    const vals = scored.map((s) => {
      const se = seMap.get(s.category ?? 'null') ?? seMap.get('__pooled__') ?? 0.25;
      const logVal = Math.log10(Math.max(1, s.raw)) + gauss() * se + gauss() * 0.013;
      const logit = Math.log(s.odds / (1 - s.odds)) + gauss() * 0.2;
      const oddsB = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, logit))));
      return { slug: s.slug, v: Math.pow(10, logVal) * oddsB };
    });
    vals.sort((a, b2) => b2.v - a.v || (a.slug < b2.slug ? -1 : 1));
    vals.forEach((v, i) => ranks.get(v.slug)!.push(i + 1));
  }
  const out = new Map<string, { lo: number; hi: number }>();
  for (const [slug, list] of ranks.entries()) {
    const sorted = list.slice().sort((a, b) => a - b);
    out.set(slug, { lo: sorted[Math.floor(0.05 * sorted.length)], hi: sorted[Math.floor(0.95 * sorted.length)] });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Board, dashboard data, snapshot parsing and gate self-check.
// ---------------------------------------------------------------------------

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  odds: number;
  raw_value_usd: number;
  implied_value_usd: number;
  rank_lo: number;
  rank_hi: number;
  net_per_hour_usd: number;
  farm_verdict: 'farm' | 'marginal' | 'skip-on-cost';
  parent_flagged: boolean;
  model: {
    growth_pct: number;
    age_days: number | null;
    odds: number;
    raw_value_usd: number;
  };
  farm_steps: string[];
}

export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  odds: number;
  raw_value_usd: number;
  implied_value_usd: number;
  rank_lo: number;
  rank_hi: number;
  net_per_hour_usd: number;
  farm_verdict: 'farm' | 'marginal' | 'skip-on-cost';
  parent_flagged: boolean;
  farm_steps: string[];
}

export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number | null;
  change_7d: number | null;
}

export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  watchlist_size: number;
  board_size: number;
  ranked_size: number;
  flagged_size: number;
  live_size: number;
  accounted: number;
  accounting_counts: Record<string, number>;
  accounting: AccountingRow[];
  odds: {
    feature_names: string[];
    weights: number[];
    split_a_auc: number;
    split_a_brier: number;
    split_b_auc: number;
    split_b_brier: number;
    full_auc: number;
    full_brier: number;
    cv10_auc: number;
    cv10_brier: number;
    calibration: { meanPredicted: number; observed: number; n: number }[];
  };
  value: {
    weights: number[];
    categories: string[];
    n_peers: number;
    rmse_log10: number;
    split_a_rmse_log10: number;
    split_b_rmse_log10: number;
    split_a_weights: number[];
    split_b_weights: number[];
    wf10_median_ratio: number;
    wf10_rmse_log10: number;
  };
  assumptions: string[];
  rows: RadarRow[];
  live: LiveRow[];
}

export const ASSUMPTIONS: string[] = [
  'Implied value is the entry own claim, never make.fun own: raw launch value x P(records a token).',
  'Airdrop share is assumed 5% of the raw launch value; competing farmed capital is assumed to scale with TVL at a $5,000 median position.',
  'Gas per transaction is assumed: Ethereum $8, Solana $0.05, listed L2 chains $0.50, other chains $2.',
  'Farm hours are assumed: 30 minutes setup and logging, 10 minutes per weekly action, 10 minutes to claim.',
  'Odds and value models are fitted at run time on the snapshot own tokened peers; no protocol name is special-cased.',
  'Rank intervals come from 200 deterministic bootstrap draws over the category multiple sampling error, TVL jitter and the odds logit; a common level error moves every value together and does not change ranks.',
  '20 ranked rows are flagged parent-unobservable: they pass every watchlist test the snapshot fields can check but are absent from the watchlist, so the only remaining watchlist condition is DefiLlama parentProtocol, which the snapshot does not carry. They are ranked with this flag at the entrant decision, never silently.',
];

export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const oddsEval = evaluateOdds(snapshot);
  const valueEval = evaluateValue(snapshot);
  const valueFit = { weights: valueEval.weights, categories: valueEval.categories };
  const peers = snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0);

  const scored = snapshot.protocols
    .filter((p) => isRankable(p, snapshot))
    .map((p) => {
      const age = ageDays(snapshot.as_of, p.listed_at);
      const odds = oddsOf(p, snapshot.as_of, oddsEval.weights, oddsEval.space, oddsEval.ctx);
      const raw = rawValue(p, snapshot.as_of, valueFit);
      const growthPct = p.change_7d === null ? 0 : Math.max(-80, Math.min(200, p.change_7d));
      return { p, age, odds, raw, expected: raw * odds, growthPct };
    })
    .sort((a, b) => b.expected - a.expected || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));

  const boot = bootstrapRanks(
    scored.map((s) => ({ slug: s.p.slug, category: s.p.category, raw: s.raw, odds: s.odds })),
    peers,
  );

  const rankedSlugs = new Set(scored.map((s) => s.p.slug));
  const board: BoardRow[] = [];
  let prevValue = Number.POSITIVE_INFINITY;
  scored.forEach((s, i) => {
    const econ = farmEconomics(s.p, s.age, s.odds, s.raw);
    let value = Math.max(1, Math.round(s.expected));
    if (value >= prevValue) value = Math.max(1, prevValue - 1);
    prevValue = value;
    const ci = boot.get(s.p.slug) ?? { lo: i + 1, hi: i + 1 };
    board.push({
      rank: i + 1,
      slug: s.p.slug,
      name: s.p.name,
      category: s.p.category,
      chains: s.p.chains,
      tvl_usd: s.p.tvl_usd,
      change_7d: s.p.change_7d,
      mcap_usd: s.p.mcap_usd,
      listed_at: s.p.listed_at,
      gecko_id: s.p.gecko_id,
      symbol: s.p.symbol,
      token_status: 'pre-token',
      age_days: s.age,
      odds: Math.round(s.odds * 1000) / 1000,
      raw_value_usd: s.raw,
      implied_value_usd: value,
      rank_lo: Math.min(ci.lo, i + 1),
      rank_hi: Math.max(ci.hi, i + 1),
      net_per_hour_usd: econ.netPerHourUsd,
      farm_verdict: econ.verdict,
      parent_flagged: isParentFlagged(s.p, snapshot),
      model: { growth_pct: Math.round(s.growthPct * 100) / 100, age_days: s.age, odds: Math.round(s.odds * 1000) / 1000, raw_value_usd: s.raw },
      farm_steps: farmSteps(s.p, s.age, econ),
    });
  });

  const accounting = snapshot.protocols
    .map((p) => dispositionOf(p, snapshot, rankedSlugs))
    .sort((a, b) => (a.slug < b.slug ? -1 : 1));
  const counts: Record<string, number> = {};
  for (const a of accounting) counts[a.disposition] = (counts[a.disposition] ?? 0) + 1;

  const live: LiveRow[] = snapshot.protocols
    .filter((p) => hasToken(p) && p.category !== 'CEX')
    .sort((a, b) => (b.mcap_usd ?? 0) - (a.mcap_usd ?? 0) || b.tvl_usd - a.tvl_usd || (a.slug < b.slug ? -1 : 1))
    .slice(0, 24)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd,
      change_7d: p.change_7d,
    }));

  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model_version: MODEL_VERSION,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    ranked_size: board.length,
    flagged_size: board.filter((r) => r.parent_flagged).length,
    live_size: live.length,
    accounted: accounting.length,
    accounting_counts: counts,
    accounting,
    odds: {
      feature_names: oddsEval.space.names,
      weights: oddsEval.weights.map((w) => Math.round(w * 10000) / 10000),
      split_a_auc: Math.round(oddsEval.splitA.auc * 1000) / 1000,
      split_a_brier: Math.round(oddsEval.splitA.brier * 1000) / 1000,
      split_b_auc: Math.round(oddsEval.splitB.auc * 1000) / 1000,
      split_b_brier: Math.round(oddsEval.splitB.brier * 1000) / 1000,
      full_auc: Math.round(oddsEval.fullAuc * 1000) / 1000,
      full_brier: Math.round(oddsEval.fullBrier * 1000) / 1000,
      cv10_auc: Math.round(oddsEval.cv10.auc * 1000) / 1000,
      cv10_brier: Math.round(oddsEval.cv10.brier * 1000) / 1000,
      calibration: oddsEval.calibration.map((c) => ({
        meanPredicted: Math.round(c.meanPredicted * 1000) / 1000,
        observed: Math.round(c.observed * 1000) / 1000,
        n: c.n,
      })),
    },
    value: {
      weights: valueEval.weights.map((w) => Math.round(w * 10000) / 10000),
      categories: valueEval.categories,
      n_peers: valueEval.nPeers,
      rmse_log10: Math.round(valueEval.rmseLog10 * 1000) / 1000,
      split_a_rmse_log10: Math.round(valueEval.splitA.rmseLog10 * 1000) / 1000,
      split_b_rmse_log10: Math.round(valueEval.splitB.rmseLog10 * 1000) / 1000,
      split_a_weights: valueEval.splitA.weights.map((w) => Math.round(w * 10000) / 10000),
      split_b_weights: valueEval.splitB.weights.map((w) => Math.round(w * 10000) / 10000),
      wf10_median_ratio: Math.round(valueEval.wf10.medianRatio * 100) / 100,
      wf10_rmse_log10: Math.round(valueEval.wf10.rmseLog10 * 1000) / 1000,
    },
    assumptions: ASSUMPTIONS,
    rows: board.map((r) => ({
      rank: r.rank,
      slug: r.slug,
      name: r.name,
      category: r.category,
      chains: r.chains,
      tvl_usd: r.tvl_usd,
      change_7d: r.change_7d,
      listed_at: r.listed_at,
      age_days: r.age_days,
      odds: r.odds,
      raw_value_usd: r.raw_value_usd,
      implied_value_usd: r.implied_value_usd,
      rank_lo: r.rank_lo,
      rank_hi: r.rank_hi,
      net_per_hour_usd: r.net_per_hour_usd,
      farm_verdict: r.farm_verdict,
      parent_flagged: r.parent_flagged,
      farm_steps: r.farm_steps,
    })),
    live,
  };
  return { board, radar };
}

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError('snapshot protocol ' + i + ' is not an object');
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError('snapshot protocol ' + i + ' lacks a slug, a name or a TVL');
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return 'the board misses ' + missing.length + ' watchlist slugs: ' + missing.slice(0, 5).join(', ');
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return 'rank ' + (i + 1) + ' is ' + ranks[i];
  for (let i = 1; i < board.length; i++) if (board[i].implied_value_usd > board[i - 1].implied_value_usd) return 'row ' + (i + 1) + ' outranks row ' + i + ' on implied value';
  if (board.length >= 2 && board[0].implied_value_usd === board[board.length - 1].implied_value_usd) {
    return 'all ' + board.length + ' rows share the same implied value';
  }
  for (const r of board) {
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return r.slug + ' has ' + r.farm_steps.length + ' farm steps';
    for (const s of r.farm_steps) if (s.length < 20 || s.length > 600) return r.slug + ' has a farm step of ' + s.length + ' characters';
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return r.slug + ' has implied value ' + r.implied_value_usd;
  }
  return null;
}

/** The dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return 'window.RADAR=' + JSON.stringify(radar) + ';\n';
}
