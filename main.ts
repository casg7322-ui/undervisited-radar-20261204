// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot per input file ({"snapshot_date", "games": [...]}) and writes
// {"ranked": [ids]}: at most 10 eligible games (visits < 25000) likeliest to reach
// 100,000 visits within 30 days, likeliest first. An empty list means "no breakout
// expected this week".
//
// Method (fitted on the 12 public practice snapshots, which carry every game's
// 30-day outcome; validated leave-one-snapshot-out):
//   - Features per game: level (last-3 / median-5 daily visits), OLS and Theil-Sen
//     log-growth slopes (whole window and recent), acceleration, fit quality,
//     spike shape (a flat history with a jump in the last 3 days never breaks out
//     in the practice data), staying power (favorites share, session length),
//     launch age, and geometric 30-day projections of visits vs the amount still
//     needed to reach 100,000.
//   - Week context: the platform drift (median log ratio of the last 7 days to the
//     previous 7 among established games) and a count of strong steady growers.
//     Together they separate viral / normal / quiet / no-breakout weeks.
//   - Score: a rank blend of a logistic breakout model, two ridge regressions on
//     realized 30-day visits (log visits and log margin over the need), and a
//     small gradient-boosted tree ensemble. A second, unweighted logistic model
//     gives calibrated breakout probabilities used only for list length.
//   - List policy: viral weeks list 10 (the score denominator is already capped
//     at 10 when 11+ games break out, so extra picks are free); quiet weeks list
//     2 plus a third only when its probability clears 0.30; normal weeks list 3
//     plus more while probability clears 0.18, up to 6; a week whose drift and
//     grower count look like the no-breakout practice weeks gets an empty list.
//
// Deterministic, no network, Node builtins only. Writes only under the output dir.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- small numeric helpers ----------

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function sum(arr) {
  let s = 0;
  for (const v of arr) s += v;
  return s;
}

function median(arr) {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function pstdev(arr) {
  const n = arr.length;
  const mean = sum(arr) / n;
  let acc = 0;
  for (const v of arr) acc += (v - mean) * (v - mean);
  return Math.sqrt(acc / n);
}

// OLS slope of ys against 0..n-1 (0 when fewer than 3 points).
function olsSlope(ys) {
  const n = ys.length;
  if (n < 3) return 0;
  const mx = (n - 1) / 2;
  const my = sum(ys) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function olsR2(ys) {
  const n = ys.length;
  if (n < 4) return 0;
  const mx = (n - 1) / 2;
  const my = sum(ys) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  if (den === 0) return 0;
  const b = num / den;
  const a = my - b * mx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    ssTot += (ys[i] - my) * (ys[i] - my);
    const r = ys[i] - (a + b * i);
    ssRes += r * r;
  }
  return ssTot <= 0 ? 0 : clamp(1 - ssRes / ssTot, 0, 1);
}

// Theil-Sen slope: median pairwise slope. Robust to a one-day spike.
function theilSen(ys) {
  const n = ys.length;
  if (n < 3) return 0;
  const slopes = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      slopes.push((ys[j] - ys[i]) / (j - i));
    }
  }
  return median(slopes);
}

// Daily counts with pre-release leading zeros removed.
function activeDays(d) {
  let i = 0;
  while (i < d.length && d[i] === 0) i++;
  return d.slice(i);
}

function tail(arr, k) {
  return arr.slice(Math.max(0, arr.length - k));
}

// Geometric 30-day projection: level grown at rate g for 30 days.
function proj30(g, level, cap) {
  const r = clamp(g, -0.08, cap);
  if (Math.abs(r) < 1e-9) return level * 30;
  return (level * (1 + r) * (Math.pow(1 + r, 30) - 1)) / r;
}

// ---------- week context ----------

// Median log ratio of second-half to first-half daily visits among established
// games (visits >= 25000); falls back to all games with enough history.
function weekDrift(games) {
  const est = [];
  const all = [];
  for (const g of games) {
    const d = g.daily;
    const n = d.length;
    const h = Math.floor(n / 2);
    if (h < 2) continue;
    const prev = sum(d.slice(0, n - h));
    const last = sum(d.slice(n - h));
    if (prev > 100) {
      const v = Math.log((last + 1) / (prev + 1));
      all.push(v);
      if (g.visits >= 25000) est.push(v);
    }
  }
  return est.length > 0 ? median(est) : median(all);
}

// ---------- per-game core quantities (week-independent) ----------

function gameCore(g) {
  const a = activeDays(g.daily);
  const na = a.length;
  const v = g.visits;
  const favR = g.favorites / Math.max(v, 1);
  const sess = g.sess;
  const age = g.age;
  const last = na > 0 ? a[na - 1] : 0;
  const L3 = na > 0 ? sum(tail(a, 3)) / Math.min(3, na) : 0;
  const sumA = sum(a);
  const ly = a.map((x) => Math.log1p(x));

  const slopeAll = olsSlope(ly);
  const slopeR = na >= 3 ? olsSlope(tail(ly, 6)) : 0;
  const slopeE = na >= 6 ? olsSlope(ly.slice(0, Math.max(3, Math.floor(na / 2)))) : slopeAll;
  const r2 = olsR2(ly);

  let r73 = 0;
  if (na >= 14) {
    r73 = Math.log((sum(tail(a, 7)) + 1) / (sum(a.slice(na - 14, na - 7)) + 1));
  } else if (na >= 5) {
    const h = Math.floor(na / 2);
    r73 = Math.log((sum(a.slice(na - h)) + 1) / (sum(a.slice(0, na - h)) + 1));
  }

  let accel = 0;
  if (na >= 7) {
    accel = Math.log((sum(tail(a, 3)) / 3 + 1) / (sum(a.slice(na - 7, na - 3)) / 4 + 1));
  } else if (na >= 4) {
    accel = Math.log((last + 1) / (sum(a.slice(0, na - 1)) / (na - 1) + 1));
  }

  let upShare = 0.5;
  if (na >= 3) {
    let up = 0;
    for (let i = 1; i < na; i++) if (a[i] >= a[i - 1]) up++;
    upShare = up / (na - 1);
  }

  const diffs = [];
  for (let i = 1; i < na; i++) diffs.push(ly[i] - ly[i - 1]);
  const cvDiff = diffs.length >= 3 ? pstdev(diffs) : 0.3;

  let maxA = 0;
  let argmax = 0;
  for (let i = 0; i < na; i++) {
    if (a[i] > maxA) {
      maxA = a[i];
      argmax = i;
    }
  }
  const spikeShare = sumA > 0 ? maxA / sumA : 0;
  const lastVsMax = maxA > 0 ? last / maxA : 0;
  const daysSinceMax = na > 0 ? na - 1 - argmax : 0;

  let preSlope = slopeAll;
  let jump = 0;
  if (argmax >= 3) {
    preSlope = olsSlope(ly.slice(0, argmax));
    jump = Math.log((maxA + 1) / (median(a.slice(0, argmax)) + 1));
  }
  const postSlope = na - argmax >= 3 ? olsSlope(ly.slice(argmax)) : 0;
  const spikeEnd = daysSinceMax <= 3 && jump > 1.0 && preSlope < 0.03 ? 1 : 0;
  const spikeFade = spikeEnd * (1 - lastVsMax);

  const isNew = na <= 5 ? 1 : 0;
  const first = na > 0 ? a[0] : 0;
  const growthNew = na >= 2 ? Math.log((last + 1) / (first + 1)) / Math.max(na - 1, 1) : 0;
  const logLast = Math.log1p(last);
  const need = 100000 - v;

  const projLevel = Math.max(L3, last * 0.7);
  const logProjNeedR = Math.log((proj30(slopeR * 0.75, projLevel, 0.22) + 1) / Math.max(need, 1));
  const logProjNeedA = Math.log((proj30(slopeAll * 0.75, projLevel, 0.22) + 1) / Math.max(need, 1));
  const logFlatNeed = Math.log((L3 * 30 + 1) / Math.max(need, 1));

  // Robust (Theil-Sen) growth and spike-trimmed level.
  const ts = theilSen(ly);
  const tsR = na >= 3 ? theilSen(tail(ly, 8)) : 0;
  const med5 = na > 0 ? median(tail(a, 5)) : 0;
  let lastJump = 0;
  if (na >= 8) {
    lastJump = Math.log((last + 1) / (median(a.slice(na - 8, na - 1)) + 1));
  } else if (na >= 4) {
    lastJump = Math.log((last + 1) / (median(a.slice(0, na - 1)) + 1));
  }
  let preSlopeMax = ts;
  let jumpMax = 0;
  if (argmax >= 4) {
    preSlopeMax = olsSlope(ly.slice(0, argmax));
    jumpMax = Math.log((maxA + 1) / (median(a.slice(0, argmax)) + 1));
  }
  const spikeHard = jumpMax > 1.6 && preSlopeMax < 0.06 && daysSinceMax <= 3 ? 1 : 0;
  const spikeSoft =
    clamp(jumpMax, 0, 4) * (preSlopeMax < 0.06 ? 1 : 0.25) * (daysSinceMax <= 3 ? 1 : 0.2);

  const level = Math.max(med5, L3 * 0.8, last * 0.55);
  const shrink = na / (na + 3);
  const logProjTS35 = Math.log((proj30(tsR * shrink * 0.35, level, 0.25) + 1) / Math.max(need, 1));
  const logProjTS70 = Math.log((proj30(tsR * shrink * 0.7, level, 0.25) + 1) / Math.max(need, 1));

  // Staying-power score q and a duration-capped projection: growth persists
  // longer for games whose favorites share and session length are high.
  const logSess = Math.log(Math.max(sess, 0.5));
  const q = clamp(favR * 10 * 0.6 + logSess * 0.8, 0, 3);
  const dur = 8 + 7 * q;
  const gg = clamp(tsR * shrink * 0.6, -0.05, 0.22);
  let cur = level;
  let tot = 0;
  for (let t = 0; t < 30; t++) {
    if (t < dur) cur = cur * (1 + gg);
    tot += cur;
  }
  const logProjDur = Math.log((tot + 1) / Math.max(need, 1));

  return {
    a, na, v, favR, sess, age, last, L3, logLast, need,
    slopeAll, slopeR, slopeE, r2, r73, accel, upShare, cvDiff,
    spikeShare, jump, lastVsMax, daysSinceMax, preSlope, postSlope,
    spikeEnd, spikeFade, isNew, growthNew,
    logProjNeedR, logProjNeedA, logFlatNeed,
    ts, tsR, med5, lastJump, jumpMax, preSlopeMax, spikeHard, spikeSoft,
    logProjTS35, logProjTS70, logProjDur, q, logSess,
  };
}

// Assemble the full feature object (names/order fixed by FEATURES below).
function buildFeatures(c, drift, sc) {
  const f = {};
  const slopeRc = clamp(c.slopeR, -0.3, 0.4);
  const tsRc = clamp(c.tsR, -0.3, 0.4);
  const logL3 = Math.log1p(c.L3);
  const logMed5 = Math.log1p(c.med5);
  const flatQ =
    (Math.abs(c.slopeR) < 0.02 ? 1 : 0) * (c.favR * 10 + c.logSess) * logL3 / 7;

  f.bias = 1;
  f.logL3 = logL3;
  f.logLast = c.logLast;
  f.logV = Math.log1p(c.v);
  f.vShare = c.v / 25000;
  f.logFlatNeed = c.logFlatNeed;
  f.logProjNeedR = c.logProjNeedR;
  f.logProjNeedA = c.logProjNeedA;
  f.slopeAll = clamp(c.slopeAll, -0.3, 0.4);
  f.slopeR = slopeRc;
  f.slopeE = clamp(c.slopeE, -0.3, 0.4);
  f.accel = clamp(c.accel, -1.5, 1.5);
  f.r73 = clamp(c.r73, -1.5, 2.0);
  f.r2 = c.r2;
  f.upShare = c.upShare;
  f.cvDiff = clamp(c.cvDiff, 0, 1.5);
  f.spikeShare = c.spikeShare;
  f.jump = clamp(c.jump, 0, 4);
  f.lastVsMax = c.lastVsMax;
  f.daysSinceMax = Math.min(c.daysSinceMax, 13) / 13;
  f.preSlope = clamp(c.preSlope, -0.3, 0.4);
  f.postSlope = clamp(c.postSlope, -0.4, 0.4);
  f.spikeEnd = c.spikeEnd;
  f.spikeFade = c.spikeFade;
  f.favR = c.favR * 10;
  f.logFav = Math.log(c.favR + 0.005);
  f.logSess = c.logSess;
  f.sess = c.sess / 20;
  f.favSess = (c.favR * c.sess) / 2;
  f.ageLog = Math.log(c.age > 0 ? c.age : 1);
  f.na = c.na / 14;
  f.isNew = c.isNew;
  f.growthNew = clamp(c.growthNew, -0.5, 0.8);
  f.newLogLast = c.isNew * c.logLast;
  f.newLogLastSq = c.isNew * Math.pow(c.logLast - 6.8, 2);
  f.newFav = c.isNew * c.favR * 10;
  f.newSess = c.isNew * c.logSess;
  f.slopeRxFav = slopeRc * c.favR * 10;
  f.slopeRxSess = slopeRc * c.logSess;
  f.drift = drift;
  f.slopeRxDrift = slopeRc * drift * 5;
  f.logL3xDrift = logL3 * drift;
  f.projRxDrift = c.logProjNeedR * drift * 2;
  f.flatQ = flatQ;

  f.slopeTS = clamp(c.ts, -0.3, 0.4);
  f.slopeTSR = tsRc;
  f.logMed5 = logMed5;
  f.lastJump = clamp(c.lastJump, -1, 4);
  f.jumpMax = clamp(c.jumpMax, 0, 4);
  f.preSlopeMax = clamp(c.preSlopeMax, -0.3, 0.4);
  f.spikeHard = c.spikeHard;
  f.spikeSoft = c.spikeSoft;
  f.logProjTS35 = c.logProjTS35;
  f.logProjTS70 = c.logProjTS70;
  f.logProjDur = c.logProjDur;
  f.tsRxDrift = tsRc * drift * 5;
  f.tsRxQ = tsRc * c.q;
  f.isNewxDrift = c.isNew * drift * 5;
  f.levelHinge = c.isNew * Math.max(0, c.logLast - 7.3);
  f.strongCount = sc / 25;
  f.projTSxStrong = c.logProjTS35 * (sc / 25);
  f.q = c.q;
  f.flatQxStrong = flatQ * (sc / 25);

  f.slopeSNR = clamp(
    tsRc / (f.cvDiff / Math.max(Math.sqrt(Math.max(c.na, 1)), 1) + 0.02),
    -5, 5,
  );
  f.recentShare = clamp(sum(c.a) / Math.max(c.v, 1), 0, 1.5);
  if (c.na >= 5) {
    const sm = [];
    for (let i = 2; i < c.na; i++) sm.push((c.a[i - 2] + c.a[i - 1] + c.a[i]) / 3);
    let run = 0;
    for (let i = sm.length - 1; i > 0; i--) {
      if (sm[i] >= sm[i - 1] * 0.97) run++;
      else break;
    }
    f.runLen = Math.min(run, 10) / 10;
  } else {
    f.runLen = 0.3;
  }
  if (c.na >= 4) {
    const seg = tail(c.a, 7);
    let up = 0;
    for (let i = 1; i < seg.length; i++) if (seg[i] >= seg[i - 1]) up++;
    f.upShareR = up / (seg.length - 1);
  } else {
    f.upShareR = 0.5;
  }
  f.projEst = (1 - c.isNew) * c.logProjTS35;
  f.projNew = c.isNew * c.logProjTS35;
  f.tsEst = (1 - c.isNew) * tsRc;
  f.tsNew = c.isNew * tsRc;
  f.projDurEst = (1 - c.isNew) * c.logProjDur;
  f.projDurNew = c.isNew * c.logProjDur;
  f.driftPos = Math.max(0, drift);
  f.driftNeg = Math.min(0, drift);
  f.newDriftNeg = c.isNew * Math.min(0, drift) * 5;
  f.newStrong = c.isNew * (sc / 25);
  f.estStrong = (1 - c.isNew) * (sc / 25);
  if (c.na >= 2) {
    f.lastRatio = clamp(Math.log((c.a[c.na - 1] + 1) / (c.a[c.na - 2] + 1)), -1.5, 1.5);
    if (c.na >= 3) {
      let mn = Infinity;
      for (let i = 1; i < c.na; i++) {
        const r = Math.log((c.a[i] + 1) / (c.a[i - 1] + 1));
        if (r < mn) mn = r;
      }
      f.minRatio = clamp(mn, -1.5, 1.5);
    } else {
      f.minRatio = f.lastRatio;
    }
  } else {
    f.lastRatio = 0;
    f.minRatio = 0;
  }
  f.newLastRatio = c.isNew * f.lastRatio;
  f.massGrow = clamp(logMed5 * tsRc, -2, 2);
  f.vSharexTS = f.vShare * tsRc * 3;
  f.qEst = (1 - c.isNew) * c.q;
  f.qNew = c.isNew * c.q;
  return f;
}

// Count of strong steady growers among eligible games: a second week-kind signal.
function strongCount(cores) {
  let n = 0;
  for (const c of cores) {
    if (
      c.na >= 10 &&
      clamp(c.slopeR, -0.3, 0.4) > 0.05 &&
      c.r2 > 0.5 &&
      c.spikeEnd === 0 &&
      Math.log1p(c.L3) > 5.3
    ) {
      n++;
    }
  }
  return n;
}

// ---------- model scoring ----------

function linZ(model, x) {
  let z = 0;
  for (let j = 0; j < x.length; j++) {
    z += (model.w[j] * (x[j] - model.mu[j])) / model.sd[j];
  }
  return z;
}

function sigmoid(z) {
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

// Within-snapshot rank percentile in [0, 1] (largest value -> 1).
function rankPct(values) {
  const n = values.length;
  const idx = values.map((_, i) => i);
  idx.sort((p, q) => values[p] - values[q] || p - q);
  const out = new Array(n).fill(0);
  if (n <= 1) return out;
  for (let r = 0; r < n; r++) out[idx[r]] = r / (n - 1);
  return out;
}

// Bin index: count of edges strictly below x (matches the training binning).
function binOf(edges, x) {
  let lo = 0;
  let hi = edges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (edges[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function gbmTreeValue(node, x) {
  let cur = node;
  while (cur.length > 1) {
    const edges = GBM_EDGES[cur[0]];
    cur = binOf(edges, x[cur[0]]) <= cur[1] ? cur[2] : cur[3];
  }
  return cur[0];
}

function gbmRaw(x) {
  let s = GBM_BASE;
  for (const t of GBM_TREES) s += GBM_LR * gbmTreeValue(t, x);
  return s;
}

// ---------- snapshot ranking + list policy ----------

function sanitizeGame(g) {
  const dailyRaw = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const daily = dailyRaw.map((v) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : 0;
  });
  const sessN = Number(g.avg_session_min);
  const ageN = Number(g.days_since_release);
  const favN = Number(g.favorites);
  return {
    id: String(g.id),
    visits: Number(g.visits),
    favorites: Number.isFinite(favN) ? favN : 0,
    sess: Number.isFinite(sessN) ? sessN : 0,
    age: Number.isFinite(ageN) ? ageN : 1,
    daily,
  };
}

function rankSnapshot(snapshot) {
  const gamesRaw = snapshot && Array.isArray(snapshot.games) ? snapshot.games : [];
  const games = gamesRaw.map(sanitizeGame);
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];

  const drift = weekDrift(games);
  const cores = eligible.map(gameCore);
  const sc = strongCount(cores);

  const xs = cores.map((c) => {
    const f = buildFeatures(c, drift, sc);
    return FEATURES.map((name) => f[name]);
  });

  const zLog = xs.map((x) => linZ(M_logw, x));
  const zFut = xs.map((x) => linZ(M_ridgeFut, x));
  const zMargin = xs.map((x) => linZ(M_ridgeMargin, x));
  const zGbm = xs.map((x) => gbmRaw(x));
  const pCal = xs.map((x) => sigmoid(linZ(M_logCal, x)));

  const pLog = rankPct(zLog);
  const pFut = rankPct(zFut);
  const pMargin = rankPct(zMargin);
  const pGbm = rankPct(zGbm);
  const blend = xs.map(
    (_, i) => 0.8 * (0.5 * pLog[i] + 0.25 * pFut[i] + 0.25 * pMargin[i]) + 0.2 * pGbm[i],
  );

  const order = eligible.map((_, i) => i);
  order.sort((p, q) => {
    if (blend[q] !== blend[p]) return blend[q] - blend[p];
    return eligible[p].id < eligible[q].id ? -1 : eligible[p].id > eligible[q].id ? 1 : 0;
  });
  const ranked = order.map((i) => ({ id: eligible[i].id, p: pCal[i] }));
  const sumP = sum(pCal);

  // No-breakout week: platform drifting down, almost no strong growers, and
  // little total breakout probability mass. Full-size snapshots only, so the
  // two-game public example is never gated to an empty list.
  if (games.length >= 50 && drift < -0.105 && sc <= 4 && sumP <= 2.6) {
    return [];
  }
  // Viral week: 11+ breakouts expected, so the score denominator is capped at
  // 10 and listing all 10 picks costs nothing.
  if (drift > 0.09 || sc >= 20) {
    return ranked.slice(0, 10).map((r) => r.id);
  }
  const quiet = drift < -0.015 && sc <= 12;
  const cap = quiet ? 3 : 6;
  const thr = quiet ? 0.3 : 0.18;
  const minPicks = quiet ? 2 : 3;
  const picks = [];
  for (let i = 0; i < Math.min(cap, ranked.length); i++) {
    if (i < minPicks || ranked[i].p >= thr) picks.push(ranked[i].id);
    else break;
  }
  return picks;
}

// ---------- I/O ----------

function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  let files = [];
  try {
    files = readdirSync(IN_DIR).filter((f) => f.endsWith('.in')).sort();
  } catch {
    files = [];
  }
  for (const file of files) {
    const id = file.slice(0, -3);
    const outPath = join(OUT_DIR, id + '.out');
    try {
      const snapshot = JSON.parse(readFileSync(join(IN_DIR, file), 'utf8'));
      const ranked = rankSnapshot(snapshot);
      writeFileSync(outPath, JSON.stringify({ ranked }));
    } catch {
      try {
        writeFileSync(outPath, '{"ranked":[]}');
      } catch {
        // Nothing more can be done for this case.
      }
    }
  }
}

// main() is invoked at the very end of this file, after the fitted constants.

// ---------- fitted constants ----------
// Weights fitted on the 12 practice snapshots (2,325 eligible games, 68 breakouts):
// M_logw = class-weighted logistic regression on the breakout label;
// M_ridgeFut / M_ridgeMargin = ridge regressions on log realized 30-day visits and
// log margin over the visits still needed; M_logCal = unweighted logistic regression
// (calibrated probabilities for list length); GBM_* = 400 depth-2 gradient-boosted
// trees (learning rate 0.04) on the breakout label. Each linear model standardizes
// features with its mu/sd before applying w. Feature order is FEATURES.
const FEATURES = ["bias", "logL3", "logLast", "logV", "vShare", "logFlatNeed", "logProjNeedR", "logProjNeedA", "slopeAll", "slopeR", "slopeE", "accel", "r73", "r2", "upShare", "cvDiff", "spikeShare", "jump", "lastVsMax", "daysSinceMax", "preSlope", "postSlope", "spikeEnd", "spikeFade", "favR", "logFav", "logSess", "sess", "favSess", "ageLog", "na", "isNew", "growthNew", "newLogLast", "newLogLastSq", "newFav", "newSess", "slopeRxFav", "slopeRxSess", "drift", "slopeRxDrift", "logL3xDrift", "projRxDrift", "flatQ", "slopeTS", "slopeTSR", "logMed5", "lastJump", "jumpMax", "preSlopeMax", "spikeHard", "spikeSoft", "logProjTS35", "logProjTS70", "logProjDur", "tsRxDrift", "tsRxQ", "isNewxDrift", "levelHinge", "strongCount", "projTSxStrong", "q", "flatQxStrong", "slopeSNR", "recentShare", "runLen", "upShareR", "projEst", "projNew", "tsEst", "tsNew", "projDurEst", "projDurNew", "driftPos", "driftNeg", "newDriftNeg", "newStrong", "estStrong", "lastRatio", "minRatio", "newLastRatio", "massGrow", "vSharexTS", "qEst", "qNew"];
const M_logw = {w:[-4.505447,0.299718,0.251435,0.065102,-0.11182,0.28209,0.109643,0.305116,-0.114005,-0.192452,0.224753,0.332346,0.20209,-0.600851,-0.197843,-0.378161,0.183255,-0.116278,0.053322,0.016145,0.024438,-0.032451,-0.153215,-0.042832,0.058561,0.409059,0.238234,-0.011981,-0.161042,-0.14107,0.382087,0.020572,0.037195,0.058046,-0.332602,0.122645,0.125255,-0.145044,-0.117497,0.089863,-0.022262,0.077029,-0.258976,-0.394181,0.299123,-0.254662,0.334293,-0.057362,-0.140435,0.430505,-0.241293,-0.511802,0.15805,0.091879,0.128966,0.102975,-0.189722,0.134941,-0.422945,0.236467,-0.088781,0.388641,0.221856,0.051498,-0.017371,0.121254,0.334786,0.125992,0.022163,-0.207039,-0.164752,0.093819,0.047272,-0.096452,0.307016,0.226009,0.017005,0.21523,0.212442,0.0816,-0.160127,0.340145,0.391762,0.14512,0.108416],mu:[0.0,4.750243,4.727516,8.060291,0.246005,-3.324591,-2.989812,-3.021807,0.014983,0.011591,0.004364,0.010845,0.149045,0.365721,0.510616,0.31566,0.205903,0.550144,0.677333,0.420215,-0.000212,-0.066993,0.046022,0.020564,0.524672,-2.989456,2.459892,0.694935,0.433911,3.572775,0.852258,0.143656,0.013562,0.837153,0.287341,0.075303,0.346984,0.007308,0.030601,-0.003803,0.015287,-0.019,0.095118,0.43898,0.00711,0.003851,4.684679,0.094255,0.533145,0.000175,0.051613,0.284289,-3.276573,-3.171306,-3.202105,0.015729,0.011243,-0.009135,0.002387,0.485867,-1.568799,2.256886,0.203925,0.013963,0.547756,0.236817,0.501312,-2.953503,-0.32307,0.0043,-0.000449,-2.883131,-0.318974,0.053227,-0.057031,-0.042619,0.066581,0.419286,0.002762,-0.412747,-0.002091,0.02408,-0.002148,1.9379,0.318985],sd:[1.0,1.56017,1.571009,1.31499,0.255202,1.632752,2.386491,2.162337,0.085682,0.130082,0.090645,0.475571,0.640118,0.335637,0.161075,0.211676,0.183199,0.90488,0.269529,0.362476,0.079596,0.106866,0.209532,0.119708,0.29847,0.526292,0.620091,0.387407,0.42145,1.581743,0.287697,0.35074,0.100582,2.08066,1.107137,0.21821,0.88014,0.077025,0.332027,0.132982,0.089522,0.663426,0.999574,0.914625,0.07711,0.106695,1.51408,0.622512,0.910015,0.076389,0.221244,0.678744,1.765816,1.996342,1.888756,0.074152,0.250925,0.244723,0.031098,0.34833,1.550943,0.584437,0.550485,0.912847,0.369869,0.291344,0.191793,2.059126,0.886839,0.098341,0.041339,2.149385,0.887035,0.085383,0.065747,0.16407,0.207305,0.366321,0.344614,0.232447,0.09758,0.585578,0.130721,0.959518,0.810688]};
const M_ridgeFut = {w:[8.00947,0.302631,0.343357,0.032693,-0.068234,0.343047,0.078018,0.243794,-0.052228,-0.145255,0.155158,-0.016249,0.068584,-0.0909,-0.031546,-0.266474,0.150293,-0.146285,-0.084775,-0.092779,0.029897,0.096083,0.01414,0.034043,-0.006598,0.034149,0.047683,0.000459,0.009445,-0.142794,0.242951,-0.134531,0.069316,-0.159532,0.006601,0.046948,0.087044,-0.000644,0.079743,0.041028,-0.037671,-0.002836,0.078388,0.007605,0.201798,-0.229251,0.180017,-0.016083,-0.175105,0.088474,-0.099626,-0.065896,0.112729,-0.049603,0.051805,0.063699,0.130305,0.032702,-0.050005,0.014269,-0.041906,0.044268,-0.01444,0.194841,-0.055465,0.016556,-0.024919,0.103133,-0.015004,-0.162002,-0.206303,0.044109,0.003429,0.035785,0.036511,0.039238,0.017981,0.003393,0.043197,-0.096547,0.02428,0.121136,-0.076497,-0.050552,0.091747],mu:[0.0,4.750243,4.727516,8.060291,0.246005,-3.324591,-2.989812,-3.021807,0.014983,0.011591,0.004364,0.010845,0.149045,0.365721,0.510616,0.31566,0.205903,0.550144,0.677333,0.420215,-0.000212,-0.066993,0.046022,0.020564,0.524672,-2.989456,2.459892,0.694935,0.433911,3.572775,0.852258,0.143656,0.013562,0.837153,0.287341,0.075303,0.346984,0.007308,0.030601,-0.003803,0.015287,-0.019,0.095118,0.43898,0.00711,0.003851,4.684679,0.094255,0.533145,0.000175,0.051613,0.284289,-3.276573,-3.171306,-3.202105,0.015729,0.011243,-0.009135,0.002387,0.485867,-1.568799,2.256886,0.203925,0.013963,0.547756,0.236817,0.501312,-2.953503,-0.32307,0.0043,-0.000449,-2.883131,-0.318974,0.053227,-0.057031,-0.042619,0.066581,0.419286,0.002762,-0.412747,-0.002091,0.02408,-0.002148,1.9379,0.318985],sd:[1.0,1.56017,1.571009,1.31499,0.255202,1.632752,2.386491,2.162337,0.085682,0.130082,0.090645,0.475571,0.640118,0.335637,0.161075,0.211676,0.183199,0.90488,0.269529,0.362476,0.079596,0.106866,0.209532,0.119708,0.29847,0.526292,0.620091,0.387407,0.42145,1.581743,0.287697,0.35074,0.100582,2.08066,1.107137,0.21821,0.88014,0.077025,0.332027,0.132982,0.089522,0.663426,0.999574,0.914625,0.07711,0.106695,1.51408,0.622512,0.910015,0.076389,0.221244,0.678744,1.765816,1.996342,1.888756,0.074152,0.250925,0.244723,0.031098,0.34833,1.550943,0.584437,0.550485,0.912847,0.369869,0.291344,0.191793,2.059126,0.886839,0.098341,0.041339,2.149385,0.887035,0.085383,0.065747,0.16407,0.207305,0.366321,0.344614,0.232447,0.09758,0.585578,0.130721,0.959518,0.810688]};
const M_ridgeMargin = {w:[-3.437512,0.300981,0.341679,0.032597,0.002444,0.344139,0.078522,0.244247,-0.052516,-0.14538,0.155188,-0.016779,0.068623,-0.091099,-0.031356,-0.266665,0.150435,-0.146431,-0.084993,-0.09278,0.029822,0.096361,0.01412,0.0341,-0.006546,0.034045,0.047748,0.000383,0.009479,-0.143604,0.242946,-0.134731,0.06926,-0.159817,0.006234,0.046963,0.08696,-0.00074,0.080068,0.041023,-0.037669,-0.002893,0.078316,0.00767,0.202059,-0.228909,0.178442,-0.016177,-0.175285,0.088512,-0.099923,-0.065566,0.113684,-0.048943,0.052349,0.063713,0.130131,0.032733,-0.050045,0.014133,-0.042124,0.044315,-0.014549,0.194591,-0.055944,0.016603,-0.024851,0.104024,-0.015172,-0.161684,-0.206178,0.044691,0.003175,0.035872,0.03639,0.039351,0.017915,0.003301,0.043446,-0.096505,0.024307,0.120035,-0.076482,-0.050492,0.091709],mu:[0.0,4.750243,4.727516,8.060291,0.246005,-3.324591,-2.989812,-3.021807,0.014983,0.011591,0.004364,0.010845,0.149045,0.365721,0.510616,0.31566,0.205903,0.550144,0.677333,0.420215,-0.000212,-0.066993,0.046022,0.020564,0.524672,-2.989456,2.459892,0.694935,0.433911,3.572775,0.852258,0.143656,0.013562,0.837153,0.287341,0.075303,0.346984,0.007308,0.030601,-0.003803,0.015287,-0.019,0.095118,0.43898,0.00711,0.003851,4.684679,0.094255,0.533145,0.000175,0.051613,0.284289,-3.276573,-3.171306,-3.202105,0.015729,0.011243,-0.009135,0.002387,0.485867,-1.568799,2.256886,0.203925,0.013963,0.547756,0.236817,0.501312,-2.953503,-0.32307,0.0043,-0.000449,-2.883131,-0.318974,0.053227,-0.057031,-0.042619,0.066581,0.419286,0.002762,-0.412747,-0.002091,0.02408,-0.002148,1.9379,0.318985],sd:[1.0,1.56017,1.571009,1.31499,0.255202,1.632752,2.386491,2.162337,0.085682,0.130082,0.090645,0.475571,0.640118,0.335637,0.161075,0.211676,0.183199,0.90488,0.269529,0.362476,0.079596,0.106866,0.209532,0.119708,0.29847,0.526292,0.620091,0.387407,0.42145,1.581743,0.287697,0.35074,0.100582,2.08066,1.107137,0.21821,0.88014,0.077025,0.332027,0.132982,0.089522,0.663426,0.999574,0.914625,0.07711,0.106695,1.51408,0.622512,0.910015,0.076389,0.221244,0.678744,1.765816,1.996342,1.888756,0.074152,0.250925,0.244723,0.031098,0.34833,1.550943,0.584437,0.550485,0.912847,0.369869,0.291344,0.191793,2.059126,0.886839,0.098341,0.041339,2.149385,0.887035,0.085383,0.065747,0.16407,0.207305,0.366321,0.344614,0.232447,0.09758,0.585578,0.130721,0.959518,0.810688]};
const M_logCal = {w:[-5.045117,0.153687,0.152537,0.138247,-0.00067,0.142308,0.047876,0.133565,-0.013478,-0.119105,0.139323,0.07001,0.103487,-0.044653,-0.010209,-0.138229,0.158144,-0.045599,0.040368,0.050766,0.084858,0.074304,-0.090224,-0.041822,0.092611,0.208063,0.141176,0.050825,-0.010931,0.000394,0.091896,-0.002172,0.017769,0.027636,-0.124539,0.087056,0.085884,-0.050655,-0.077256,0.060349,-0.071149,0.151316,0.024054,-0.142258,0.144764,-0.096398,0.173827,-0.044205,-0.065538,0.209893,-0.159785,-0.22111,0.096665,0.077982,0.101029,0.077005,-0.016128,0.115241,-0.192891,0.091769,0.099887,0.190848,0.159979,0.087706,-0.027989,0.155934,0.152414,0.066648,0.037725,-0.034565,-0.166574,0.076157,0.030585,0.020571,0.095347,0.127622,0.059032,0.053855,0.106014,0.06322,-0.049148,0.15131,0.15234,0.057686,0.069308],mu:[0.0,4.750243,4.727516,8.060291,0.246005,-3.324591,-2.989812,-3.021807,0.014983,0.011591,0.004364,0.010845,0.149045,0.365721,0.510616,0.31566,0.205903,0.550144,0.677333,0.420215,-0.000212,-0.066993,0.046022,0.020564,0.524672,-2.989456,2.459892,0.694935,0.433911,3.572775,0.852258,0.143656,0.013562,0.837153,0.287341,0.075303,0.346984,0.007308,0.030601,-0.003803,0.015287,-0.019,0.095118,0.43898,0.00711,0.003851,4.684679,0.094255,0.533145,0.000175,0.051613,0.284289,-3.276573,-3.171306,-3.202105,0.015729,0.011243,-0.009135,0.002387,0.485867,-1.568799,2.256886,0.203925,0.013963,0.547756,0.236817,0.501312,-2.953503,-0.32307,0.0043,-0.000449,-2.883131,-0.318974,0.053227,-0.057031,-0.042619,0.066581,0.419286,0.002762,-0.412747,-0.002091,0.02408,-0.002148,1.9379,0.318985],sd:[1.0,1.56017,1.571009,1.31499,0.255202,1.632752,2.386491,2.162337,0.085682,0.130082,0.090645,0.475571,0.640118,0.335637,0.161075,0.211676,0.183199,0.90488,0.269529,0.362476,0.079596,0.106866,0.209532,0.119708,0.29847,0.526292,0.620091,0.387407,0.42145,1.581743,0.287697,0.35074,0.100582,2.08066,1.107137,0.21821,0.88014,0.077025,0.332027,0.132982,0.089522,0.663426,0.999574,0.914625,0.07711,0.106695,1.51408,0.622512,0.910015,0.076389,0.221244,0.678744,1.765816,1.996342,1.888756,0.074152,0.250925,0.244723,0.031098,0.34833,1.550943,0.584437,0.550485,0.912847,0.369869,0.291344,0.191793,2.059126,0.886839,0.098341,0.041339,2.149385,0.887035,0.085383,0.065747,0.16407,0.207305,0.366321,0.344614,0.232447,0.09758,0.585578,0.130721,0.959518,0.810688]};
const GBM_BASE = -3.502284;
const GBM_LR = 0.04;
const GBM_EDGES = {1:[1.673976,1.99243,2.335375,2.674083,3.012262,3.292731,3.506558,3.7612,3.909515,4.048882,4.179502,4.330733,4.465908,4.615121,4.732533,4.838924,4.965173,5.119988,5.23622,5.358942,5.518874,5.638947,5.782799,5.945421,6.085491,6.255267,6.409009,6.591674,6.779472,7.018028,7.278973],2:[1.609438,2.079442,2.302585,2.639057,2.944439,3.258097,3.496508,3.73767,3.89182,4.029777,4.143135,4.304065,4.442651,4.553877,4.691348,4.795791,4.917234,5.056246,5.19226,5.337538,5.459586,5.583496,5.743003,5.902633,6.042633,6.20859,6.381604,6.570883,6.789253,7.018401,7.331387],3:[5.322375,5.828946,6.199746,6.432939,6.658011,6.829249,7.047299,7.195937,7.342536,7.48479,7.600277,7.717351,7.863506,7.993957,8.101905,8.204945,8.309461,8.421618,8.519191,8.627928,8.739476,8.855877,8.993471,9.095491,9.19192,9.342355,9.471107,9.635572,9.774773,9.905397,10.015928],5:[-6.627643,-6.236139,-5.849579,-5.478082,-5.109447,-4.809215,-4.576354,-4.329116,-4.178787,-4.034933,-3.898534,-3.755967,-3.599982,-3.449718,-3.334046,-3.223163,-3.079583,-2.933449,-2.811207,-2.681166,-2.515457,-2.384021,-2.245863,-2.090402,-1.93864,-1.762798,-1.59262,-1.421956,-1.244202,-0.986511,-0.660037],6:[-6.599228,-6.223523,-5.861073,-5.563601,-5.320365,-5.063925,-4.849326,-4.629617,-4.405658,-4.249587,-4.071431,-3.854983,-3.711012,-3.553329,-3.41546,-3.241993,-3.08959,-2.932025,-2.772318,-2.587803,-2.445941,-2.240857,-1.999805,-1.778809,-1.515725,-1.218747,-0.940445,-0.568604,0.023583,1.366654,3.03765],7:[-6.658764,-6.264101,-5.916795,-5.575804,-5.273077,-5.012567,-4.776302,-4.580183,-4.355941,-4.182716,-3.984165,-3.781101,-3.625648,-3.467797,-3.305246,-3.140655,-3.002971,-2.826844,-2.637114,-2.502419,-2.321082,-2.102622,-1.881131,-1.662596,-1.388103,-1.167839,-0.84466,-0.504384,-0.045803,0.560642,1.523753],8:[-0.126604,-0.104346,-0.08795,-0.072055,-0.056066,-0.042577,-0.032702,-0.026228,-0.021335,-0.017062,-0.013631,-0.009493,-0.005667,-0.002245,0.0,0.002677,0.006972,0.012786,0.017682,0.023346,0.030172,0.036475,0.047496,0.062463,0.079904,0.102174,0.120077,0.143756,0.170435,0.205267],9:[-0.282837,-0.145702,-0.113039,-0.097173,-0.082087,-0.071444,-0.061873,-0.05143,-0.043728,-0.03642,-0.029576,-0.022949,-0.015564,-0.008564,-0.002532,0.0,0.005456,0.014284,0.021793,0.028191,0.037062,0.045782,0.054946,0.065674,0.080583,0.098025,0.124472,0.163254,0.230977,0.4],10:[-0.143679,-0.118932,-0.096521,-0.083004,-0.071764,-0.059928,-0.050047,-0.042865,-0.036729,-0.030284,-0.024075,-0.01925,-0.013599,-0.00803,-0.002799,0.0,0.003579,0.008381,0.01363,0.019394,0.025912,0.032695,0.039913,0.047136,0.058081,0.070391,0.086677,0.114426,0.152675,0.214291],11:[-1.084913,-0.511031,-0.392005,-0.332394,-0.280819,-0.242431,-0.207963,-0.171685,-0.14717,-0.119971,-0.094337,-0.073373,-0.04879,-0.026968,-0.005924,0.0,0.015464,0.036611,0.064539,0.09206,0.122506,0.154395,0.188662,0.230335,0.287682,0.358175,0.457251,0.628992,1.5],12:[-0.756931,-0.640138,-0.534573,-0.410151,-0.327674,-0.26203,-0.215532,-0.173483,-0.14399,-0.113179,-0.077002,-0.049817,-0.021583,0.0,0.036365,0.07383,0.10764,0.144363,0.190229,0.252065,0.336768,0.48007,0.709352,0.947743,1.227972,1.579723,1.98755],13:[0.0,0.001536,0.006861,0.015436,0.027451,0.047031,0.064495,0.088167,0.113408,0.143537,0.176772,0.20625,0.235862,0.2715,0.308908,0.349302,0.385579,0.42964,0.473659,0.523784,0.600764,0.683513,0.749675,0.805918,0.847307,0.876788,0.900569,0.92804,0.953249],14:[0.230769,0.272727,0.307692,0.333333,0.384615,0.4,0.461538,0.5,0.538462,0.571429,0.615385,0.666667,0.692308,0.769231,0.8],15:[0.132116,0.152729,0.165616,0.177583,0.185506,0.193912,0.201031,0.206848,0.213162,0.219645,0.226171,0.23134,0.23888,0.245866,0.251756,0.25952,0.266346,0.2745,0.283271,0.294285,0.3,0.303478,0.315551,0.331574,0.355197,0.389276,0.662761,0.849587,0.984645],16:[0.088254,0.090551,0.092593,0.094296,0.095616,0.097222,0.098658,0.1,0.101776,0.103429,0.105475,0.10745,0.110027,0.11284,0.116279,0.120141,0.125,0.129801,0.137884,0.146469,0.15807,0.170582,0.193651,0.24,0.288276,0.330815,0.369258,0.402493,0.457759,0.538735,0.654669],17:[0.0,0.161606,0.221388,0.253706,0.287682,0.321881,0.34484,0.373659,0.405465,0.441833,0.48313,0.534082,0.614994,0.71835,0.912046,1.242177,2.21757,2.847224,3.30826],18:[0.109866,0.189437,0.262213,0.316449,0.379185,0.426508,0.466938,0.5,0.533549,0.556794,0.584055,0.610187,0.631291,0.654116,0.675353,0.700787,0.727273,0.75,0.775687,0.805036,0.833333,0.85936,0.895935,0.930693,0.972222,1.0],19:[0.0,0.076923,0.153846,0.230769,0.307692,0.384615,0.461538,0.538462,0.615385,0.692308,0.769231,0.846154,0.923077,1.0],20:[-0.133672,-0.111301,-0.095662,-0.081388,-0.069117,-0.056467,-0.046761,-0.037692,-0.032128,-0.027205,-0.022327,-0.018018,-0.014329,-0.010868,-0.007234,-0.002877,0.0,0.001016,0.006116,0.01096,0.0164,0.021494,0.028845,0.03727,0.047684,0.060851,0.081714,0.104433,0.136958,0.178724],21:[-0.4,-0.385568,-0.206802,-0.146319,-0.120193,-0.10598,-0.091771,-0.081741,-0.071312,-0.06196,-0.053321,-0.04617,-0.040925,-0.035066,-0.030558,-0.025644,-0.021606,-0.017008,-0.01178,-0.005829,0.0,0.001976],24:[0.132953,0.164761,0.192699,0.210964,0.235295,0.25492,0.276338,0.296296,0.314782,0.337494,0.358265,0.381026,0.399887,0.41907,0.443501,0.469247,0.495415,0.523988,0.553572,0.574935,0.601088,0.625284,0.654234,0.686866,0.720187,0.763323,0.809592,0.864018,0.93635,1.037173,1.185757],26:[1.163151,1.386294,1.504077,1.648659,1.774952,1.871802,1.974081,2.054124,2.140066,2.208274,2.261763,2.341806,2.397895,2.459589,2.517696,2.564949,2.61007,2.646175,2.694627,2.737604,2.778819,2.821379,2.867899,2.906901,2.95491,3.005683,3.068053,3.122365,3.206803,3.299534,3.444814],28:[0.024441,0.035544,0.047353,0.057726,0.073381,0.088989,0.104832,0.122598,0.141771,0.162189,0.184975,0.205699,0.230457,0.255585,0.280858,0.309453,0.340173,0.374829,0.414172,0.442557,0.47851,0.522269,0.577199,0.613081,0.675005,0.736246,0.801938,0.87277,0.976924,1.169319,1.429309],29:[0.693147,1.098612,1.386294,1.791759,2.197225,2.397895,2.564949,2.70805,2.833213,2.995732,3.091042,3.218876,3.295837,3.367296,3.465736,3.610918,3.688879,3.806662,4.085941,4.317488,4.532599,4.727388,4.882802,5.079068,5.252273,5.445655,5.620394,5.814503,5.971262,6.115892],32:[-0.146428,-0.11253,-0.096205,-0.07794,-0.064009,-0.053125,-0.041461,-0.034535,-0.027734,-0.022255,-0.017165,-0.012902,-0.007567,-0.003339,0.0,0.005401,0.010557,0.014785,0.019332,0.025,0.03119,0.039294,0.049559,0.060124,0.078975,0.100499,0.122645,0.148479,0.183093,0.228399],33:[0.0,4.553877,5.304543,6.064341,6.82626],34:[0.0,0.048411,0.330474,1.533535,3.71595],35:[0.0,0.228459,0.335672,0.514657,0.715283],36:[0.0,1.589235,2.220555,2.615564,2.914383],37:[-0.118682,-0.076874,-0.05873,-0.047454,-0.040238,-0.033801,-0.028152,-0.022567,-0.018634,-0.014776,-0.010931,-0.008129,-0.005892,-0.003575,-0.000907,0.0,0.001888,0.004641,0.007788,0.011156,0.014354,0.019941,0.024731,0.031657,0.041277,0.049918,0.062295,0.08327,0.121944,0.192646],38:[-0.594189,-0.355417,-0.275117,-0.230107,-0.190374,-0.168462,-0.146232,-0.125837,-0.107535,-0.08583,-0.067522,-0.050059,-0.033798,-0.020597,-0.006281,0.0,0.0122,0.029769,0.049086,0.064795,0.083806,0.104617,0.132592,0.162307,0.196891,0.249788,0.308103,0.402028,0.573402,0.907798],39:[-0.177072,-0.148169,-0.145581,-0.085636,-0.071228,-0.026791,-0.003536,0.005272,0.026173,0.184368,0.188678,0.219476],40:[-0.149541,-0.073652,-0.047633,-0.034901,-0.025939,-0.017054,-0.011546,-0.007751,-0.004747,-0.002412,-0.001316,-0.0005,0.0,0.000383,0.001421,0.003227,0.005304,0.008507,0.011903,0.01683,0.021359,0.02669,0.034625,0.041404,0.050966,0.059651,0.076077,0.104605,0.148847,0.222253],41:[-1.027675,-0.922599,-0.837791,-0.759922,-0.691399,-0.610411,-0.54934,-0.486814,-0.432878,-0.39434,-0.357244,-0.305757,-0.238339,-0.171429,-0.134191,-0.098742,-0.021663,-0.014723,0.008737,0.024757,0.035079,0.106084,0.151448,0.304259,0.578788,0.737481,0.862375,0.972549,1.054907,1.16667,1.298076],42:[-2.10586,-1.754516,-1.446368,-1.18971,-0.966072,-0.682946,-0.391976,-0.229307,-0.153266,-0.068179,-0.042237,-0.019502,0.006989,0.02316,0.037272,0.094416,0.166255,0.237118,0.310433,0.38197,0.48027,0.565099,0.650047,0.7478,0.845411,0.936857,1.029448,1.170663,1.354739,1.545803,1.811997],43:[0.0,0.628214,0.994121,1.345213,1.720233,2.066783,2.465122,3.061816],44:[-0.126156,-0.104842,-0.088345,-0.071104,-0.056118,-0.04331,-0.032939,-0.027086,-0.02196,-0.01756,-0.013355,-0.008249,-0.004161,0.0,0.006771,0.012504,0.017313,0.02279,0.028776,0.034734,0.043069,0.053976,0.069275,0.089428,0.11084,0.138358,0.176968],45:[-0.238864,-0.130747,-0.106652,-0.088523,-0.073725,-0.062412,-0.051991,-0.04481,-0.038087,-0.029222,-0.022594,-0.016701,-0.010459,-0.003651,0.0,0.005389,0.012684,0.020192,0.028599,0.036748,0.044358,0.053407,0.066994,0.083241,0.105791,0.139259,0.170217,0.249849],46:[1.609438,1.94591,2.302585,2.639057,2.995732,3.286402,3.526361,3.713572,3.871201,3.988984,4.158883,4.297262,4.454347,4.57212,4.691348,4.812184,4.919981,5.057833,5.16407,5.288267,5.420535,5.540281,5.676754,5.826,5.962614,6.13502,6.285998,6.443336,6.630848,6.856988,7.173574],47:[-0.703494,-0.516902,-0.427638,-0.36461,-0.302009,-0.256242,-0.223144,-0.192372,-0.162519,-0.140253,-0.112862,-0.080043,-0.042515,0.0,0.021531,0.058195,0.09531,0.133531,0.170171,0.207639,0.244038,0.302542,0.375044,0.459604,0.585929,0.876093,1.938528],48:[0.0,0.104242,0.211309,0.255078,0.291088,0.328402,0.356675,0.38407,0.427444,0.47353,0.524634,0.606996,0.71515,0.907709,1.240044,2.213178,2.847224,3.30826],49:[-0.128798,-0.107441,-0.091868,-0.076753,-0.063743,-0.052034,-0.042323,-0.035195,-0.030145,-0.025131,-0.021112,-0.016876,-0.013268,-0.009333,-0.005393,0.0,0.000315,0.005386,0.01028,0.014848,0.020129,0.026781,0.034053,0.044299,0.057493,0.074481,0.09961,0.129761,0.176754],51:[0.0,0.01312,0.03977,0.056761,0.068968,0.082132,0.108012,0.155718,0.206191,0.242983,0.288096,0.329666,0.374693,0.433118,0.502957,0.590515,0.701961,2.863194],52:[-6.706233,-6.20184,-5.85668,-5.497439,-5.175798,-4.893465,-4.64825,-4.455819,-4.254328,-4.088414,-3.924411,-3.804711,-3.675674,-3.524041,-3.378556,-3.236712,-3.098141,-2.944703,-2.806447,-2.656065,-2.500543,-2.354913,-2.192791,-2.013587,-1.851283,-1.664298,-1.423859,-1.23378,-0.961528,-0.663172,-0.202505],53:[-6.710971,-6.188899,-5.906905,-5.545649,-5.22395,-4.984268,-4.752512,-4.539946,-4.340651,-4.15575,-3.999687,-3.858181,-3.705971,-3.542214,-3.378148,-3.232191,-3.069286,-2.899499,-2.733904,-2.604313,-2.44256,-2.291816,-2.120501,-1.955591,-1.751137,-1.4445,-1.208263,-0.932806,-0.643463,-0.242618,0.896245],54:[-6.708364,-6.181713,-5.872353,-5.52506,-5.181042,-4.921221,-4.700796,-4.478431,-4.256502,-4.086564,-3.953181,-3.803773,-3.636097,-3.482385,-3.350001,-3.219663,-3.050298,-2.904519,-2.763349,-2.594298,-2.449415,-2.30403,-2.145482,-1.972661,-1.781579,-1.522585,-1.303846,-1.050876,-0.823923,-0.484234,0.372068],55:[-0.10654,-0.053907,-0.037016,-0.02356,-0.016221,-0.011224,-0.006691,-0.00343,-0.001862,-0.000887,-0.000159,-0.0,1.8e-05,0.000965,0.002358,0.0048,0.00713,0.010268,0.014163,0.019005,0.025059,0.031013,0.037734,0.044302,0.053664,0.066393,0.091882,0.134699,0.198639],56:[-0.482028,-0.296292,-0.231007,-0.189892,-0.161487,-0.137424,-0.116438,-0.099254,-0.080391,-0.062812,-0.048451,-0.035435,-0.019578,-0.007436,0.0,0.012517,0.025558,0.041664,0.057992,0.07731,0.09839,0.120544,0.153056,0.187888,0.233709,0.301783,0.397331,0.568644],57:[-0.727906,-0.356138,0.0,0.921838],59:[0.04,0.12,0.24,0.28,0.4,0.6,0.64,0.92,1.0],60:[-5.301477,-4.454864,-3.892247,-3.529102,-3.224395,-2.897098,-2.623596,-2.434154,-2.16581,-2.004577,-1.810545,-1.632746,-1.495741,-1.346375,-1.215601,-1.106951,-0.972666,-0.862541,-0.772869,-0.679201,-0.589091,-0.496526,-0.398348,-0.279936,-0.229599,-0.184712,-0.160816,-0.137005,-0.107787,-0.07393,-0.030383],61:[1.052283,1.239168,1.337549,1.470624,1.59202,1.6799,1.767269,1.854444,1.913838,1.990958,2.073306,2.135344,2.195257,2.259504,2.320054,2.362358,2.411496,2.461048,2.510614,2.554023,2.5951,2.6356,2.683068,2.744705,2.798616,2.84935,2.89865,2.966875,3.0],62:[0.0,0.050332,0.126817,0.342684,0.533645,0.807563,1.223965,1.849138],63:[-1.59272,-1.280115,-1.108893,-0.977229,-0.837991,-0.693733,-0.576779,-0.495344,-0.406393,-0.317295,-0.233422,-0.174091,-0.101506,-0.03666,0.0,0.053551,0.123462,0.194273,0.266429,0.350594,0.441827,0.52988,0.653348,0.790435,0.951535,1.196189,1.472816,2.01421],64:[0.037997,0.048585,0.061648,0.077399,0.093258,0.114631,0.140845,0.174775,0.215604,0.241276,0.282797,0.32745,0.369898,0.417436,0.466232,0.531242,0.597529,0.662134,0.715021,0.777725,0.832001,0.884272,0.951801,1.0],65:[0.0,0.1,0.2,0.3,0.4,0.6,0.8,1.0],66:[0.166667,0.25,0.333333,0.4625,0.5,0.666667,0.833333],67:[-6.706233,-6.20184,-5.85668,-5.497439,-5.175798,-4.893465,-4.645048,-4.449804,-4.238134,-4.065181,-3.897426,-3.777256,-3.602594,-3.409356,-3.236377,-3.051406,-2.869879,-2.684288,-2.500944,-2.324878,-2.127394,-1.882603,-1.650991,-1.340813,-0.965139,-0.498922,-0.0],69:[-0.18655,-0.114679,-0.091388,-0.074761,-0.062197,-0.050975,-0.044068,-0.035777,-0.026616,-0.01928,-0.014967,-0.007325,0.0,0.003303,0.011348,0.019812,0.028895,0.037168,0.045499,0.055712,0.069462,0.091107,0.124693,0.161122,0.221918],71:[-6.708364,-6.181713,-5.872353,-5.52506,-5.181042,-4.921221,-4.69904,-4.470846,-4.240636,-4.071928,-3.920053,-3.750045,-3.571024,-3.374924,-3.200266,-2.995961,-2.826996,-2.638651,-2.43906,-2.249505,-2.054413,-1.865339,-1.469748,-1.12676,-0.755313,-0.113169,-0.0,0.337051],76:[0.0,0.04,0.24,0.6,0.92],78:[-0.589028,-0.469833,-0.390953,-0.33547,-0.287682,-0.249037,-0.222804,-0.190044,-0.161938,-0.142315,-0.114003,-0.090734,-0.065953,-0.044645,-0.020102,0.0,0.017519,0.042276,0.064748,0.092509,0.115937,0.1447,0.179855,0.21111,0.239711,0.274095,0.318454,0.367873,0.435251,0.566642],79:[-0.903111,-0.761677,-0.693147,-0.639912,-0.606136,-0.573674,-0.55187,-0.528067,-0.510826,-0.492476,-0.475606,-0.464131,-0.451957,-0.435318,-0.418191,-0.405465,-0.396091,-0.37949,-0.362166,-0.347087,-0.332673,-0.318014,-0.301181,-0.287682,-0.273606,-0.251314,-0.223144,-0.197653,-0.147913,-0.063579,0.0],80:[-0.186627,-0.002924,0.0,0.181919],81:[-1.29569,-0.775529,-0.569424,-0.455545,-0.375301,-0.294102,-0.243637,-0.195119,-0.150692,-0.114078,-0.090382,-0.062072,-0.038703,-0.014775,0.0,0.022043,0.049356,0.077361,0.10721,0.145572,0.185353,0.244418,0.318826,0.421807,0.554903,0.72378,0.915352,1.51105],82:[-0.237602,-0.136682,-0.091388,-0.064249,-0.049787,-0.037486,-0.027254,-0.020569,-0.016373,-0.012632,-0.009078,-0.005935,-0.002791,-0.001119,0.0,0.001244,0.002939,0.004721,0.00703,0.009764,0.014127,0.019847,0.027048,0.037989,0.057399,0.078313,0.11633,0.21251],83:[0.0,0.906832,1.180204,1.321816,1.473733,1.616355,1.708022,1.823705,1.899046,1.989958,2.079689,2.153355,2.219268,2.293302,2.354459,2.408876,2.466787,2.522943,2.571796,2.616321,2.675511,2.742134,2.809275,2.860911,2.920444,3.0],84:[0.0,1.432749,1.995974,2.428642,2.751248]};
const GBM_TREES = [[53,28,[41,27,[-0.892827],[1.377766]],[49,25,[-0.774995],[10.585059]]],[49,27,[46,28,[-0.760655],[1.612029]],[3,9,[-0.257582],[8.715728]]],[81,25,[84,4,[-0.764261],[1.514895]],[15,25,[5.898632],[-0.686252]]],[44,24,[79,29,[-0.774913],[1.92467]],[2,21,[-0.676968],[4.778328]]],[41,27,[7,27,[-0.92487],[1.182223]],[61,18,[0.583369],[4.906032]]],[54,24,[41,27,[-0.908153],[0.394306]],[18,21,[-0.156367],[3.55177]]],[49,25,[41,27,[-0.862715],[1.233714]],[54,28,[0.144742],[4.342773]]],[41,27,[7,27,[-0.885934],[0.887326]],[28,20,[0.661879],[3.610601]]],[54,24,[35,4,[-0.877309],[1.0126]],[49,25,[-0.034195],[2.718843]]],[49,25,[33,3,[-0.776373],[0.841009]],[54,29,[0.520924],[3.969661]]],[41,27,[46,26,[-0.899401],[0.670097]],[28,10,[-0.289265],[2.333024]]],[54,24,[41,27,[-0.914604],[0.269872]],[15,23,[1.988113],[-0.667224]]],[54,24,[24,25,[-0.943559],[-0.085969]],[24,14,[-0.201491],[1.745044]]],[2,27,[28,24,[-0.833833],[0.378361]],[10,14,[-0.734791],[2.264252]]],[71,22,[13,1,[0.002778],[-0.910914]],[24,14,[-0.552482],[1.757316]]],[7,28,[84,3,[-0.768372],[0.787877]],[13,21,[-0.700695],[1.991213]]],[49,26,[41,27,[-0.797204],[0.510992]],[7,27,[-0.697841],[1.798748]]],[54,24,[41,27,[-0.893178],[0.380184]],[59,2,[-0.711371],[1.470282]]],[49,25,[76,3,[-0.707437],[0.902512]],[54,29,[0.143849],[2.208714]]],[52,26,[41,27,[-0.823064],[0.361731]],[18,17,[-0.802166],[1.40435]]],[54,24,[24,27,[-0.973841],[0.164521]],[39,4,[-0.757776],[1.121713]]],[2,27,[41,27,[-0.722403],[0.446983]],[28,10,[-0.359301],[1.660723]]],[41,27,[46,25,[-0.841685],[0.241458]],[18,12,[-0.739655],[1.231354]]],[54,24,[41,27,[-0.965596],[0.323581]],[28,10,[-0.573103],[1.047659]]],[54,24,[24,25,[-0.910009],[0.228028]],[15,25,[0.919152],[-0.825476]]],[71,22,[13,11,[-0.24528],[-0.942256]],[28,10,[-0.612156],[1.032089]]],[49,25,[62,6,[-0.654649],[1.007528]],[28,11,[-0.461068],[1.285943]]],[71,24,[28,29,[-0.7019],[0.460748]],[39,2,[-0.838285],[0.905767]]],[6,21,[55,3,[0.110522],[-0.889775]],[41,5,[-0.8418],[0.736718]]],[52,23,[24,25,[-0.890278],[0.117647]],[28,19,[-0.117034],[1.156216]]],[65,5,[36,4,[-0.673095],[1.118668]],[7,28,[-0.354426],[1.601187]]],[46,25,[61,20,[-0.979317],[0.315266]],[18,14,[-0.825012],[1.190492]]],[65,6,[62,7,[-0.573844],[1.242772]],[81,25,[-0.774406],[1.272978]]],[71,24,[24,19,[-0.888085],[-0.253128]],[39,2,[-0.810966],[0.86123]]],[71,24,[42,14,[-0.162758],[-0.94215]],[15,25,[0.853953],[-0.778383]]],[63,25,[43,7,[-0.606585],[1.103947]],[54,29,[0.034666],[1.370955]]],[2,27,[61,20,[-0.862847],[0.190569]],[2,30,[0.979745],[-0.732613]]],[59,3,[81,0,[0.490074],[-0.897788]],[29,18,[0.629655],[-0.859844]]],[49,25,[42,6,[0.356692],[-0.871554]],[54,29,[-0.003341],[1.456274]]],[41,22,[65,5,[-0.795728],[0.678696]],[61,18,[-0.127783],[1.11961]]],[41,22,[65,5,[-0.84055],[0.627394]],[28,10,[-0.489809],[0.74491]]],[18,16,[62,6,[-0.941221],[0.127188]],[46,25,[-0.309242],[0.863102]]],[18,13,[62,6,[-0.919411],[0.246844]],[46,18,[-0.573198],[0.589956]]],[24,19,[81,27,[-0.789508],[0.453351]],[65,6,[-0.10848],[1.137351]]],[71,22,[60,6,[-0.047692],[-0.927993]],[28,10,[-0.617559],[0.672174]]],[71,24,[42,5,[0.098388],[-0.870749]],[28,10,[-0.551505],[0.652708]]],[18,13,[62,6,[-0.915944],[0.188535]],[28,11,[-0.560036],[0.531197]]],[49,26,[13,11,[0.212094],[-0.789825]],[82,26,[0.176147],[1.402714]]],[46,18,[21,11,[0.021154],[-0.923138]],[66,4,[-0.287496],[0.913775]]],[61,18,[1,25,[-0.94502],[-0.096829]],[42,15,[0.927593],[-0.46477]]],[41,22,[65,5,[-0.893049],[0.35088]],[24,6,[-0.936599],[0.70511]]],[24,14,[16,7,[0.114987],[-0.87292]],[46,18,[-0.633921],[0.591878]]],[41,22,[65,5,[-0.814752],[0.724798]],[13,11,[1.22111],[0.027041]]],[57,2,[82,25,[-0.487101],[0.373455]],[26,22,[0.031331],[1.738641]]],[18,13,[62,6,[-0.903723],[0.232577]],[59,2,[-0.749737],[0.485988]]],[41,27,[46,28,[-0.685464],[0.397482]],[5,29,[0.825595],[-0.896541]]],[46,18,[56,9,[0.214542],[-0.914541]],[18,12,[-0.834584],[0.542028]]],[26,21,[46,25,[-0.784798],[0.15622]],[42,14,[1.081694],[-0.409284]]],[29,18,[61,18,[-0.308241],[0.571548]],[-0.875328]],[24,14,[53,30,[-0.727117],[0.424104]],[79,24,[-0.137086],[0.901408]]],[41,22,[65,5,[-0.723767],[0.280951]],[78,9,[-0.749627],[0.534816]]],[59,3,[56,0,[0.649544],[-0.83913]],[24,6,[-0.835155],[0.579954]]],[18,13,[62,6,[-0.881279],[0.203512]],[26,24,[-0.088416],[0.718274]]],[8,10,[-0.884027],[29,18,[0.352723],[-0.846671]]],[54,24,[78,2,[0.689011],[-0.779697]],[2,30,[0.340929],[-0.803723]]],[65,3,[26,21,[-0.722981],[0.14336]],[28,10,[-0.622151],[0.666688]]],[46,26,[8,28,[-0.570431],[0.310823]],[18,14,[-0.731144],[0.721919]]],[18,12,[-0.876868],[54,29,[-0.099594],[0.694521]]],[24,14,[53,30,[-0.765111],[0.437533]],[65,6,[-0.067369],[0.850882]]],[29,18,[13,11,[0.877366],[-0.004131]],[-0.855013]],[24,14,[78,26,[-0.771666],[0.163352]],[65,6,[-0.036774],[0.843812]]],[49,25,[13,11,[0.131245],[-0.928983]],[7,27,[-0.729017],[0.500054]]],[29,18,[64,11,[1.711155],[0.045119]],[-0.842554]],[59,1,[-0.877013],[29,18,[0.37993],[-0.81549]]],[29,18,[39,2,[-0.837644],[0.401036]],[-0.832096]],[28,19,[1,25,[-0.816777],[0.007272]],[79,24,[-0.250663],[0.737954]]],[18,14,[62,6,[-0.87255],[0.232223]],[42,13,[0.42532],[-0.279013]]],[13,23,[60,8,[0.220819],[-0.634599]],[67,24,[-0.271251],[0.941406]]],[62,7,[65,3,[-0.645445],[0.126052]],[43,7,[-0.461395],[1.175404]]],[46,18,[11,9,[0.214408],[-0.881798]],[18,13,[-0.789497],[0.388888]]],[46,18,[78,2,[0.324833],[-0.892811]],[78,21,[-0.23388],[0.517378]]],[28,10,[80,0,[0.518522],[-0.777727]],[59,3,[-0.636528],[0.311224]]],[46,26,[42,7,[0.338876],[-0.60195]],[32,13,[-0.734899],[0.650066]]],[24,18,[82,26,[-0.775674],[-0.019159]],[18,12,[-0.759418],[0.391121]]],[24,6,[26,16,[-0.941821],[0.399564]],[59,1,[-0.831007],[0.258231]]],[66,3,[-0.832258],[46,18,[-0.578517],[0.390327]]],[2,30,[1,27,[-0.136991],[0.614407]],[-0.980969]],[61,18,[3,28,[-0.657937],[0.808022]],[41,20,[-0.344602],[0.527913]]],[24,6,[21,9,[-0.066073],[-0.938253]],[29,18,[0.272215],[-0.774988]]],[59,3,[3,30,[-0.929818],[0.298351]],[29,18,[0.223687],[-0.73655]]],[46,26,[61,20,[-0.787798],[-0.062198]],[2,30,[0.389751],[-0.787744]]],[29,18,[64,11,[1.781622],[0.096133]],[-0.779419]],[24,6,[12,25,[-0.953305],[0.246798]],[41,13,[-0.628137],[0.263399]]],[39,2,[-0.833047],[13,11,[0.624489],[-0.106473]]],[78,21,[16,30,[-0.540555],[1.011631]],[17,4,[-0.57298],[0.666516]]],[18,12,[-0.826177],[2,30,[0.236569],[-0.828802]]],[41,22,[14,9,[-0.840163],[-0.030804]],[13,11,[1.010634],[-0.008293]]],[46,26,[61,20,[-0.925822],[0.087955]],[2,30,[0.548254],[-0.936895]]],[18,13,[-0.826341],[21,4,[1.466547],[0.040993]]],[49,28,[36,4,[-0.402635],[0.617947]],[3,9,[-0.672461],[0.824793]]],[59,2,[10,0,[0.786172],[-0.896539]],[2,30,[0.223264],[-0.903017]]],[54,29,[42,7,[0.385752],[-0.46883]],[49,25,[-0.656527],[0.940618]]],[59,3,[56,0,[0.812419],[-0.91242]],[40,13,[0.640883],[-0.062531]]],[55,1,[-0.861991],[2,30,[0.235564],[-0.796967]]],[29,18,[55,1,[-0.826931],[0.373388]],[-0.779677]],[28,29,[16,30,[-0.244261],[0.72622]],[21,19,[-0.540774],[1.313862]]],[16,30,[51,3,[-0.66965],[0.076642]],[35,2,[-0.461398],[1.273987]]],[59,2,[3,30,[-0.872079],[0.339175]],[55,15,[0.530098],[-0.13024]]],[18,14,[-0.854574],[11,11,[1.302331],[-0.014775]]],[78,21,[79,22,[-0.75164],[-0.041206]],[16,7,[2.095216],[0.076535]]],[54,29,[42,6,[0.479215],[-0.465739]],[2,30,[0.669281],[-0.669809]]],[17,1,[16,30,[-0.677131],[1.025615]],[13,11,[1.338944],[0.010781]]],[46,18,[11,9,[0.522383],[-0.864756]],[66,4,[-0.247955],[0.430629]]],[18,12,[-0.79013],[45,15,[0.66469],[-0.089523]]],[78,21,[16,30,[-0.458442],[0.961544]],[64,22,[0.789661],[-0.185156]]],[5,26,[61,20,[-0.900138],[0.1355]],[2,30,[0.538356],[-0.740181]]],[15,5,[66,0,[0.578634],[-0.857731]],[29,18,[0.216793],[-0.740867]]],[18,12,[-0.79931],[3,4,[-0.757489],[0.236052]]],[13,11,[51,2,[-0.087198],[1.60814]],[81,25,[-0.802831],[0.115906]]],[78,21,[16,30,[-0.556737],[0.691056]],[16,7,[1.409712],[0.094605]]],[49,26,[13,11,[-0.126035],[-0.818264]],[24,7,[-0.535903],[0.473538]]],[24,6,[42,26,[-0.753411],[0.313316]],[37,27,[0.451594],[-0.209957]]],[71,26,[38,14,[0.384713],[-0.279627]],[51,16,[0.947702],[-0.44766]]],[46,18,[66,0,[0.603648],[-0.848624]],[16,4,[1.190787],[-0.012388]]],[16,5,[15,10,[-0.493598],[1.847369]],[79,25,[-0.514604],[0.131504]]],[40,15,[55,1,[-0.783121],[0.493294]],[1,27,[-0.673289],[0.254492]]],[54,29,[51,10,[-0.064547],[-0.925712]],[2,30,[0.759867],[-0.686829]]],[29,18,[64,11,[1.381695],[0.05262]],[-0.743103]],[78,21,[56,9,[0.603176],[-0.347269]],[40,11,[1.293478],[0.037411]]],[41,25,[65,5,[-0.498717],[0.287147]],[26,4,[-0.750613],[0.596409]]],[17,3,[36,4,[-0.736726],[0.332942]],[51,10,[0.632728],[-0.206605]]],[24,6,[12,25,[-0.752244],[0.268447]],[17,3,[-0.278376],[0.380683]]],[26,22,[13,28,[-0.497543],[0.449645]],[14,6,[-0.676792],[0.62274]]],[2,30,[26,22,[-0.11822],[0.456729]],[29,13,[-0.906993],[-0.059403]]],[42,13,[15,14,[-0.392541],[0.54599]],[12,25,[-0.76957],[0.475704]]],[54,29,[15,10,[-0.725439],[0.016482]],[13,23,[-0.695771],[0.914198]]],[2,30,[13,14,[0.481223],[-0.130623]],[-0.911483]],[59,1,[-0.756043],[36,4,[-0.034752],[0.738937]]],[28,8,[80,1,[0.555747],[-0.783364]],[29,18,[0.382885],[-0.69797]]],[15,16,[13,11,[0.461543],[-0.499821]],[46,21,[-0.483507],[0.459912]]],[42,7,[40,1,[-0.729919],[0.520172]],[54,29,[-0.763964],[0.241977]]],[26,22,[17,14,[-0.603185],[0.295321]],[60,10,[1.147703],[-0.008839]]],[2,30,[3,4,[-0.754516],[0.263783]],[29,10,[-0.892585],[-0.078702]]],[26,27,[24,6,[-0.623729],[0.254798]],[6,25,[-0.08665],[-0.913125]]],[13,11,[34,1,[0.93544],[-0.349397]],[7,27,[-0.890449],[0.136639]]],[55,1,[-0.796721],[63,10,[0.98975],[0.017818]]],[24,6,[12,25,[-0.9073],[0.23822]],[28,27,[0.296358],[-0.435562]]],[79,21,[42,7,[0.157647],[-0.698463]],[21,10,[1.329502],[0.137151]]],[41,22,[83,15,[-0.857513],[0.210513]],[78,9,[-0.60058],[0.341545]]],[46,18,[78,2,[0.587764],[-0.849892]],[78,21,[-0.18308],[0.433324]]],[26,22,[21,13,[0.427824],[-0.356507]],[15,10,[-0.28867],[0.757885]]],[24,6,[78,27,[-0.881496],[0.235047]],[29,18,[0.273793],[-0.704429]]],[78,21,[16,30,[-0.382631],[0.746648]],[40,11,[1.112811],[0.091181]]],[26,22,[60,15,[-0.674394],[0.103164]],[60,10,[1.040276],[0.073087]]],[24,6,[78,27,[-0.866554],[0.204651]],[17,1,[-0.201556],[0.42167]]],[28,27,[24,6,[-0.543121],[0.34496]],[13,9,[0.243723],[-0.914848]]],[59,3,[78,9,[0.162937],[-0.833678]],[51,10,[0.426865],[-0.286498]]],[66,3,[-0.762904],[2,30,[0.180254],[-0.743511]]],[29,18,[16,9,[1.179017],[0.079574]],[-0.72526]],[3,4,[-0.778878],[13,11,[0.547889],[-0.168962]]],[24,6,[61,12,[-0.855845],[0.359344]],[83,24,[0.272567],[-0.504315]]],[12,10,[-0.776663],[63,12,[0.999454],[0.001672]]],[46,25,[49,28,[-0.67033],[0.392042]],[66,4,[-0.183953],[0.682895]]],[81,25,[13,11,[0.149812],[-0.95243]],[16,26,[0.393072],[-0.722531]]],[15,10,[7,28,[-0.825953],[0.262175]],[16,19,[0.775791],[-0.089146]]],[2,30,[5,27,[-0.156515],[0.385792]],[-0.886767]],[15,14,[71,25,[-0.761929],[0.534058]],[16,19,[0.98648],[-0.057111]]],[2,30,[26,28,[0.225096],[-0.492257]],[29,10,[-0.846832],[-0.073859]]],[2,30,[18,12,[-0.736127],[0.102017]],[-0.875024]],[78,21,[46,29,[-0.470994],[0.232785]],[16,7,[1.216345],[0.021095]]],[40,10,[51,3,[-0.48354],[0.816638]],[79,16,[-0.985052],[-0.104525]]],[61,18,[66,4,[-0.823091],[0.167165]],[56,9,[1.131385],[0.04681]]],[18,12,[-0.745319],[63,10,[1.125454],[0.004588]]],[32,13,[78,2,[0.497666],[-0.852881]],[32,19,[0.716824],[-0.096638]]],[3,4,[-0.751305],[60,8,[0.911659],[-0.002187]]],[78,21,[16,30,[-0.431784],[0.711747]],[46,25,[-0.160182],[0.66911]]],[46,18,[47,7,[0.8177],[-0.830993]],[3,13,[0.602371],[-0.073729]]],[16,30,[17,2,[-0.642775],[0.147253]],[35,2,[-0.406632],[1.148236]]],[18,14,[-0.784423],[69,8,[1.430103],[0.016867]]],[17,1,[16,30,[-0.660724],[0.726294]],[12,16,[1.024853],[0.009625]]],[54,29,[3,13,[0.143073],[-0.555437]],[28,26,[0.658942],[-0.514817]]],[39,4,[65,5,[-0.85263],[0.320133]],[3,25,[0.181919],[-0.644325]]],[59,2,[3,30,[-0.811552],[0.306416]],[40,15,[0.415458],[-0.158774]]],[63,12,[11,8,[-0.61109],[1.497495]],[46,18,[-0.792249],[0.063921]]],[61,18,[42,22,[-0.630335],[0.556104]],[51,10,[0.347862],[-0.533359]]],[18,12,[-0.72111],[63,10,[1.400564],[0.011644]]],[60,24,[54,29,[-0.044136],[0.611357]],[15,14,[0.045512],[-0.829373]]],[32,19,[51,2,[-0.049886],[1.27722]],[13,23,[-0.553618],[0.205975]]],[78,21,[3,7,[0.276735],[-0.434341]],[40,11,[0.916139],[-0.059571]]],[12,10,[-0.739027],[24,6,[-0.517146],[0.262895]]],[59,3,[11,26,[-0.836387],[0.116341]],[15,11,[-0.280962],[0.279671]]],[78,25,[15,14,[-0.59659],[0.019362]],[64,21,[-0.129247],[0.779436]]],[20,12,[-0.782206],[32,17,[0.672966],[-0.126623]]],[63,10,[69,7,[-0.567418],[1.60048]],[5,27,[-0.270799],[0.315689]]],[17,1,[3,10,[0.132005],[-0.878347]],[51,10,[0.645884],[-0.202342]]],[46,18,[-0.835308],[55,1,[-0.748008],[0.21241]]],[26,22,[16,7,[0.64468],[-0.439805]],[26,28,[0.488232],[-0.318535]]],[63,12,[3,17,[1.669112],[-0.399266]],[28,10,[-0.786264],[0.011415]]],[24,29,[29,18,[0.213053],[-0.667012]],[59,5,[-0.105518],[-0.993196]]],[40,3,[-0.795646],[45,10,[0.957396],[-0.094076]]],[79,10,[55,3,[0.372445],[-0.917383]],[46,13,[-0.641946],[0.210469]]],[39,4,[65,4,[-0.833716],[0.240792]],[3,4,[-0.706747],[0.22728]]],[44,11,[-0.771365],[19,4,[0.005509],[1.077332]]],[64,22,[29,18,[0.54632],[-0.671931]],[57,2,[-0.673936],[0.043073]]],[32,19,[51,2,[-0.039064],[1.266841]],[81,25,[-0.839731],[0.12004]]],[29,17,[28,3,[-0.719011],[0.108037]],[-0.772857]],[40,3,[-0.799451],[63,10,[0.941002],[-0.12484]]],[17,14,[60,10,[0.516953],[-0.459572]],[60,13,[-0.534496],[0.571048]]],[15,5,[71,25,[-0.891829],[0.248373]],[2,30,[0.312073],[-0.672538]]],[29,17,[42,5,[0.818064],[0.055641]],[-0.773748]],[19,1,[13,27,[-0.379635],[0.352875]],[51,2,[-0.514533],[1.000368]]],[17,2,[37,1,[1.206248],[-0.437852]],[51,6,[1.130183],[-0.008271]]],[3,4,[-0.715777],[32,19,[0.61493],[-0.050988]]],[3,4,[-0.716921],[3,13,[0.431188],[-0.124579]]],[2,30,[3,4,[-0.692954],[0.199304]],[-0.795731]],[29,18,[64,11,[1.29164],[0.034878]],[-0.680497]],[54,29,[42,6,[0.504905],[-0.408965]],[16,26,[0.64117],[-0.596159]]],[17,3,[37,1,[1.15764],[-0.455182]],[51,6,[1.006087],[-0.033284]]],[2,30,[1,27,[-0.132081],[0.528695]],[-0.790931]],[29,18,[64,11,[1.238607],[0.056914]],[-0.653358]],[29,17,[60,4,[1.164981],[-0.024589]],[-0.750516]],[83,22,[15,23,[0.325787],[-0.682365]],[79,24,[-0.83236],[0.210198]]],[49,28,[55,24,[0.040303],[-0.758033]],[3,10,[-0.500073],[0.77779]]],[39,3,[15,1,[0.035337],[-0.747223]],[15,11,[-0.285772],[0.303789]]],[60,8,[13,11,[1.226557],[-0.62101]],[1,25,[-0.633589],[0.105243]]],[60,8,[13,11,[1.0508],[-0.626161]],[1,27,[-0.372573],[0.237741]]],[15,16,[13,9,[0.683959],[-0.432009]],[10,21,[-0.131918],[0.764796]]],[16,9,[12,16,[1.02935],[-0.555011]],[49,28,[-0.361186],[0.362389]]],[59,4,[81,0,[0.832353],[-0.861889]],[32,4,[-0.667744],[0.221138]]],[12,11,[-0.733656],[63,12,[0.973802],[-0.007068]]],[46,18,[66,0,[0.601328],[-0.822218]],[24,6,[-0.647217],[0.136631]]],[78,25,[16,30,[-0.347694],[0.627628]],[78,28,[0.73307],[-0.312405]]],[24,14,[11,11,[0.63951],[-0.749667]],[29,11,[-0.057046],[0.55783]]],[2,30,[17,14,[-0.087485],[0.40537]],[-0.811486]],[55,1,[-0.711104],[63,10,[0.836351],[0.028817]]],[60,10,[26,21,[-0.352123],[0.982387]],[44,23,[-0.60785],[0.118941]]],[83,24,[24,6,[-0.55167],[0.281863]],[12,24,[-0.766459],[0.252136]]],[55,1,[-0.700452],[21,13,[0.627746],[-0.04536]]],[17,1,[61,27,[-0.80846],[0.312393]],[49,28,[-0.069749],[0.734965]]],[1,27,[45,12,[0.571161],[-0.494578]],[2,30,[0.465065],[-0.781832]]],[26,22,[9,11,[0.693667],[-0.379209]],[26,28,[0.73901],[-0.24747]]],[41,22,[66,4,[-0.692907],[0.136699]],[3,13,[0.539858],[-0.092099]]],[78,21,[79,22,[-0.801636],[0.006727]],[40,11,[0.806886],[-0.141499]]],[44,24,[45,10,[0.631757],[-0.45358]],[67,24,[-0.104965],[0.590912]]],[82,25,[63,10,[0.523184],[-0.340655]],[13,21,[-0.511811],[0.664283]]],[41,22,[78,9,[0.615895],[-0.67526]],[41,28,[0.476185],[-0.135736]]],[83,24,[24,6,[-0.861116],[0.242042]],[12,24,[-0.939351],[0.064723]]],[2,30,[55,1,[-0.681924],[0.126911]],[-0.789012]],[3,4,[-0.714799],[29,18,[0.269875],[-0.650965]]],[8,10,[-0.756738],[11,11,[1.018757],[-0.032204]]],[63,9,[-0.744184],[56,9,[1.381564],[-0.011414]]],[24,14,[3,29,[-0.657103],[0.587954]],[60,24,[0.346713],[-0.412621]]],[54,29,[78,4,[0.789456],[-0.382847]],[14,10,[-0.363153],[0.821492]]],[60,24,[26,30,[0.238259],[-0.717308]],[11,26,[-0.834791],[0.203737]]],[17,1,[78,8,[0.84767],[-0.645802]],[12,16,[0.811555],[-0.025932]]],[32,10,[-0.798761],[28,27,[0.238287],[-0.366145]]],[15,10,[7,28,[-0.724207],[0.258422]],[66,3,[-0.59403],[0.345588]]],[60,8,[13,11,[1.076315],[-0.620593]],[8,28,[-0.332185],[0.223136]]],[15,16,[48,13,[-0.836545],[0.082362]],[46,21,[-0.555738],[0.387351]]],[53,27,[81,25,[0.009434],[1.0352]],[78,25,[-0.520716],[0.300534]]],[28,10,[12,25,[-0.759776],[0.435483]],[24,29,[0.334509],[-0.441649]]],[18,13,[-0.689393],[21,10,[0.781251],[0.058334]]],[59,3,[11,26,[-0.766061],[0.379024]],[16,9,[0.87289],[0.047598]]],[63,12,[3,17,[1.303818],[-0.399885]],[60,15,[-0.441429],[0.119071]]],[82,11,[-0.799088],[37,9,[1.134014],[0.020895]]],[28,29,[45,15,[0.280675],[-0.241801]],[21,19,[-0.416667],[0.91163]]],[51,10,[17,1,[-0.177047],[0.401143]],[8,29,[-0.709011],[0.221112]]],[82,25,[42,7,[0.136359],[-0.634417]],[79,8,[-0.560894],[0.504821]]],[55,1,[-0.678199],[29,18,[0.309297],[-0.61323]]],[78,21,[7,21,[0.467297],[-0.275325]],[40,11,[0.929812],[0.094046]]],[15,16,[8,28,[-0.622087],[0.221232]],[37,27,[0.373866],[-0.367589]]],[46,12,[-0.669823],[60,6,[1.089309],[0.024974]]],[26,22,[11,11,[0.54373],[-0.420229]],[26,28,[0.53343],[-0.434052]]],[15,14,[79,27,[-0.705077],[0.180318]],[60,27,[0.301181],[-0.547031]]],[41,27,[3,11,[-0.843694],[0.028044]],[26,18,[-0.286723],[0.49449]]],[32,19,[3,17,[0.765408],[-0.254849]],[13,27,[-0.387443],[0.249798]]],[3,4,[-0.680024],[29,18,[0.237006],[-0.625162]]],[24,26,[3,19,[-0.449933],[0.234963]],[41,28,[0.735327],[-0.240352]]],[54,29,[42,6,[0.254494],[-0.414549]],[79,19,[-0.531151],[0.570583]]],[61,18,[1,25,[-0.840616],[-0.014188]],[60,10,[0.651589],[-0.022958]]],[24,29,[24,6,[-0.511379],[0.285332]],[26,28,[-0.769977],[0.084151]]],[12,16,[51,2,[-0.052427],[1.016689]],[10,29,[-0.598938],[0.43291]]],[32,19,[51,2,[-0.165949],[0.864917]],[13,27,[-0.47211],[0.330856]]],[29,18,[64,11,[1.068105],[0.12303]],[-0.629073]],[17,15,[15,14,[-0.17233],[0.336791]],[78,26,[-0.799799],[0.069423]]],[13,4,[56,4,[0.943519],[-0.67952]],[49,28,[-0.130068],[0.468116]]],[40,26,[55,1,[-0.673512],[0.277813]],[12,25,[-0.640967],[0.550567]]],[24,6,[12,25,[-0.853719],[0.210263]],[79,21,[-0.275169],[0.225295]]],[42,12,[3,12,[0.539484],[-0.092106]],[21,13,[0.561307],[-0.454899]]],[16,30,[17,1,[-0.664659],[0.073487]],[35,2,[-0.269208],[0.94832]]],[63,12,[11,8,[-0.567629],[1.056195]],[13,27,[-0.312781],[0.312674]]],[37,27,[11,8,[-0.579909],[0.225392]],[13,28,[-0.691896],[0.275101]]],[24,14,[69,11,[0.614589],[-0.64161]],[28,26,[0.373344],[-0.170191]]],[61,4,[-0.723278],[54,29,[-0.076217],[0.518089]]],[3,4,[-0.690649],[28,27,[0.172742],[-0.320937]]],[5,27,[69,9,[0.516556],[-0.348746]],[78,10,[-0.327053],[0.63258]]],[18,13,[-0.679275],[21,16,[0.631811],[0.013226]]],[17,1,[16,30,[-0.616991],[0.577267]],[12,16,[0.773754],[-0.046161]]],[67,24,[28,23,[-0.76137],[0.167576]],[14,10,[-0.134752],[0.599869]]],[36,4,[17,2,[-0.600823],[0.047324]],[39,5,[-0.388498],[0.668459]]],[63,9,[-0.724259],[56,9,[1.073157],[-0.023026]]],[79,6,[-0.762548],[17,1,[-0.239655],[0.306025]]],[26,22,[60,15,[-0.631944],[0.061971]],[42,14,[0.38408],[-0.403862]]],[3,4,[-0.667486],[18,12,[-0.616175],[0.181563]]],[45,10,[11,8,[-0.528638],[1.058083]],[46,18,[-0.748223],[0.033788]]],[1,27,[61,20,[-0.521537],[0.115897]],[2,30,[0.614124],[-0.600342]]],[15,5,[3,6,[0.242943],[-0.64642]],[2,30,[0.259444],[-0.735143]]],[41,28,[51,11,[0.422815],[-0.66554]],[78,26,[-0.420372],[0.573708]]],[41,13,[11,26,[-0.791047],[0.08754]],[26,21,[-0.229571],[0.277035]]],[63,12,[3,17,[1.164911],[-0.391402]],[81,25,[-0.469916],[0.192286]]],[55,1,[-0.654615],[40,15,[0.373412],[-0.133247]]],[51,10,[17,2,[-0.195864],[0.435575]],[42,21,[-0.677476],[0.257292]]],[24,26,[46,26,[-0.426553],[0.233532]],[15,10,[-0.396237],[0.811854]]],[26,28,[55,1,[-0.661932],[0.127065]],[3,9,[0.011565],[-0.816997]]],[32,27,[78,2,[0.490313],[-0.464032]],[37,29,[0.249742],[-0.552906]]],[40,15,[32,4,[-0.612772],[0.413596]],[54,29,[-0.579757],[0.329444]]],[24,6,[21,9,[0.284447],[-0.784285]],[29,18,[0.23335],[-0.611331]]],[24,6,[21,9,[0.26284],[-0.814639]],[60,15,[-0.078277],[0.414814]]],[24,29,[60,27,[0.255335],[-0.502398]],[67,17,[0.280719],[-0.775875]]],[81,25,[13,11,[0.142929],[-0.609194]],[45,26,[0.691062],[-0.075686]]],[66,4,[37,15,[0.093697],[-0.730048]],[46,18,[-0.618884],[0.462244]]],[15,18,[79,24,[-0.751495],[0.101419]],[37,27,[0.431312],[-0.598972]]],[3,15,[18,17,[1.09121],[0.05212]],[44,15,[-0.728961],[-0.031831]]],[42,12,[3,11,[0.651787],[-0.095361]],[14,11,[-0.892187],[0.204029]]],[80,2,[13,14,[0.398537],[-0.124022]],[13,9,[-0.919233],[0.088551]]],[42,13,[32,10,[-0.562744],[0.290171]],[21,11,[0.700374],[-0.552355]]],[26,22,[11,11,[0.542603],[-0.50698]],[26,28,[0.389774],[-0.342737]]],[26,22,[60,15,[-0.645624],[0.022492]],[15,10,[-0.37626],[0.402794]]],[55,1,[-0.648235],[29,18,[0.244184],[-0.589722]]],[54,29,[6,28,[0.092204],[-0.733023]],[14,10,[-0.299736],[0.857781]]],[42,6,[78,23,[-0.048012],[0.894228]],[78,12,[0.38983],[-0.401044]]],[46,13,[-0.652774],[3,13,[0.411987],[-0.110221]]],[13,7,[40,5,[0.396305],[-0.629112]],[13,14,[0.835037],[-0.029266]]],[28,27,[8,10,[-0.641777],[0.198662]],[42,6,[0.303234],[-0.804321]]],[41,22,[81,0,[0.75736],[-0.456973]],[78,9,[-0.415975],[0.26271]]],[45,10,[11,8,[-0.506914],[0.894567]],[78,25,[-0.319121],[0.229705]]],[32,19,[13,11,[0.495211],[-0.553416]],[7,27,[-0.815584],[0.073375]]],[7,27,[42,5,[0.256541],[-0.564255]],[28,26,[0.361546],[-0.326993]]],[55,1,[-0.664651],[24,6,[-0.533888],[0.182681]]],[18,13,[-0.638561],[19,1,[-0.025623],[0.481704]]],[14,10,[52,27,[0.055357],[-0.772892]],[60,15,[-0.323603],[0.536332]]],[28,8,[3,29,[-0.723229],[0.454436]],[17,5,[-0.186603],[0.3096]]],[55,1,[-0.650041],[45,10,[0.710265],[0.004938]]],[55,1,[-0.63397],[40,15,[0.387266],[-0.07869]]],[42,13,[32,10,[-0.533021],[0.326631]],[64,17,[0.558128],[-0.494497]]],[46,12,[-0.612424],[16,20,[0.419116],[-0.147298]]],[8,10,[-0.6804],[63,12,[0.77488],[-0.018764]]],[59,7,[60,24,[0.403248],[-0.429758]],[79,26,[-0.649251],[0.111273]]],[51,11,[55,1,[-0.615632],[0.233235]],[41,30,[-0.67306],[0.26408]]],[26,22,[21,13,[0.449623],[-0.348843]],[14,6,[-0.576954],[0.372483]]],[24,29,[1,27,[-0.139513],[0.424278]],[18,13,[0.268684],[-0.841075]]],[8,10,[-0.707996],[63,12,[0.728131],[-0.005277]]],[36,4,[17,3,[-0.411153],[0.109337]],[6,23,[-0.291061],[0.833807]]],[10,29,[51,7,[0.116592],[-0.356246]],[83,6,[-0.192947],[0.849654]]],[17,14,[36,4,[-0.385999],[0.332305]],[56,24,[-0.555772],[0.419817]]],[3,5,[-0.676916],[28,27,[0.268849],[-0.343983]]],[7,28,[15,10,[-0.863705],[-0.020156]],[28,10,[-0.534166],[0.473348]]],[13,5,[78,26,[-0.551059],[0.405897]],[13,14,[0.701279],[-0.078076]]],[32,19,[13,11,[0.455088],[-0.536067]],[13,27,[-0.422048],[0.220157]]],[5,27,[18,23,[0.234899],[-0.493696]],[28,10,[-0.504194],[0.495462]]],[40,15,[32,7,[-0.624266],[0.32841]],[20,29,[-0.411716],[0.147915]]],[32,19,[51,2,[-0.107389],[0.718192]],[79,27,[-0.469182],[0.201442]]],[2,30,[15,6,[-0.382401],[0.21346]],[29,9,[-0.723904],[0.013572]]],[45,12,[3,17,[1.016708],[-0.348941]],[36,4,[-0.221228],[0.328087]]],[17,15,[7,27,[-0.096472],[0.473354]],[8,29,[-0.707381],[0.07658]]],[69,18,[55,21,[-0.015328],[0.950084]],[53,28,[-0.68418],[0.02994]]],[5,27,[29,13,[-0.476595],[0.219477]],[2,30,[0.485317],[-0.575935]]],[46,26,[56,9,[0.521766],[-0.40196]],[78,8,[-0.531303],[0.349633]]],[24,14,[5,26,[-0.808816],[-0.011241]],[16,30,[-0.038035],[0.7515]]],[55,1,[-0.608449],[41,28,[0.305931],[-0.115831]]],[41,30,[3,4,[-0.645226],[0.22433]],[54,29,[-0.797851],[0.036555]]],[16,30,[66,4,[-0.349031],[0.107813]],[35,2,[-0.258605],[0.739835]]],[12,10,[-0.620558],[19,4,[0.014907],[0.668971]]],[24,25,[79,21,[-0.490469],[0.101948]],[24,29,[0.616087],[-0.300343]]],[7,14,[-0.617788],[60,24,[0.208074],[-0.435763]]],[1,27,[61,20,[-0.600725],[0.022004]],[28,26,[0.403944],[-0.480163]]],[24,6,[21,9,[0.266651],[-0.759538]],[61,10,[0.77117],[0.020932]]],[78,21,[3,17,[0.109138],[-0.48481]],[34,1,[0.404103],[-0.409931]]],[16,22,[26,28,[0.266656],[-0.59329]],[36,4,[-0.594514],[0.149199]]],[24,26,[3,19,[-0.435336],[0.117407]],[41,28,[0.575261],[-0.272611]]],[3,4,[-0.638251],[57,2,[-0.029532],[0.633189]]],[26,30,[78,21,[-0.109807],[0.296512]],[-0.72423]],[17,14,[36,4,[-0.418399],[0.26569]],[60,13,[-0.395917],[0.521742]]],[80,2,[40,27,[0.358989],[-0.318105]],[3,7,[0.218255],[-0.743268]]],[37,27,[34,1,[0.283931],[-0.33575]],[14,12,[-0.781951],[0.11187]]],[32,19,[51,2,[-0.09295],[0.633266]],[13,23,[-0.742289],[0.015644]]],[79,21,[78,2,[0.373616],[-0.451104]],[21,10,[1.047997],[0.022562]]],[81,25,[45,15,[-0.033471],[-0.794384]],[32,29,[0.322574],[-0.591105]]],[78,23,[45,10,[0.497099],[-0.364618]],[5,28,[0.507159],[-0.353657]]],[79,21,[15,18,[-0.701737],[0.086764]],[21,10,[1.037155],[0.071285]]],[17,3,[16,30,[-0.684241],[0.495138]],[51,6,[0.63534],[-0.016662]]],[19,7,[2,30,[0.13388],[-0.558973]],[-0.588601]],[60,24,[46,10,[-0.545119],[0.288089]],[11,26,[-0.725804],[0.10216]]],[41,22,[81,0,[0.751861],[-0.523421]],[64,21,[-0.231938],[0.294713]]],[78,21,[16,30,[-0.302481],[0.479486]],[42,13,[0.556273],[-0.147457]]],[54,29,[15,18,[-0.382705],[0.118948]],[2,30,[0.497072],[-0.491047]]],[26,28,[24,6,[-0.588412],[0.131951]],[6,25,[0.001267],[-0.880919]]],[5,27,[18,23,[0.162979],[-0.508622]],[26,4,[-0.556628],[0.332458]]],[81,25,[32,19,[0.130268],[-0.610403]],[45,26,[0.494874],[-0.176416]]],[78,12,[3,21,[0.560212],[-0.434775]],[42,6,[0.347122],[-0.35394]]]];

main();
