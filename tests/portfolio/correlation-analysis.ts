/**
 * Correlation Haircut Deep Analysis
 *
 * Walk-forward analysis showing when and how correlation haircuts trigger,
 * with full math breakdown at each rebalance point.
 *
 * Run: COMPOSER_KEY_ID=xxx COMPOSER_SECRET=yyy npx tsx tests/portfolio/correlation-analysis.ts
 */

import { computeCorrelationMultipliers, type PairCorrelationResult } from '../../src/portfolio/correlationReducer';
import { computeTrustMultiplier } from '../../src/portfolio/trustHaircut';
import { correlation, downsideCorrelation } from '../../src/core/correlation';
import { comp } from '../../src/core/returns';
import { volatility } from '../../src/core/risk';
import { inverseVolatility } from '../../src/portfolio/allocation';

// ── Config ──

const STRATEGIES = [
  { id: 'a2FTgQdArvAvioBC5Yx4', name: 'A' },
  { id: 'OaJMmWnA5SKb512Bll50', name: 'B' },
  { id: 'CLEoU6uK1W8Vh1efWRT2', name: 'C' },
  { id: 'lRo0hDRjeHcHOpPniQa0', name: 'D' },
];

const COMPOSER_BASE_URL = 'https://api.composer.trade/api/v0.1';
const MS_PER_DAY = 86400000;

function epochDayToDate(ed: number): string {
  return new Date(ed * MS_PER_DAY).toISOString().slice(0, 10);
}

async function fetchBacktest(id: string, creds: { keyId: string; secret: string }) {
  const resp = await fetch(`${COMPOSER_BASE_URL}/symphonies/${id}/backtest`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key-id': creds.keyId,
      Authorization: `Bearer ${creds.secret}`,
    },
    body: JSON.stringify({
      capital: 100000, start_date: '2020-01-01',
      end_date: new Date().toISOString().slice(0, 10),
      slippage_percent: 0, spread_markup: 0,
      apply_reg_fee: false, apply_taf_fee: false,
      apply_subscription: 'none', backtest_version: 'v2', broker: 'alpaca',
    }),
  });
  if (!resp.ok) throw new Error(`Fetch ${id}: ${resp.status}`);
  const raw = (await resp.json()) as Record<string, unknown>;
  const dvm = raw.dvm_capital as Record<string, Record<string, number>>;
  const cap = dvm[id];
  const days = Object.keys(cap).map(Number).filter(n => !isNaN(n)).sort((a, b) => a - b);
  return days.map(ed => ({ date: epochDayToDate(ed), value: cap[String(ed)] }))
    .filter(v => Number.isFinite(v.value) && v.value > 0);
}

function curveToReturns(vals: { date: string; value: number }[]) {
  const dates: string[] = [];
  const returns: number[] = [];
  for (let i = 1; i < vals.length; i++) {
    if (vals[i - 1].value > 0) {
      dates.push(vals[i].date);
      returns.push((vals[i].value - vals[i - 1].value) / vals[i - 1].value);
    }
  }
  return { dates, returns };
}

function align(series: { dates: string[]; returns: number[] }[]) {
  const maps = series.map(s => {
    const m = new Map<string, number>();
    s.dates.forEach((d, i) => m.set(d, s.returns[i]));
    return m;
  });
  let common = [...maps[0].keys()];
  for (let i = 1; i < maps.length; i++) {
    const s = new Set(maps[i].keys());
    common = common.filter(d => s.has(d));
  }
  common.sort();
  return { dates: common, aligned: maps.map(m => common.map(d => m.get(d)!)) };
}

function fmt(n: number, d = 4): string { return n.toFixed(d); }
function pct(n: number): string { return (n * 100).toFixed(2) + '%'; }
function pad(s: string, w: number): string { return s.padEnd(w); }
function rpad(s: string, w: number): string { return s.padStart(w); }

// ── Main ──

async function main() {
  const keyId = process.env.COMPOSER_KEY_ID;
  const secret = process.env.COMPOSER_SECRET;
  if (!keyId || !secret) { console.error('Set COMPOSER_KEY_ID and COMPOSER_SECRET'); process.exit(1); }

  console.log('Fetching strategy data from Composer...\n');
  const raw = await Promise.all(STRATEGIES.map(s => fetchBacktest(s.id, { keyId, secret })));
  const series = raw.map(curveToReturns);
  const { dates, aligned } = align(series);
  const n = STRATEGIES.length;
  const T = dates.length;

  console.log(`Strategies: ${STRATEGIES.map(s => s.name).join(', ')}`);
  console.log(`Date range: ${dates[0]} → ${dates[T - 1]} (${T} trading days)\n`);

  // ═══════════════════════════════════════════════
  // SECTION 1: Full-period static correlation matrix
  // ═══════════════════════════════════════════════
  console.log('═'.repeat(70));
  console.log('SECTION 1: FULL-PERIOD CORRELATION MATRIX');
  console.log('═'.repeat(70));

  console.log('\nPearson (full-period):');
  const header = '       ' + STRATEGIES.map(s => rpad(s.name, 8)).join('');
  console.log(header);
  for (let i = 0; i < n; i++) {
    let row = pad(STRATEGIES[i].name, 7);
    for (let j = 0; j < n; j++) {
      if (j <= i) row += rpad(i === j ? '1.0000' : fmt(correlation(aligned[i], aligned[j])), 8);
      else row += rpad('', 8);
    }
    console.log(row);
  }

  console.log('\nDownside correlation (joint negative days):');
  console.log(header);
  for (let i = 0; i < n; i++) {
    let row = pad(STRATEGIES[i].name, 7);
    for (let j = 0; j < n; j++) {
      if (j <= i) {
        const ds = i === j ? 1 : downsideCorrelation(aligned[i], aligned[j]);
        row += rpad(Number.isNaN(ds) ? 'NaN' : fmt(ds), 8);
      } else {
        row += rpad('', 8);
      }
    }
    console.log(row);
  }

  // ═══════════════════════════════════════════════
  // SECTION 2: Full-period correlation haircut breakdown
  // ═══════════════════════════════════════════════
  console.log('\n' + '═'.repeat(70));
  console.log('SECTION 2: FULL-PERIOD CORRELATION HAIRCUT (default tiers)');
  console.log('═'.repeat(70));

  const fullResult = computeCorrelationMultipliers(aligned, 'default', 63);

  console.log('\nPairwise breakdown:');
  console.log('  Pair     │ Static ρ │ Downside ρ │ Effective ρ │ Trend Prem │ Adjusted ρ │ Penalty');
  console.log('  ─────────┼──────────┼────────────┼─────────────┼────────────┼────────────┼────────');
  for (const p of fullResult.pairs) {
    const si = STRATEGIES[p.strategy1].name;
    const sj = STRATEGIES[p.strategy2].name;
    console.log(`  ${pad(si + '-' + sj, 9)}│ ${rpad(fmt(p.staticRho), 8)} │ ${rpad(fmt(p.downsideRho), 10)} │ ${rpad(fmt(p.effectiveRho), 11)} │ ${rpad(fmt(p.trendPremium, 6), 10)} │ ${rpad(fmt(p.adjustedRho), 10)} │ ${pct(p.penalty)}`);
  }

  console.log('\nPer-strategy multipliers (1 - mean_penalty, floor 0.10):');
  for (let i = 0; i < n; i++) {
    const myPairs = fullResult.pairs.filter(p => p.strategy1 === i || p.strategy2 === i);
    const penalties = myPairs.map(p => p.penalty);
    const meanP = penalties.reduce((a, b) => a + b, 0) / penalties.length;
    const mult = fullResult.corrMultipliers[i];
    console.log(`  ${STRATEGIES[i].name}: pairs=[${penalties.map(p => pct(p)).join(', ')}]  mean_penalty=${pct(meanP)}  multiplier=${fmt(mult)}`);
  }

  console.log('\nDefault tier schedule:');
  console.log('  ρ ≤ 0.30 → 0% penalty (no cut)');
  console.log('  ρ = 0.50 → 10% penalty');
  console.log('  ρ = 0.70 → 25% penalty');
  console.log('  ρ = 0.85 → 40% penalty');
  console.log('  ρ = 1.00 → 60% penalty');

  // ═══════════════════════════════════════════════
  // SECTION 3: Walk-forward — correlation at each rebalance point
  // ═══════════════════════════════════════════════
  console.log('\n' + '═'.repeat(70));
  console.log('SECTION 3: WALK-FORWARD CORRELATION AT EACH REBALANCE POINT');
  console.log('═'.repeat(70));
  console.log('Config: lookback=30d, rebalance=weekly (every 5 trading days)');
  console.log('Showing: date, effective ρ for each pair, per-strategy multiplier\n');

  const LOOKBACK = 30;
  const PERIOD = 5;
  const rebalancePoints: {
    day: number;
    date: string;
    pairs: PairCorrelationResult[];
    multipliers: number[];
  }[] = [];

  for (let t = LOOKBACK; t < T; t += PERIOD) {
    const windowStart = t - LOOKBACK;
    const window = aligned.map(s => s.slice(windowStart, t));
    const result = computeCorrelationMultipliers(window, 'default', Math.min(63, LOOKBACK));
    rebalancePoints.push({
      day: t,
      date: dates[t],
      pairs: result.pairs,
      multipliers: result.corrMultipliers,
    });
  }

  // Print compact table header
  const pairLabels = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    pairLabels.push(`${STRATEGIES[i].name}-${STRATEGIES[j].name}`);
  }
  const multLabels = STRATEGIES.map(s => `m(${s.name})`);

  console.log(`  ${'Date'.padEnd(12)}│ ${pairLabels.map(l => rpad(l, 7)).join(' ')} │ ${multLabels.map(l => rpad(l, 7)).join(' ')}`);
  console.log('  ' + '─'.repeat(12) + '┼' + '─'.repeat(pairLabels.length * 8 + 1) + '┼' + '─'.repeat(multLabels.length * 8));

  // Print every 4th rebalance (~monthly) for readability
  for (let idx = 0; idx < rebalancePoints.length; idx += 4) {
    const rp = rebalancePoints[idx];
    const pairVals = rp.pairs.map(p => rpad(fmt(p.effectiveRho, 3), 7)).join(' ');
    const multVals = rp.multipliers.map(m => rpad(fmt(m, 3), 7)).join(' ');
    console.log(`  ${pad(rp.date, 12)}│ ${pairVals} │ ${multVals}`);
  }

  // ═══════════════════════════════════════════════
  // SECTION 4: Highlight high-correlation events
  // ═══════════════════════════════════════════════
  console.log('\n' + '═'.repeat(70));
  console.log('SECTION 4: HIGH-CORRELATION EVENTS (effective ρ > 0.7)');
  console.log('═'.repeat(70));

  let eventCount = 0;
  for (const rp of rebalancePoints) {
    const hotPairs = rp.pairs.filter(p => p.effectiveRho > 0.7);
    if (hotPairs.length === 0) continue;
    eventCount++;

    console.log(`\n  ${rp.date} (day ${rp.day}):`);
    for (const p of hotPairs) {
      const si = STRATEGIES[p.strategy1].name;
      const sj = STRATEGIES[p.strategy2].name;
      console.log(`    ${si}-${sj}: static ρ=${fmt(p.staticRho)} downside ρ=${fmt(p.downsideRho)} → effective ρ=${fmt(p.effectiveRho)}`);
      console.log(`           trend premium=${fmt(p.trendPremium, 6)} → adjusted ρ=${fmt(p.adjustedRho)} → penalty=${pct(p.penalty)}`);

      // Show the tier interpolation math
      const rho = p.adjustedRho;
      const tiers = [
        { rho: 0.0, penalty: 0.00 }, { rho: 0.3, penalty: 0.00 },
        { rho: 0.5, penalty: 0.10 }, { rho: 0.7, penalty: 0.25 },
        { rho: 0.85, penalty: 0.40 }, { rho: 1.0, penalty: 0.60 },
      ];
      for (let k = 1; k < tiers.length; k++) {
        if (rho <= tiers[k].rho) {
          const lo = tiers[k - 1];
          const hi = tiers[k];
          const t = (rho - lo.rho) / (hi.rho - lo.rho);
          console.log(`           interpolation: ρ=${fmt(rho)} in [${fmt(lo.rho)}, ${fmt(hi.rho)}]`);
          console.log(`             t = (${fmt(rho)} - ${fmt(lo.rho)}) / (${fmt(hi.rho)} - ${fmt(lo.rho)}) = ${fmt(t)}`);
          console.log(`             penalty = ${pct(lo.penalty)} + ${fmt(t)} × (${pct(hi.penalty)} - ${pct(lo.penalty)}) = ${pct(p.penalty)}`);
          break;
        }
      }
    }

    console.log(`    → Multipliers: [${rp.multipliers.map((m, i) => `${STRATEGIES[i].name}=${fmt(m)}`).join(', ')}]`);
  }

  console.log(`\n  Total rebalance points: ${rebalancePoints.length}, high-correlation events: ${eventCount} (${pct(eventCount / rebalancePoints.length)})\n`);

  // ═══════════════════════════════════════════════
  // SECTION 5: Weight impact — before vs after correlation cut
  // ═══════════════════════════════════════════════
  console.log('═'.repeat(70));
  console.log('SECTION 5: WEIGHT IMPACT — INV-VOL BEFORE vs AFTER CORRELATION CUT');
  console.log('═'.repeat(70));
  console.log('Showing every 4th rebalance (~monthly). Weights sum to 1 after renorm.\n');

  console.log(`  ${'Date'.padEnd(12)}│ ${'Inv-Vol Weights'.padEnd(36)}│ ${'After Corr Cut'.padEnd(36)}│ ${'Δ (abs)'.padEnd(10)}`);
  console.log('  ' + '─'.repeat(12) + '┼' + '─'.repeat(36) + '┼' + '─'.repeat(36) + '┼' + '─'.repeat(10));

  for (let idx = 0; idx < rebalancePoints.length; idx += 4) {
    const rp = rebalancePoints[idx];
    const windowStart = rp.day - LOOKBACK;
    const window = aligned.map(s => s.slice(windowStart, rp.day));

    // Inverse-vol weights
    const vols = window.map(s => volatility(s));
    const ivWeights = inverseVolatility(vols);

    // Apply correlation multipliers
    const adjusted = ivWeights.map((w, i) => w * rp.multipliers[i]);
    const adjTotal = adjusted.reduce((a, b) => a + b, 0);
    const afterCorr = adjTotal > 0 ? adjusted.map(w => w / adjTotal) : adjusted;

    const delta = ivWeights.reduce((sum, w, i) => sum + Math.abs(w - afterCorr[i]), 0);

    const ivStr = ivWeights.map((w, i) => `${STRATEGIES[i].name}:${pct(w)}`).join(' ');
    const acStr = afterCorr.map((w, i) => `${STRATEGIES[i].name}:${pct(w)}`).join(' ');

    console.log(`  ${pad(rp.date, 12)}│ ${pad(ivStr, 36)}│ ${pad(acStr, 36)}│ ${pct(delta)}`);
  }

  // ═══════════════════════════════════════════════
  // SECTION 6: Regime analysis — correlation through market stress
  // ═══════════════════════════════════════════════
  console.log('\n' + '═'.repeat(70));
  console.log('SECTION 6: REGIME ANALYSIS — CORRELATION THROUGH MARKET STRESS');
  console.log('═'.repeat(70));

  // Find the max drawdown period and examine correlation there
  let peak = 1, equity = 1, maxDD = 0, peakDay = 0, troughDay = 0;
  const eqWeights = new Array(n).fill(1 / n);
  const portReturns: number[] = [];
  for (let t = 0; t < T; t++) {
    let r = 0;
    for (let i = 0; i < n; i++) r += eqWeights[i] * aligned[i][t];
    portReturns.push(r);
    equity *= (1 + r);
    if (equity > peak) { peak = equity; peakDay = t; }
    const dd = (peak - equity) / peak;
    if (dd > maxDD) { maxDD = dd; troughDay = t; }
  }

  console.log(`\nMax drawdown: ${pct(maxDD)} from ${dates[peakDay]} (day ${peakDay}) to ${dates[troughDay]} (day ${troughDay})`);

  // Correlation in the drawdown window
  const ddWindow = aligned.map(s => s.slice(peakDay, troughDay + 1));
  if (ddWindow[0].length >= 10) {
    const ddCorr = computeCorrelationMultipliers(ddWindow, 'default', Math.min(63, ddWindow[0].length));
    console.log(`Correlation during drawdown (${ddWindow[0].length} days):`);
    for (const p of ddCorr.pairs) {
      const si = STRATEGIES[p.strategy1].name;
      const sj = STRATEGIES[p.strategy2].name;
      console.log(`  ${si}-${sj}: effective ρ=${fmt(p.effectiveRho)}  penalty=${pct(p.penalty)}`);
    }
    console.log(`  Multipliers: [${ddCorr.corrMultipliers.map((m, i) => `${STRATEGIES[i].name}=${fmt(m)}`).join(', ')}]`);
  }

  // Correlation in a calm period (middle of dataset)
  const calmStart = Math.floor(T * 0.4);
  const calmEnd = calmStart + 63;
  const calmWindow = aligned.map(s => s.slice(calmStart, calmEnd));
  const calmCorr = computeCorrelationMultipliers(calmWindow, 'default', 63);
  console.log(`\nCorrelation during calm period ${dates[calmStart]}–${dates[calmEnd]} (63 days):`);
  for (const p of calmCorr.pairs) {
    const si = STRATEGIES[p.strategy1].name;
    const sj = STRATEGIES[p.strategy2].name;
    console.log(`  ${si}-${sj}: effective ρ=${fmt(p.effectiveRho)}  penalty=${pct(p.penalty)}`);
  }
  console.log(`  Multipliers: [${calmCorr.corrMultipliers.map((m, i) => `${STRATEGIES[i].name}=${fmt(m)}`).join(', ')}]`);

  // ═══════════════════════════════════════════════
  // SECTION 7: Tier set comparison
  // ═══════════════════════════════════════════════
  console.log('\n' + '═'.repeat(70));
  console.log('SECTION 7: TIER SET COMPARISON (lenient vs default vs strict)');
  console.log('═'.repeat(70));

  for (const tier of ['lenient', 'default', 'strict'] as const) {
    const result = computeCorrelationMultipliers(aligned, tier, 63);
    const avgMult = result.corrMultipliers.reduce((a, b) => a + b, 0) / n;
    console.log(`\n  ${tier.toUpperCase()}:`);
    console.log(`    Multipliers: [${result.corrMultipliers.map((m, i) => `${STRATEGIES[i].name}=${fmt(m)}`).join(', ')}]`);
    console.log(`    Avg multiplier: ${fmt(avgMult)} (1.0 = no cuts, lower = more aggressive)`);
    for (const p of result.pairs) {
      const si = STRATEGIES[p.strategy1].name;
      const sj = STRATEGIES[p.strategy2].name;
      console.log(`    ${si}-${sj}: adj ρ=${fmt(p.adjustedRho)} → penalty=${pct(p.penalty)}`);
    }
  }

  console.log('\nDone.\n');
}

main().catch(e => { console.error(e); process.exit(1); });
