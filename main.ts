// Undervisited Radar — which small Roblox games will pass 100,000 visits
// in the 30 days after the snapshot?
//
// The entry is a forecaster. A snapshot shows each game as it stands
// today; the program has to guess which ones are about to take off.
// For every game still under 25,000 visits it builds a 30-day forecast
// from the fourteen daily counts in the snapshot and asks: does the
// forecast carry the game the rest of the way to 100,000?
//
// What goes into the forecast:
//
//   * A starting level. The median of the last three clean days. Days
//     ruined by a one-day spike are thrown out first, along with the
//     days the spike's fading tail still inflates, because a spike that
//     fades is the classic false alarm in this data.
//   * A growth rate. A log-linear fit through the clean days, trusted
//     only as far as its own standard error warrants, and faded a little
//     every day — no launch holds its opening pace for a month. The
//     forecast is the sum of the next thirty days at that fading rate.
//   * Momentum. The last seven clean days against the first seven clean
//     days. A game still speeding up is likely to keep going; one
//     already slowing down rarely turns around. Momentum is read off
//     the cleaned days, the same days the level and the trend use, so
//     a spike day cannot inflate or deflate it.
//   * Staying power. The share of visits that became favorites, and the
//     average session length. In the practice weeks, games with almost
//     no favorites almost never break out, while long sessions with high
//     favorites are the ones that keep climbing.
//   * Age. A game with four days of history or fewer has barely shown
//     anything, so its forecast is discounted hard. A game older than
//     two months never broke out in any practice week, so it is left
//     out entirely.
//
// The week itself is part of the answer. The platform's overall drift
// and the trend of the established games (25,000 visits or more) say
// what kind of week this is: viral weeks break many games out, quiet
// weeks only two or three, and a week where nothing broke out drifts
// down with weak games throughout — there the answer is the empty
// list, because any pick in such a week scores zero. The established
// trend is read off the established games' cleaned days too, so one
// big game's spike day cannot tilt the week's classification. The list
// is capped by the kind of week, since a pick past the number of
// breakouts only grows the denominator the score is divided by.
//
// The entry takes no arguments and uses no network, no randomness and
// no clock, so two runs write identical bytes. It reads every `<id>.in`
// in the input directory and writes `<id>.out` for it in the output
// directory.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ELIGIBLE_BELOW = 25000;
const BREAKOUT_TOTAL = 100000;
const FORECAST_DAYS = 30;
const OLDEST_AGE = 61;

// How many picks a week of each kind is worth naming, and the weakest
// forecast multiple that may be named in it.
const LIMITS = { viral: 10, normal: 5, quiet: 3 } as const;
const BARS = { viral: 0.7, normal: 0.8, quiet: 1.0 } as const;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Sample {
  t: number;
  v: number;
}

function median(nums: number[]): number {
  if (nums.length === 0) return 0;
  const ordered = [...nums].sort((a, b) => a - b);
  return ordered[Math.floor(ordered.length / 2)];
}

function mean(nums: number[]): number {
  if (nums.length === 0) return 0;
  let total = 0;
  for (const n of nums) total += n;
  return total / nums.length;
}

function clampNum(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// The days a game has actually been live, with spike days and their
// fading tails taken out. Falls back to the raw days when too little
// would be left to learn from.
function cleanedSeries(game: Game): { samples: Sample[]; liveDays: number } {
  const daily = game.daily_visits;
  const liveDays = Math.min(daily.length, Math.max(1, game.days_since_release));
  const live = daily.slice(daily.length - liveDays);
  const bad = new Array<boolean>(live.length).fill(false);
  for (let i = 0; i < live.length; i++) {
    const before = live.slice(Math.max(0, i - 3), i);
    const after = live.slice(i + 1, Math.min(live.length, i + 4));
    const beforeMed = before.length > 0 ? median(before) : null;
    const afterMed = after.length > 0 ? median(after) : null;
    const neighbour =
      beforeMed !== null && afterMed !== null
        ? Math.min(beforeMed, afterMed)
        : (beforeMed ?? afterMed ?? 0);
    if (live[i] > 3 * Math.max(1, neighbour) && live[i] > 200) {
      const base = beforeMed !== null ? beforeMed : (afterMed ?? 0);
      for (let j = i; j < live.length; j++) {
        if (j > i && live[j] < 2 * Math.max(1, base)) break;
        bad[j] = true;
      }
    }
  }
  const samples: Sample[] = [];
  for (let i = 0; i < live.length; i++) {
    if (!bad[i]) samples.push({ t: i, v: live[i] });
  }
  if (samples.length < 3) {
    return { samples: live.map((v, t) => ({ t, v })), liveDays };
  }
  return { samples, liveDays };
}

// A game's trend: the slope of log visits over its clean days, and how
// precisely that slope is known.
function logTrend(samples: Sample[]): { slope: number; error: number } {
  if (samples.length < 4) return { slope: 0, error: 0.2 };
  const xs = samples.map((s) => s.t);
  const ys = samples.map((s) => Math.log(s.v + 1));
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let k = 0; k < xs.length; k++) {
    num += (xs[k] - mx) * (ys[k] - my);
    den += (xs[k] - mx) ** 2;
  }
  const slope = den > 0 ? num / den : 0;
  let ssr = 0;
  for (let k = 0; k < xs.length; k++) {
    const r = ys[k] - (my + slope * (xs[k] - mx));
    ssr += r * r;
  }
  const variance = ssr / Math.max(1, xs.length - 2);
  const error = den > 0 ? Math.sqrt(variance / den) : 0.2;
  return { slope, error };
}

// Projected visits over the next month, as a multiple of what the game
// still needs to reach 100,000: the median of the last three clean days
// as the starting level, grown at the trend (trusted only as far as its
// own standard error warrants) and faded a little every day.
function forecastMultiple(game: Game, samples: Sample[]): number {
  const level = median(samples.slice(-3).map((s) => s.v));
  const { slope, error } = logTrend(samples);
  const trusted = Math.max(0, clampNum(slope, -0.05, 0.3) - 0.5 * error);
  const dailyGrowth = clampNum(
    trusted * (samples.length / (samples.length + 2)),
    -0.05,
    0.25,
  );
  let projected = 0;
  let today = level;
  let growth = dailyGrowth;
  for (let d = 0; d < FORECAST_DAYS; d++) {
    projected += today;
    today *= 1 + growth;
    growth *= 0.98; // growth fades a little each day
  }
  const need = (BREAKOUT_TOTAL - game.visits) / FORECAST_DAYS;
  return projected / (need * FORECAST_DAYS);
}

// Momentum: the last seven clean days against the first seven clean
// days. Speeding up helps, slowing down hurts, and the effect is
// capped either way.
function momentumFactor(samples: Sample[]): number {
  const vals = samples.map((s) => s.v);
  const lastWeek = vals.slice(-7).reduce((a, b) => a + b, 0);
  const firstWeek = vals.slice(0, 7).reduce((a, b) => a + b, 0);
  const ratio = firstWeek > 0 ? lastWeek / firstWeek : 1;
  return (
    0.85 +
    0.35 * clampNum((ratio - 1) / 2, 0, 1) -
    (ratio < 1 ? 0.3 * (1 - ratio) : 0)
  );
}

// Staying power: favorites per visit and session length. Both are
// strong in the practice data, so both move the forecast a lot.
function stayingPowerFactor(game: Game): number {
  const favShare = game.favorites / Math.max(1, game.visits);
  const favFactor = 0.8 + 0.3 * Math.min(1, favShare / 0.09);
  const sessionFactor = 0.6 + 0.8 * Math.min(1, game.avg_session_min / 20);
  return favFactor * sessionFactor;
}

// A game's forecast multiple: projection times momentum times staying
// power, with a hard discount for four days of history or fewer.
function breakoutMultiple(game: Game): number {
  const { samples, liveDays } = cleanedSeries(game);
  let multiple = forecastMultiple(game, samples);
  multiple *= momentumFactor(samples) * stayingPowerFactor(game);
  if (liveDays <= 4) multiple *= 0.35;
  return multiple;
}

type WeekType = 'viral' | 'normal' | 'quiet' | 'none';

// Week-classification thresholds, tuned on the practice weeks: the
// established trend separates viral (>= 0.015) from the rest, and a
// week is a no-breakout week only when the platform drifts down
// (< 1.08) while the established trend is clearly negative (< -0.015).
const NONE_DRIFT_MAX = 1.08;
const NONE_TREND_MAX = -0.015;
const VIRAL_TREND_MIN = 0.015;
const NORMAL_DRIFT_MIN = 1.28;

// Read the kind of week off the whole snapshot: how the platform's total
// daily visits drifted over the two weeks, and the median trend of the
// established games (25,000 visits or more). The established trend is
// the sharper of the two: viral weeks lift it well clear of zero, quiet
// weeks leave it near zero, and no-breakout weeks push it down.
function weekType(games: Game[]): WeekType {
  const totals = new Array<number>(14).fill(0);
  for (const g of games) {
    g.daily_visits.forEach((v, i) => {
      totals[i] += v;
    });
  }
  // A snapshot with no visits anywhere is a week where nothing broke
  // out by definition; say so directly instead of letting the drift
  // arithmetic land on 'normal' by accident. (No game can score here
  // anyway: every forecast multiple is zero.)
  if (totals.every((t) => t === 0)) return 'none';
  const drift =
    ((totals[11] + totals[12] + totals[13]) / 3) /
    Math.max(1, (totals[0] + totals[1] + totals[2]) / 3);
  const big = games.filter((g) => g.visits >= ELIGIBLE_BELOW);
  // Trend off the established games' cleaned days, as for the games
  // themselves: a single spike day in one big game should not tilt
  // the week's classification. With no established games at all there
  // is no trend to read, so it is zero and the drift decides alone.
  const slopes = big.map((g) => logTrend(cleanedSeries(g).samples).slope);
  const bigTrend = big.length > 0 ? median(slopes) : 0;
  if (drift < NONE_DRIFT_MAX && bigTrend < NONE_TREND_MAX) return 'none';
  if (bigTrend >= VIRAL_TREND_MIN) return 'viral';
  if (drift >= NORMAL_DRIFT_MIN || bigTrend >= 0) return 'normal';
  return 'quiet';
}

function pickIds(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const kind = weekType(games);
  // A week where nothing broke out: any pick scores zero, so pick none.
  if (kind === 'none') return [];

  const candidates = games.filter(
    (g) => g.visits < ELIGIBLE_BELOW && g.days_since_release < OLDEST_AGE,
  );
  const scored = candidates
    .map((g) => ({ id: g.id, value: breakoutMultiple(g) }))
    .sort((a, b) => b.value - a.value);

  let picks = scored
    .filter((s) => s.value >= BARS[kind])
    .slice(0, LIMITS[kind])
    .map((s) => s.id);

  // A snapshot with almost nothing eligible: take the single best shot
  // if it looks at all like a breakout.
  if (
    picks.length === 0 &&
    candidates.length <= 3 &&
    scored.length > 0 &&
    scored[0].value >= 0.4
  ) {
    picks = [scored[0].id];
  }
  return picks;
}

function run(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const inputs = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith('.in'))
    .sort();
  for (const file of inputs) {
    const outPath = join(OUTPUT_DIR, file.replace(/\.in$/, '.out'));
    let picks: string[] = [];
    try {
      const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
      picks = pickIds(snapshot);
    } catch {
      // A snapshot we cannot read cannot be ranked; an empty list at
      // least stays a valid answer.
      picks = [];
    }
    writeFileSync(outPath, JSON.stringify({ ranked: picks }));
  }
}

run();
