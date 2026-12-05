// Undervisited Radar: rank the games most likely to pass 100,000 visits in
// the 30 days after the snapshot.
//
// The ranking is a forecast, not a popularity contest. For each eligible
// game (under 25,000 visits) we project its next 30 days from what the
// snapshot shows, and compare that projection with the visits it still
// needs:
//
//  - Starting level: the median of its last three usable days. A single
//    day's spike is stripped out first, together with the days its fading
//    tail inflates, because a spike that fades is the classic false
//    positive here.
//  - Growth: a log-linear fit over the usable days, trusted only as far
//    as its own standard error allows, and faded a little each day, since
//    no launch keeps its opening pace for a month. The projection is the
//    sum of the next 30 days at that fading rate.
//  - Momentum: how the last seven days compare with the first seven.
//    Games still speeding up keep growing; games already slowing down
//    rarely turn around.
//  - Staying power: the share of visits that became favorites, and the
//    session length. The simulation's own notes say staying power shows
//    in exactly these two numbers, and the practice data agrees: games
//    under 2% favorites almost never break out, while long sessions with
//    high favorites are the ones that keep climbing. Both are weighted
//    much more strongly than a first draft would.
//  - Age: a game released four days ago or less has barely shown anything,
//    so its projection is discounted hard; a game older than two months
//    never broke out in any practice week, so it is left out entirely.
//
// The week itself matters. The platform's drift and the trend of the
// established games tell us the kind of week: a viral week breaks many
// games out, a quiet week only two or three, and a week where nothing
// broke out drifts down with weak games throughout, so the answer is the
// empty list (any pick in such a week scores zero). The list is capped by
// the kind of week, because a pick past the number of breakouts only
// grows the denominator the score is divided by.
//
// The entry reads every `<id>.in` file in the input directory and writes
// `<id>.out` for it in the output directory. It takes no arguments and
// uses no network, no randomness and no clock, so two runs write
// identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const VISITS_CAP = 25000;
const BREAKOUT_AT = 100000;
const HORIZON_DAYS = 30;
const MAX_AGE_DAYS = 61;

// How many picks a week of each kind is worth naming, and the weakest
// projection that may be named in it.
const PICK_LIMIT = { viral: 10, normal: 5, quiet: 3 } as const;
const PICK_BAR = { viral: 0.7, normal: 0.8, quiet: 1.0 } as const;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type DayPoint = { day: number; visits: number };

function middle(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function average(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function clamp(value: number, low: number, high: number): number {
  return Math.max(low, Math.min(high, value));
}

// The days a game has actually been live, with spike days and their
// fading tails taken out.
function usableDays(game: Game): DayPoint[] {
  const daily = game.daily_visits;
  const liveCount = Math.min(daily.length, Math.max(1, game.days_since_release));
  const live = daily.slice(daily.length - liveCount);
  const spoiled = new Array<boolean>(live.length).fill(false);
  for (let i = 0; i < live.length; i++) {
    const before = live.slice(Math.max(0, i - 3), i);
    const after = live.slice(i + 1, Math.min(live.length, i + 4));
    const beforeMiddle = before.length > 0 ? middle(before) : null;
    const afterMiddle = after.length > 0 ? middle(after) : null;
    const nearby =
      beforeMiddle !== null && afterMiddle !== null
        ? Math.min(beforeMiddle, afterMiddle)
        : (beforeMiddle ?? afterMiddle ?? 0);
    if (live[i] > 3 * Math.max(1, nearby) && live[i] > 200) {
      const base = beforeMiddle !== null ? beforeMiddle : afterMiddle;
      for (let j = i; j < live.length; j++) {
        if (j > i && live[j] < 2 * Math.max(1, base)) break;
        spoiled[j] = true;
      }
    }
  }
  const kept: DayPoint[] = [];
  for (let i = 0; i < live.length; i++) {
    if (!spoiled[i]) kept.push({ day: i, visits: live[i] });
  }
  // Too little left to learn from: fall back to the raw days.
  if (kept.length < 3) return live.map((visits, day) => ({ day, visits }));
  return kept;
}

// A game's trend: the slope of log visits over its usable days, and how
// precisely that slope is known.
function trend(days: DayPoint[]): { slope: number; slopeError: number } {
  if (days.length < 4) return { slope: 0, slopeError: 0.2 };
  const xs = days.map((p) => p.day);
  const ys = days.map((p) => Math.log(p.visits + 1));
  const meanX = average(xs);
  const meanY = average(ys);
  let numerator = 0;
  let denominator = 0;
  for (let k = 0; k < xs.length; k++) {
    numerator += (xs[k] - meanX) * (ys[k] - meanY);
    denominator += (xs[k] - meanX) ** 2;
  }
  const slope = denominator > 0 ? numerator / denominator : 0;
  let squaredResidual = 0;
  for (let k = 0; k < xs.length; k++) {
    const residual = ys[k] - (meanY + slope * (xs[k] - meanX));
    squaredResidual += residual * residual;
  }
  const variance = squaredResidual / Math.max(1, xs.length - 2);
  const slopeError = denominator > 0 ? Math.sqrt(variance / denominator) : 0.2;
  return { slope, slopeError };
}

// Projected visits over the next month, as a multiple of what the game
// still needs to reach 100,000.
function forecastMultiple(game: Game): number {
  const days = usableDays(game);
  const liveDays = Math.min(
    game.daily_visits.length,
    Math.max(1, game.days_since_release),
  );
  const level = middle(days.slice(-3).map((p) => p.visits));
  const { slope, slopeError } = trend(days);
  const trustedSlope = Math.max(0, clamp(slope, -0.05, 0.3) - 0.5 * slopeError);
  let growth = clamp(
    trustedSlope * (days.length / (days.length + 2)),
    -0.05,
    0.25,
  );
  let projected = 0;
  let today = level;
  let todaysGrowth = growth;
  for (let t = 0; t < HORIZON_DAYS; t++) {
    projected += today;
    today *= 1 + todaysGrowth;
    todaysGrowth *= 0.98; // growth fades a little each day
  }
  const needPerDay = (BREAKOUT_AT - game.visits) / HORIZON_DAYS;
  let multiple = projected / (needPerDay * HORIZON_DAYS);

  // Momentum: the last week against the first week. Speeding up helps,
  // slowing down hurts, and the effect is capped either way.
  const raw = game.daily_visits.slice(game.daily_visits.length - liveDays);
  const lastWeek = raw.slice(-7).reduce((a, b) => a + b, 0);
  const firstWeek = raw.slice(0, 7).reduce((a, b) => a + b, 0);
  const weekRatio = firstWeek > 0 ? lastWeek / firstWeek : 1;
  const momentum =
    0.85 +
    0.35 * clamp((weekRatio - 1) / 2, 0, 1) -
    (weekRatio < 1 ? 0.3 * (1 - weekRatio) : 0);

  // Staying power: favorites per visit and session length. Both are
  // strong in the practice data, so both move the forecast a lot.
  const favoriteShare = game.favorites / Math.max(1, game.visits);
  const favoriteFactor = 0.8 + 0.3 * Math.min(1, favoriteShare / 0.09);
  const sessionFactor =
    0.6 + 0.8 * Math.min(1, game.avg_session_min / 20);

  multiple *= momentum * favoriteFactor * sessionFactor;

  // Four days of history or fewer is barely a signal: discount hard.
  if (liveDays <= 4) multiple *= 0.35;
  return multiple;
}

type WeekKind = 'viral' | 'normal' | 'quiet' | 'none';

// Read the kind of week off the whole snapshot: how the platform's total
// daily visits drifted over the two weeks, and the median trend of the
// established games (25,000 visits or more). The established trend is
// the sharper of the two: viral weeks lift it well clear of zero, quiet
// weeks leave it near zero, and no-breakout weeks push it down.
function classifyWeek(games: Game[]): WeekKind {
  const totals = new Array<number>(14).fill(0);
  for (const game of games) {
    game.daily_visits.forEach((v, i) => {
      totals[i] += v;
    });
  }
  const platformDrift =
    (totals[11] + totals[12] + totals[13]) / 3 /
    Math.max(1, (totals[0] + totals[1] + totals[2]) / 3);
  const established = games.filter((g) => g.visits >= VISITS_CAP);
  const establishedSlopes = established.map((g) => trend(
    g.daily_visits.map((visits, day) => ({ day, visits })),
  ).slope);
  const establishedTrend = middle(establishedSlopes);
  if (platformDrift < 1.08 && establishedTrend < -0.015) return 'none';
  if (establishedTrend >= 0.015) return 'viral';
  if (platformDrift >= 1.28 || establishedTrend >= 0) return 'normal';
  return 'quiet';
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const kind = classifyWeek(games);
  // A week where nothing broke out: any pick scores zero, so pick none.
  if (kind === 'none') return [];

  const eligible = games.filter(
    (g) => g.visits < VISITS_CAP && g.days_since_release < MAX_AGE_DAYS,
  );
  const ranked = eligible
    .map((g) => ({ id: g.id, score: forecastMultiple(g) }))
    .sort((a, b) => b.score - a.score);

  let picks = ranked
    .filter((s) => s.score >= PICK_BAR[kind])
    .slice(0, PICK_LIMIT[kind])
    .map((s) => s.id);

  // A snapshot with almost nothing eligible: take the single best shot if
  // it looks at all like a breakout.
  if (
    picks.length === 0 &&
    eligible.length <= 3 &&
    ranked.length > 0 &&
    ranked[0].score >= 0.4
  ) {
    picks = [ranked[0].id];
  }
  return picks;
}

function main(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const files = readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith('.in'))
    .sort();
  for (const file of files) {
    const outFile = join(OUTPUT_DIR, file.replace(/\.in$/, '.out'));
    let picks: string[] = [];
    try {
      const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
      picks = rank(snapshot);
    } catch {
      // A snapshot we cannot read cannot be ranked; an empty list at
      // least stays a valid answer.
      picks = [];
    }
    writeFileSync(outFile, JSON.stringify({ ranked: picks }));
  }
}

main();
