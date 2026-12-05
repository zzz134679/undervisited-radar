// Undervisited Radar: rank the games most likely to pass 100,000 visits in the
// 30 days after the snapshot.
//
// How it works, in brief:
//  - A game can only break out if its visits are under 25,000, and it needs
//    (100,000 - visits) / 30 more visits a day, on average, over the next
//    month. So every game is scored by a projection: how many visits will it
//    collect in the next 30 days, compared with how many it needs?
//  - The projection starts from the game's current daily level (the median
//    of its last three live days) and grows it at the game's own trend: a
//    log-linear fit over its daily visits. One-day spikes are removed first,
//    together with the few days their tail inflates, because a spike that
//    fades is the classic false positive here.
//  - The trend is shrunk towards zero by its own standard error, so a
//    four-day launch with a steep-looking slope is not trusted the way a
//    fourteen-day steady climb is. Staying power (favorites per visit and
//    session length) nudges the score, and games released over 100 days ago
//    never break out in the practice data, so they are left out.
//  - The whole platform's drift tells us the kind of week: in a week where
//    nothing broke out the platform drifts down and even the best games look
//    weak, so the answer is the empty list. Otherwise the list holds the
//    games whose projection clears a bar that depends on the kind of week:
//    viral weeks have many breakouts, quiet weeks only a few.
//
// The entry reads every `<id>.in` file in the input directory and writes
// `<id>.out` for it in the output directory. It takes no arguments and uses
// no network, no randomness and no clock, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const FORECAST_DAYS = 30;
const MAX_PICKS = 10;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// The days a game has actually been live, with one-day spikes and the days
// their fading tail inflates marked as unusable for the trend.
function cleanDays(game: Game): { day: number; visits: number }[] {
  const daily = game.daily_visits;
  const liveCount = Math.min(daily.length, Math.max(1, game.days_since_release));
  const live = daily.slice(daily.length - liveCount);
  const unusable = new Array<boolean>(live.length).fill(false);
  for (let i = 0; i < live.length; i++) {
    const before = live.slice(Math.max(0, i - 3), i);
    const after = live.slice(i + 1, Math.min(live.length, i + 4));
    const beforeMed = before.length > 0 ? median(before) : null;
    const afterMed = after.length > 0 ? median(after) : null;
    const nearby =
      beforeMed !== null && afterMed !== null
        ? Math.min(beforeMed, afterMed)
        : (beforeMed ?? afterMed ?? 0);
    if (live[i] > 3 * Math.max(1, nearby) && live[i] > 200) {
      // A spike: ignore it and the days after it until visits fall back
      // under twice the level the game had before the spike.
      const base = beforeMed !== null ? beforeMed : afterMed;
      for (let j = i; j < live.length; j++) {
        if (j > i && live[j] < 2 * Math.max(1, base)) break;
        unusable[j] = true;
      }
    }
  }
  const clean: { day: number; visits: number }[] = [];
  for (let i = 0; i < live.length; i++) {
    if (!unusable[i]) clean.push({ day: i, visits: live[i] });
  }
  // Too little left to fit a trend on: fall back to the raw days.
  if (clean.length < 3) return live.map((visits, day) => ({ day, visits }));
  return clean;
}

type Features = {
  level: number;
  slope: number;
  slopeSe: number;
  cleanDays: number;
  liveDays: number;
  favRatio: number;
  sessionMin: number;
};

function featuresOf(game: Game): Features {
  const clean = cleanDays(game);
  const level = median(clean.slice(-3).map((p) => p.visits));
  let slope = 0;
  let slopeSe = 0.2;
  if (clean.length >= 4) {
    const xs = clean.map((p) => p.day);
    const ys = clean.map((p) => Math.log(p.visits + 1));
    const meanX = mean(xs);
    const meanY = mean(ys);
    let num = 0;
    let den = 0;
    for (let k = 0; k < xs.length; k++) {
      num += (xs[k] - meanX) * (ys[k] - meanY);
      den += (xs[k] - meanX) ** 2;
    }
    slope = den > 0 ? num / den : 0;
    let residual = 0;
    for (let k = 0; k < xs.length; k++) {
      const r = ys[k] - (meanY + slope * (xs[k] - meanX));
      residual += r * r;
    }
    const variance = residual / Math.max(1, xs.length - 2);
    slopeSe = den > 0 ? Math.sqrt(variance / den) : 0.2;
  }
  slope = Math.max(-0.05, Math.min(0.3, slope));
  return {
    level,
    slope,
    slopeSe,
    cleanDays: clean.length,
    liveDays: Math.min(game.daily_visits.length, Math.max(1, game.days_since_release)),
    favRatio: game.favorites / Math.max(1, game.visits),
    sessionMin: game.avg_session_min,
  };
}

// Projected visits over the next 30 days, as a multiple of what the game
// still needs to reach 100,000.
function projectedRatio(game: Game): number {
  const f = featuresOf(game);
  const needPerDay = (BREAKOUT_VISITS - game.visits) / FORECAST_DAYS;
  // Trust the trend only as far as its own standard error allows, and
  // shrink it a little more the fewer clean days support it.
  const trustedSlope = Math.max(0, f.slope - 0.5 * f.slopeSe);
  let growth = trustedSlope * (f.cleanDays / (f.cleanDays + 2));
  growth = Math.max(-0.05, Math.min(0.25, growth));
  let total = 0;
  let today = f.level;
  let todayGrowth = growth;
  for (let t = 0; t < FORECAST_DAYS; t++) {
    total += today;
    today *= 1 + todayGrowth;
    todayGrowth *= 0.98; // growth fades a little each day
  }
  let ratio = total / (needPerDay * FORECAST_DAYS);
  // Staying power: games whose visits turn into favorites, and that hold
  // players for longer sessions, keep growing longer.
  ratio *=
    (0.8 + 0.3 * Math.min(1, f.favRatio / 0.09)) *
    (0.85 + 0.3 * Math.min(1, f.sessionMin / 20));
  // A game with four days of history or fewer has barely shown anything:
  // its steep slope is mostly noise.
  if (f.liveDays <= 4) ratio *= 0.35;
  return ratio;
}

// The platform's drift over the snapshot's two weeks, from every game's
// daily visits, and the median trend of the established games.
function weekDrift(games: Game[]): { platformRatio: number; establishedSlope: number } {
  const totals = new Array<number>(14).fill(0);
  for (const game of games) {
    game.daily_visits.forEach((v, i) => {
      totals[i] += v;
    });
  }
  const platformRatio =
    (totals[11] + totals[12] + totals[13]) / 3 /
    Math.max(1, (totals[0] + totals[1] + totals[2]) / 3);
  const established = games.filter((g) => g.visits >= ELIGIBLE_VISITS);
  const slopes = established.map((g) => {
    const xs = g.daily_visits.map((_, i) => i);
    const ys = g.daily_visits.map((v) => Math.log(v + 1));
    const meanX = mean(xs);
    const meanY = mean(ys);
    let num = 0;
    let den = 0;
    for (let k = 0; k < xs.length; k++) {
      num += (xs[k] - meanX) * (ys[k] - meanY);
      den += (xs[k] - meanX) ** 2;
    }
    return den > 0 ? num / den : 0;
  });
  return { platformRatio, establishedSlope: median(slopes) };
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const drift = weekDrift(games);
  // A week where nothing broke out is slower and weaker still: the whole
  // platform drifts down. Any pick in such a week scores zero, so pick none.
  if (drift.platformRatio < 1.08 && drift.establishedSlope < -0.015) return [];

  const eligible = games.filter(
    (g) => g.visits < ELIGIBLE_VISITS && g.days_since_release < 100,
  );
  const scored = eligible
    .map((g) => ({ id: g.id, score: projectedRatio(g) }))
    .sort((a, b) => b.score - a.score);

  // Viral weeks break many games out, so the bar is lower and the list
  // longer; quiet weeks break only two or three out, so only the strongest
  // few are worth naming.
  const bar =
    drift.platformRatio >= 1.45 ? 0.7 : drift.platformRatio >= 1.28 ? 0.8 : 1.0;
  let picks = scored
    .filter((s) => s.score >= bar)
    .slice(0, MAX_PICKS)
    .map((s) => s.id);

  // A snapshot with almost nothing eligible: take the single best shot if
  // it looks at all like a breakout.
  if (picks.length === 0 && eligible.length <= 3 && scored.length > 0 && scored[0].score >= 0.4) {
    picks = [scored[0].id];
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
      // A snapshot we cannot read cannot be ranked; an empty list at least
      // stays a valid answer.
      picks = [];
    }
    writeFileSync(outFile, JSON.stringify({ ranked: picks }));
  }
}

main();
