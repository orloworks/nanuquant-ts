/** Seasonal decomposition and event windows adapted from gs-quant. See NOTICE. */

import { MetricsError } from '../exceptions';
import type { CalendarEvent, EventCalendar } from './eventCalendars';
import { calendarDay } from './timeseries';
import { mean } from './utils';
import { validateBenchmarkMatch, validateReturns } from './validation';

const DAY_MS = 86_400_000;

export type SeasonalFrequency = 'week' | 'month' | 'quarter' | 'year';
export type SeasonalModel = 'additive' | 'multiplicative';

export interface SeasonalOptions {
  /** Number of observations per cycle. If omitted, infer from dates and frequency. */
  period?: number;
  dates?: readonly Date[];
  frequency?: SeasonalFrequency;
  method?: SeasonalModel;
}

const DAILY_PERIODS = new Map<SeasonalFrequency, number>([
  ['week', 7], ['month', 30], ['quarter', 91], ['year', 365],
]);

function observationDays(dates: readonly Date[], length: number): number[] {
  if (dates.length !== length) {
    throw new MetricsError('dates must have the same length as the values');
  }
  const days = dates.map(calendarDay);
  if (days.some((day, i) => i > 0 && day <= days[i - 1])) {
    throw new MetricsError('dates must be sorted with one observation per UTC calendar day');
  }
  return days;
}

function isWeekday(day: number): boolean {
  const weekday = new Date(day * DAY_MS).getUTCDay();
  return weekday > 0 && weekday < 6;
}

function inferGrid(
  days: number[], frequency: SeasonalFrequency, dailyPeriod: number,
): { period: number; grid: number[] } {
  if (days.length < 2) throw new MetricsError('series must have two complete cycles');
  const gaps = days.slice(1).map((day, i) => day - days[i]);
  const dates = days.map((day) => new Date(day * DAY_MS));
  const months = dates.map((date) => date.getUTCFullYear() * 12 + date.getUTCMonth());
  const monthSteps = months.slice(1).map((month, i) => month - months[i]);
  const sameDay = dates.every((date) => date.getUTCDate() === dates[0].getUTCDate());
  const monthEnd = days.every((day) => new Date((day + 1) * DAY_MS).getUTCDate() === 1);

  let compatible: Partial<Record<SeasonalFrequency, number>>;
  if ((sameDay || monthEnd) && monthSteps.every((step) => step === 1)) {
    compatible = { quarter: 3, year: 12 };
  } else if ((sameDay || monthEnd) && monthSteps.every((step) => step === 3)) {
    compatible = { year: 4 };
  } else if (gaps.every((gap) => gap === 7)) {
    compatible = { month: 4, quarter: 13, year: 52 };
  } else if (gaps.every((gap) => gap <= 7)) {
    const end = days[days.length - 1];
    const weekdaysOnly = frequency === 'week' && end - days[0] >= 7 && days.every(isWeekday);
    const grid: number[] = [];
    for (let day = days[0]; day <= end; day++) {
      if (!weekdaysOnly || isWeekday(day)) grid.push(day);
    }
    return { period: weekdaysOnly ? 5 : dailyPeriod, grid };
  } else {
    throw new MetricsError('cannot infer a supported cadence; supply period explicitly');
  }

  const period = compatible[frequency];
  if (period === undefined) {
    throw new MetricsError(`${frequency} cycle is incompatible with the observation cadence`);
  }
  return { period, grid: days };
}

function decompose(values: number[], options: SeasonalOptions, adjusted: boolean): number[] {
  const { dates, frequency = 'year', method = 'additive' } = options;
  const dailyPeriod = DAILY_PERIODS.get(frequency);
  if (dailyPeriod === undefined) throw new MetricsError('invalid seasonal frequency');
  if (method !== 'additive' && method !== 'multiplicative') {
    throw new MetricsError('method must be additive or multiplicative');
  }
  const multiplicative = method === 'multiplicative';
  let series = validateReturns(values, { allowEmpty: true, dropNaN: false });
  if (series.some((value) => !Number.isFinite(value) || (multiplicative && value <= 0))) {
    throw new MetricsError('values must be finite and, for the multiplicative model, positive');
  }

  const days = dates === undefined ? undefined : observationDays(dates, series.length);
  let { period } = options;
  let positions: number[] | undefined;
  if (period === undefined) {
    if (days === undefined) {
      throw new MetricsError('supply either a period or dates for period inference');
    }
    const inferred = inferGrid(days, frequency, dailyPeriod);
    period = inferred.period;
    if (inferred.grid.length !== days.length) {
      const observedPositions: number[] = [];
      let source = -1;
      series = inferred.grid.map((day, i) => {
        if (day === days[source + 1]) {
          observedPositions.push(i);
          source++;
        }
        return values[source];
      });
      positions = observedPositions;
    }
  }
  if (!Number.isInteger(period) || period < 2) {
    throw new MetricsError('period must be an integer of at least 2');
  }
  if (series.length < 2 * period) throw new MetricsError('series must have two complete cycles');

  const result = new Array<number>(series.length).fill(NaN);
  const half = Math.floor(period / 2);
  const even = period % 2 === 0;
  const baseline = series[0];
  let total = 0;
  for (let i = 0; i < period; i++) total += series[i] - baseline;
  for (let i = half; i < series.length - half; i++) {
    const start = i - half;
    const difference = start + period < series.length ? series[start + period] - series[start] : 0;
    // For an even period, average the two equally distant moving averages.
    const correction = even ? difference / 2 : 0;
    result[i] = baseline + (total + correction) / period;
    total += difference;
  }

  if (adjusted) {
    const sums = new Array<number>(period).fill(0);
    const counts = new Array<number>(period).fill(0);
    for (let i = half; i < series.length - half; i++) {
      sums[i % period] += multiplicative ? series[i] / result[i] : series[i] - result[i];
      counts[i % period]++;
    }
    const phases = sums.map((total, i) => total / counts[i]);
    const center = mean(phases);
    for (let i = half; i < series.length - half; i++) {
      const phase = phases[i % period];
      result[i] = multiplicative ? series[i] / (phase / center) : series[i] - (phase - center);
    }
  }
  return positions === undefined ? result : positions.map((i) => result[i]);
}

/** Remove the seasonal component, keeping NaN edges from the centered filter. */
export function seasonallyAdjusted(values: number[], options: SeasonalOptions): number[] {
  return decompose(values, options, true);
}

/** Centered moving-average trend. The filter uses future observations. */
export function trend(values: number[], options: SeasonalOptions): number[] {
  return decompose(values, options, false);
}

export interface EventStudyOptions {
  /** Expected returns on the same dates, or zero if omitted. */
  benchmark?: number[];
  before?: number;
  after?: number;
}

export interface EventStudyRow {
  eventDate: Date;
  matchedDate: Date;
  date: Date;
  offset: number;
  abnormalReturn: number;
  cumulativeAbnormalReturn: number;
}

export interface CalendarEventStudyRow extends EventStudyRow {
  eventLabel: string;
  eventSymbol: string | null;
  eventAfterClose: boolean;
  eventSourceUrl: string | null;
}

interface StudyEvent {
  day: number;
  metadata?: CalendarEvent;
}

function calendarEvents(calendar: EventCalendar): StudyEvent[] {
  const events = new Map<string, { day: number; metadata: CalendarEvent }>();
  for (const metadata of calendar.events) {
    const day = calendarDay(metadata.date);
    const key = JSON.stringify([day, metadata.label, metadata.symbol || '', metadata.afterClose ?? false]);
    if (!events.has(key)) events.set(key, { day, metadata });
  }
  const compare = (a: string, b: string) => Number(a > b) - Number(a < b);
  return [...events.values()].sort((a, b) => (
    a.day - b.day
    || Number(a.metadata.afterClose ?? false) - Number(b.metadata.afterClose ?? false)
    || compare(a.metadata.label, b.metadata.label)
    || compare(a.metadata.symbol ?? '', b.metadata.symbol ?? '')
  ));
}

function firstEligibleObservation(days: number[], event: number, afterClose: boolean): number {
  let first = 0;
  let last = days.length;
  while (first < last) {
    const middle = Math.floor((first + last) / 2);
    const day = days[middle];
    if (day < event || (afterClose && day === event)) first = middle + 1;
    else last = middle;
  }
  return first;
}

/** Return one row per observation per event, with calendar metadata for calendar inputs. */
export function eventStudy(
  returns: number[],
  dates: readonly Date[],
  eventDates: EventCalendar,
  options?: EventStudyOptions,
): CalendarEventStudyRow[];
export function eventStudy(
  returns: number[],
  dates: readonly Date[],
  eventDates: readonly Date[],
  options?: EventStudyOptions,
): EventStudyRow[];
export function eventStudy(
  returns: number[],
  dates: readonly Date[],
  eventDates: readonly Date[] | EventCalendar,
  options?: EventStudyOptions,
): EventStudyRow[];
export function eventStudy(
  returns: number[],
  dates: readonly Date[],
  eventDates: readonly Date[] | EventCalendar,
  options: EventStudyOptions = {},
): EventStudyRow[] {
  const { benchmark, before = 14, after = 14 } = options;
  if (![before, after].every((window) => Number.isSafeInteger(window) && window >= 0)) {
    throw new MetricsError('before and after must be non-negative integers');
  }
  const values = validateReturns(returns, { allowEmpty: true, dropNaN: false });
  const days = observationDays(dates, values.length);
  const events: StudyEvent[] = 'events' in eventDates
    ? calendarEvents(eventDates)
    : [...new Set(eventDates.map(calendarDay))].sort((a, b) => a - b).map((day) => ({ day }));
  if (benchmark !== undefined) {
    validateBenchmarkMatch(values, benchmark);
    const expected = validateReturns(benchmark, { allowEmpty: true, dropNaN: false });
    for (let i = 0; i < values.length; i++) values[i] -= expected[i];
  }

  const rows: EventStudyRow[] = [];
  for (const { day, metadata } of events) {
    if (days.length === 0 || day < days[0] || day > days[days.length - 1]) continue;
    let center = firstEligibleObservation(days, day, metadata?.afterClose ?? false);
    if (center === days.length) continue;
    if (metadata === undefined && center > 0 && day - days[center - 1] <= days[center] - day) {
      center--;
    }
    const start = Math.max(0, center - before);
    const end = Math.min(days.length, center + after + 1);
    let cumulativeAbnormalReturn = 0;
    for (let i = start; i < end; i++) {
      const abnormalReturn = Number.isFinite(values[i]) ? values[i] : NaN;
      cumulativeAbnormalReturn += abnormalReturn;
      const row = {
        eventDate: new Date(day * DAY_MS),
        matchedDate: new Date(days[center] * DAY_MS),
        date: new Date(days[i] * DAY_MS),
        offset: i - center,
        abnormalReturn,
        cumulativeAbnormalReturn,
      };
      if (metadata === undefined) {
        rows.push(row);
      } else {
        const calendarRow: CalendarEventStudyRow = {
          ...row,
          eventLabel: metadata.label,
          eventSymbol: metadata.symbol ?? null,
          eventAfterClose: metadata.afterClose ?? false,
          eventSourceUrl: metadata.sourceUrl ?? null,
        };
        rows.push(calendarRow);
      }
    }
  }
  return rows;
}
