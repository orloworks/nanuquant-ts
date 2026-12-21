import { describe, expect, it, vi } from 'vitest';

import {
  earningsCalendar,
  eventStudy,
  exponentialSpreadVolatility,
  exponentialVolatility,
  fomcCalendar,
  fetchEventCalendar,
  seasonallyAdjusted,
  trend,
  winsorize,
} from '../src';

function expectNear(actual: number[], expected: number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, i) => {
    if (Number.isNaN(value)) expect(actual[i]).toBeNaN();
    else expect(actual[i]).toBeCloseTo(value, 12);
  });
}

describe('gs-quant timeseries ports', () => {
  it('winsorizes at sample standard deviations and preserves missing positions', () => {
    const values = [-10, 0, NaN, 0, 0, 10];
    expectNear(winsorize(values, 1), [-Math.sqrt(50), 0, NaN, 0, 0, Math.sqrt(50)]);
    expect(values[0]).toBe(-10);
    expect(winsorize([NaN, 10], 0)).toEqual([NaN, 10]);
    expect(winsorize([])).toEqual([]);
    expect(() => winsorize(values, -1)).toThrow('limit');
    expect(() => winsorize([Infinity])).toThrow('finite');
  });

  it.each([3, 4])('recovers the additive trend with a centered period of %i', (period) => {
    const values = Array.from({ length: 5 * period }, (_, i) => (
      20 + i * 0.5 + i % period - (period - 1) / 2
    ));
    const half = Math.floor(period / 2);
    const expected = values.map((_, i) => (i < half || i >= values.length - half ? NaN : 20 + i * 0.5));
    expectNear(trend(values, { period }), expected);
    expectNear(seasonallyAdjusted(values, { period }), expected);
  });

  it('infers monthly cadence and removes multiplicative seasonality', () => {
    const dates = Array.from({ length: 9 }, (_, i) => new Date(Date.UTC(2025, i, 1)));
    const values = [50, 100, 150, 50, 100, 150, 50, 100, 150];
    expectNear(seasonallyAdjusted(values, { dates, frequency: 'quarter', method: 'multiplicative' }),
      [NaN, 100, 100, 100, 100, 100, 100, 100, NaN]);
    expect(() => trend(values, { dates, frequency: 'week' })).toThrow('incompatible');
    expect(() => trend(values, { period: 5 })).toThrow('two complete cycles');
    expect(() => seasonallyAdjusted(values.map((v) => v - 50), { period: 3, method: 'multiplicative' }))
      .toThrow('positive');
  });

  it('fills a missing weekday for inference while returning results on input rows', () => {
    const days = Array.from({ length: 19 }, (_, i) => i).filter((i) => i % 7 < 5);
    const positions = Array.from({ length: 15 }, (_, i) => i).filter((i) => i !== 5);
    const dates = positions.map((i) => new Date(Date.UTC(2025, 0, 6 + days[i])));
    const values = positions.map((i) => i + 1);
    const filled = Array.from({ length: 15 }, (_, i) => (i === 5 ? 5 : i + 1));
    const expected = trend(filled, { period: 5 });
    expectNear(trend(values, { dates, frequency: 'week' }), positions.map((i) => expected[i]));
  });

  it('uses bias-corrected EW volatility and the prior estimate across gaps', () => {
    const spread = [-2, 0, -2, NaN, 4, 8, 11];
    const options = { beta: 0.75, periodsPerYear: 1 };
    // pandas ewm(alpha=0.25, adjust=False).std() applied to consecutive changes.
    expectNear(exponentialSpreadVolatility(spread, options), [
      NaN, NaN, 2.8284271247461903, 2.8284271247461903, 2.8284271247461903,
      2.545724291075549, 2.085630169109456,
    ]);
    expectNear(exponentialVolatility([100, 110, 99], { beta: 0.75, periodsPerYear: 4 }),
      [NaN, NaN, 20 * Math.sqrt(2)]);
    expect(exponentialSpreadVolatility([1, 2, 3], { beta: 0 })).toEqual([NaN, NaN, NaN]);
    expect(() => exponentialVolatility([], { beta: 1 })).toThrow('beta');
    expect(() => exponentialVolatility([], { periodsPerYear: 0 })).toThrow('periodsPerYear');
  });

  it('retains the sample correction after long gaps at low beta', () => {
    const values = [0, 1, 3, ...new Array<number>(200).fill(NaN), 7, 12];
    const output = exponentialSpreadVolatility(values, { beta: 0.01, periodsPerYear: 1 });
    expectNear(output.slice(-2), [Math.sqrt(0.5), Math.sqrt((0.0099 + (5 - 1.99) ** 2) / 2)]);
  });

  it('aligns event windows to observations and resets cumulative returns per event', () => {
    const jan = (day: number) => new Date(Date.UTC(2025, 0, day));
    const dates = [2, 3, 7, 8, 9].map(jan);
    const rows = eventStudy(
      [0.01, 0.03, 0.04, NaN, 0.06], dates, [jan(7), jan(5), jan(5), jan(20)],
      { benchmark: [0, 0.01, 0, 0, 0], before: 1, after: 2 },
    );
    expect(rows.map((row) => row.matchedDate.getUTCDate())).toEqual([3, 3, 3, 3, 7, 7, 7, 7]);
    expect(rows.map((row) => row.eventDate.getUTCDate())).toEqual([5, 5, 5, 5, 7, 7, 7, 7]);
    expect(rows.map((row) => row.offset)).toEqual([-1, 0, 1, 2, -1, 0, 1, 2]);
    expectNear(rows.map((row) => row.abnormalReturn), [0.01, 0.02, 0.04, NaN, 0.02, 0.04, NaN, 0.06]);
    expectNear(rows.map((row) => row.cumulativeAbnormalReturn), [0.01, 0.03, 0.07, NaN, 0.02, 0.06, NaN, NaN]);
  });

  it('normalizes UTC event dates and checks observation calendars', () => {
    const date = new Date('2025-01-03');
    const event = new Date('2025-01-02T23:00:00-03:00');
    expect(eventStudy([0.02], [date], [event])[0]).toEqual({
      date, matchedDate: date, eventDate: date, offset: 0, abnormalReturn: 0.02,
      cumulativeAbnormalReturn: 0.02,
    });
    expect(eventStudy([], [], [event])).toEqual([]);
    expect(() => eventStudy([0, 0], [date, date], [event])).toThrow('one observation per');
    expect(() => eventStudy([0], [date], [event], { before: -1 })).toThrow('before');
  });
});

describe('historical event calendars', () => {
  const date = (iso: string) => new Date(iso);

  it('includes released statements and quarterly earnings with inclusive filtering', () => {
    const statements = fomcCalendar().events;
    expect(statements[0].date).toEqual(date('2006-01-31'));
    expect(statements[statements.length - 1].date).toEqual(date('2026-12-09'));
    const emergency = fomcCalendar({ start: date('2020-03-03'), end: date('2020-03-15') }).events;
    expect(emergency.map((event) => [event.date, event.afterClose])).toEqual([
      [date('2020-03-03'), false],
      [date('2020-03-15'), true],
    ]);
    expect(emergency[1].sourceUrl).toBe(
      'https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm',
    );

    const earnings = earningsCalendar().events;
    expect([...new Set(earnings.map((event) => event.symbol))].sort())
      .toEqual(['AAPL', 'AMZN', 'GOOGL', 'META', 'MSFT', 'NVDA', 'TSLA']);
    for (const symbol of ['AAPL', 'AMZN', 'GOOGL', 'META', 'MSFT', 'NVDA', 'TSLA']) {
      expect(earningsCalendar({ symbols: symbol, end: date('2013-12-31') }).events.length)
        .toBeGreaterThan(0);
    }
    expect(earningsCalendar({ symbols: ['GOOG', 'GOOGL'] })).toEqual(earningsCalendar({ symbols: 'GOOGL' }));
    expect(earningsCalendar({ symbols: 'TSLA', start: date('2026-10-02'), end: date('2026-10-02') }).events)
      .toEqual([]);
    const november = earningsCalendar({ symbols: ' nvda ', start: date('2026-11-17') }).events;
    expect(november.map((event) => [event.date, event.symbol, event.afterClose]))
      .toEqual([[date('2026-11-17'), 'NVDA', true]]);
    expect(earningsCalendar({ start: date('2030-01-01') }).events).toEqual([]);
    expect(() => earningsCalendar({ symbols: ['SPY'] })).toThrow('unsupported earnings symbols: SPY');
    expect(() => fomcCalendar({ start: date('2026-02-01'), end: date('2026-01-01') })).toThrow('on or before');
  });

  it('fetches a shared snapshot and filters its records without affecting the bundled calendar', async () => {
    const mock = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(new Response(JSON.stringify([
      { date: '2027-01-27', label: 'FOMC statement', afterClose: false, symbol: null, sourceUrl: 'https://example.com/fed' },
      { date: '2027-01-27', label: 'Earnings release', afterClose: true, symbol: 'GOOGL', sourceUrl: 'https://example.com/earnings' },
    ]))).mockResolvedValueOnce(new Response('missing', { status: 503 }))
      .mockResolvedValueOnce(new Response(JSON.stringify([{ date: '2027-02-30' }])));
    try {
      const snapshot = await fetchEventCalendar();
      expect(mock.mock.calls[0][0]).toContain('/calendar-data/event-calendars.json');
      expect(fomcCalendar({ snapshot }).events[0].date).toEqual(date('2027-01-27'));
      expect(earningsCalendar({ symbols: 'GOOG', snapshot }).events[0].symbol).toBe('GOOGL');
      expect(fomcCalendar({ start: date('2027-01-01') }).events).toEqual([]);
      await expect(fetchEventCalendar()).rejects.toThrow('HTTP 503');
      await expect(fetchEventCalendar()).rejects.toThrow('invalid event calendar record');
    } finally {
      mock.mockRestore();
    }
  });

  it('keeps same-day earnings and FOMC windows separate and aligns offset zero by release time', () => {
    const release = date('2026-01-28');
    const range = { start: release, end: release };
    const calendar = {
      events: [
        ...earningsCalendar({ ...range, symbols: 'MSFT' }).events,
        ...fomcCalendar(range).events,
      ],
    };
    const days = [date('2026-01-27'), release, date('2026-01-29')];
    const rows = eventStudy([0.01, 0.02, 0.03], days, calendar, { before: 0, after: 0 });
    expect(rows.map((row) => row.eventDate)).toEqual([release, release]);
    expect(rows.map((row) => row.matchedDate)).toEqual([release, days[2]]);
    expect(rows.map((row) => row.eventSymbol)).toEqual([null, 'MSFT']);
    expect(rows.map((row) => row.eventAfterClose)).toEqual([false, true]);
    expect(rows.map((row) => row.cumulativeAbnormalReturn)).toEqual([0.02, 0.03]);
  });

  it('rolls custom events forward, deduplicates repeats and skips out-of-range releases', () => {
    const days = ['2025-01-03', '2025-01-06', '2025-01-07'].map(date);
    const weekend = { date: date('2025-01-04'), label: 'Weekend release' };
    const calendar = {
      events: [
        { date: days[0], label: 'Friday after close', afterClose: true },
        weekend,
        weekend,
        { date: days[2], label: 'Last day after close', afterClose: true },
        { date: date('2025-01-02'), label: 'Before sample' },
      ],
    };
    const rows = eventStudy([0.1, 0.2, 0.3], days, calendar, { before: 1, after: 0 });
    expect(rows.map((row) => row.eventLabel))
      .toEqual(['Friday after close', 'Friday after close', 'Weekend release', 'Weekend release']);
    expect(rows.map((row) => row.matchedDate)).toEqual(Array(4).fill(days[1]));
    expect(rows.map((row) => row.offset)).toEqual([-1, 0, -1, 0]);
    expectNear(rows.map((row) => row.cumulativeAbnormalReturn), [0.1, 0.3, 0.1, 0.3]);
    expect(eventStudy([0.1, 0.2, 0.3], days, { events: [] })).toEqual([]);
  });
});
