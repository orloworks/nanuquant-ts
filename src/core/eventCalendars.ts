/** Historical calendars for daily event studies. */

import { MetricsError } from '../exceptions';
import { calendarDay } from './timeseries';
import records from './eventCalendars.json';

export interface CalendarEvent {
  /** Release day, encoded as a UTC calendar date. */
  date: Date;
  label: string;
  afterClose?: boolean;
  symbol?: string | null;
  sourceUrl?: string | null;
}

export interface EventCalendar {
  events: readonly CalendarEvent[];
}

export interface CalendarRange {
  start?: Date;
  end?: Date;
  snapshot?: EventCalendar;
}

export interface EarningsCalendarOptions extends CalendarRange {
  symbols?: string | readonly string[];
}

export interface FetchEventCalendarOptions {
  url?: string;
  signal?: AbortSignal;
}

const EVENT_CALENDAR_URL =
  'https://raw.githubusercontent.com/orloworks/nanuquant/calendar-data/event-calendars.json';

function parseRecord(value: unknown): CalendarEvent {
  if (typeof value !== 'object' || value === null) throw new MetricsError('invalid event calendar record');
  const row = value as Record<string, unknown>;
  const { date: raw, label, afterClose, symbol, sourceUrl } = row;
  if (
    typeof raw !== 'string' || typeof label !== 'string' || typeof afterClose !== 'boolean'
    || (symbol !== null && typeof symbol !== 'string') || typeof sourceUrl !== 'string'
  ) {
    throw new MetricsError('invalid event calendar record');
  }
  const date = new Date(raw);
  if (!Number.isFinite(date.getTime()) || date.toISOString().slice(0, 10) !== raw) {
    throw new MetricsError('event date must use YYYY-MM-DD');
  }
  return { date, label, afterClose, symbol, sourceUrl };
}

function parseCalendar(payload: unknown): EventCalendar {
  if (!Array.isArray(payload)) throw new MetricsError('event calendar must be a JSON array');
  return { events: payload.map(parseRecord) };
}

/** Fetch the shared, nightly refreshed snapshot. */
export async function fetchEventCalendar(options: FetchEventCalendarOptions = {}): Promise<EventCalendar> {
  const { url = EVENT_CALENDAR_URL, signal = AbortSignal.timeout(15_000) } = options;
  const response = await fetch(url, { signal });
  if (!response.ok) throw new MetricsError(`could not fetch event calendar (HTTP ${response.status})`);
  return parseCalendar(await response.json());
}

function select(
  events: readonly CalendarEvent[],
  include: (event: CalendarEvent) => boolean,
  { start, end }: CalendarRange,
): EventCalendar {
  const first = start === undefined ? -Infinity : calendarDay(start);
  const last = end === undefined ? Infinity : calendarDay(end);
  if (first > last) throw new MetricsError('calendar start must be on or before end');
  return {
    events: events.filter((event) => {
      const day = calendarDay(event.date);
      return day >= first && day <= last && include(event);
    }),
  };
}

/** Federal Reserve policy statements from 2006 onward. */
export function fomcCalendar(range: CalendarRange = {}): EventCalendar {
  const { events } = range.snapshot ?? parseCalendar(records);
  return select(events, (event) => event.symbol == null, range);
}

/** Magnificent Seven quarterly earnings from 2010 or each issuer's IPO. */
export function earningsCalendar(options: EarningsCalendarOptions = {}): EventCalendar {
  const { symbols, snapshot } = options;
  const { events } = snapshot ?? parseCalendar(records);
  const available = new Set(events.flatMap((event) => event.symbol == null ? [] : [event.symbol]));
  const requested = typeof symbols === 'string' ? [symbols] : symbols;
  const selected = requested === undefined ? available : new Set(requested.map((symbol) => {
    const ticker = symbol.trim().toUpperCase();
    return ticker === 'GOOG' ? 'GOOGL' : ticker;
  }));
  const unknown = [...selected].filter((symbol) => !available.has(symbol)).sort();
  if (unknown.length > 0) {
    throw new MetricsError(`unsupported earnings symbols: ${unknown.join(', ')}`);
  }
  return select(events, (event) => event.symbol != null && selected.has(event.symbol), options);
}
