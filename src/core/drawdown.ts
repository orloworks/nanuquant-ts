/**
 * Drawdown-brake signal for the cash overlay.
 *
 * Continuous (not tiered): smoothly ramps from 0 at `triggerDD` to 1 at
 * `fullDD`. Caller MUST pass the *counterfactual no-overlay* equity curve —
 * passing the live (already-overlaid) curve creates a feedback loop.
 *
 * Locked formula:
 *   value = clip(0, (currentDD − triggerDD) / (fullDD − triggerDD), 1)
 *
 * `currentDD` is reported as a positive number (e.g. 0.12 = 12% drawdown).
 */

export interface DrawdownBrakeOptions {
  triggerDD?: number;
  fullDD?: number;
}

export interface DrawdownBrakeResult {
  value: number;
  currentDD: number;
}

export function drawdownBrake(
  counterfactualEquity: number[],
  options: DrawdownBrakeOptions = {},
): DrawdownBrakeResult {
  const { triggerDD = 0.05, fullDD = 0.25 } = options;
  if (counterfactualEquity.length === 0) {
    return { value: 0, currentDD: 0 };
  }
  let peak = -Infinity;
  for (const v of counterfactualEquity) if (v > peak) peak = v;
  const last = counterfactualEquity[counterfactualEquity.length - 1];
  // currentDD evaluated at the latest point (not running-max DD over the whole
  // window) — this is the live state of the brake.
  // Use the running peak up to the latest point, which equals max over the array.
  const dd = peak > 0 ? Math.max(0, (peak - last) / peak) : 0;

  const span = Math.max(fullDD - triggerDD, 1e-12);
  const raw = (dd - triggerDD) / span;
  const value = Math.max(0, Math.min(1, raw));
  return { value, currentDD: dd };
}
