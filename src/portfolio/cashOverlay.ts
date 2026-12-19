/**
 * Cash-overlay composite.
 *
 * Combines three portfolio signals with the independent drawdown
 * brake into a single scalar `overlay ∈ [0, maxCash]`.
 *
 * Composition:
 *   inefficacy = (correlationExcess × sharpeDecay × breadthCollapse)^(1/3)
 *   overlay    = max(inefficacy × profile.endogMul, drawdownBrake × profile.ddMul)
 *   overlay    = clip(0, overlay, maxCash)
 */

export type CashOverlayProfile = "conservative" | "moderate" | "aggressive";

export interface CashOverlaySignals {
  correlationExcess: number;
  sharpeDecay: number;
  breadthCollapse: number;
  drawdownBrake: number;
  /** Reserved for future use. Ignored by this composite. */
  exogenousConcentration?: number;
}

export interface CashOverlayOptions {
  profile?: CashOverlayProfile;
  maxCash?: number;
}

export interface CashOverlayResult {
  overlay: number;
  inefficacy: number;
  trigger: "endogenous" | "drawdown" | "none";
}

export const CASH_OVERLAY_PROFILES: Record<
  CashOverlayProfile,
  { endogMul: number; ddMul: number }
> = {
  conservative: { endogMul: 0.65, ddMul: 0.85 },
  moderate: { endogMul: 0.5, ddMul: 0.75 },
  aggressive: { endogMul: 0.35, ddMul: 0.6 },
};

function clip01(x: number): number {
  if (!Number.isFinite(x) || x <= 0) return 0;
  return x > 1 ? 1 : x;
}

export function cashOverlay(
  signals: CashOverlaySignals,
  options: CashOverlayOptions = {},
): CashOverlayResult {
  const { profile = "moderate", maxCash = 0.85 } = options;
  const mul = CASH_OVERLAY_PROFILES[profile];

  const ce = clip01(signals.correlationExcess);
  const sd = clip01(signals.sharpeDecay);
  const bc = clip01(signals.breadthCollapse);
  const db = clip01(signals.drawdownBrake);

  const product = ce * sd * bc;
  const inefficacy = product > 0 ? Math.cbrt(product) : 0;

  const endogRail = inefficacy * mul.endogMul;
  const ddRail = db * mul.ddMul;

  const cap = Math.max(0, Math.min(maxCash, 1));
  let trigger: "endogenous" | "drawdown" | "none";
  let raw: number;
  if (endogRail === 0 && ddRail === 0) {
    trigger = "none";
    raw = 0;
  } else if (endogRail >= ddRail) {
    trigger = "endogenous";
    raw = endogRail;
  } else {
    trigger = "drawdown";
    raw = ddRail;
  }
  const overlay = Math.max(0, Math.min(cap, raw));
  return { overlay, inefficacy, trigger };
}
