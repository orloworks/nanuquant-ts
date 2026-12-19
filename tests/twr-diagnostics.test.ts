/**
 * Tests for twrWithDiagnostics() — the typed-result TWR function.
 *
 * Covers:
 * - All existing twr() edge cases (backward compatibility)
 * - Diagnostic metadata correctness
 * - Denominator-freeze on skip behavior
 * - Critical edge cases identified in the mathematical audit:
 *   1. Deposit larger than portfolio value
 *   2. Transfer exactly equals value (zero-lock prevention)
 *   3. Return of -100% (total wipeout)
 *   4. Return exceeding +100% (doubling+)
 *   5. Alternating deposits/withdrawals
 *   6. 100+ periods precision test
 *   7. CFA textbook reference example
 *   8. Recovery after total loss
 *   9. Negative current value
 *   10. Cumulative (not annualized) verification
 *   11. NaN gap bridging with denominator-freeze
 *   12. Single period with deposit AND market loss
 */

import { describe, it, expect } from "vitest";
import { twrWithDiagnostics } from "../src/returns/twr";
import type { TwrEntry } from "../src/returns/twr";

describe("twrWithDiagnostics", () => {
  // ===========================================================================
  // Baseline: same results as twr() for valid inputs
  // ===========================================================================

  describe("baseline equivalence with twr()", () => {
    it("returns 0 with insufficient quality for empty array", () => {
      const result = twrWithDiagnostics([]);
      expect(result.value).toBe(0);
      expect(result.diagnostics.quality).toBe("insufficient");
      expect(result.diagnostics.totalPeriods).toBe(0);
    });

    it("returns 0 with insufficient quality for single entry", () => {
      const result = twrWithDiagnostics([{ value: 100 }]);
      expect(result.value).toBe(0);
      expect(result.diagnostics.quality).toBe("insufficient");
    });

    it("computes simple 10% return with exact quality", () => {
      const result = twrWithDiagnostics([{ value: 100 }, { value: 110 }]);
      expect(result.value).toBeCloseTo(0.1, 10);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(1);
      expect(result.diagnostics.skippedPeriods).toHaveLength(0);
    });

    it("computes geometric linking (3 entries)", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 110 },
        { value: 115.5 },
      ]);
      expect(result.value).toBeCloseTo(0.155, 10);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(2);
    });

    it("adjusts for deposit correctly", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 210, transferAmount: 100 },
      ]);
      expect(result.value).toBeCloseTo(0.1, 10);
      expect(result.diagnostics.quality).toBe("exact");
    });

    it("adjusts for withdrawal correctly", () => {
      const result = twrWithDiagnostics([
        { value: 200 },
        { value: 110, transferAmount: -50 },
      ]);
      expect(result.value).toBeCloseTo(-0.2, 10);
      expect(result.diagnostics.quality).toBe("exact");
    });

    it("handles multi-period with deposits and withdrawals", () => {
      const expected = 1.05 * (10200 / 10500) * (16800 / 15200) - 1;
      const result = twrWithDiagnostics([
        { value: 10000 },
        { value: 10500 },
        { value: 15200, transferAmount: 5000 },
        { value: 14800, transferAmount: -2000 },
      ]);
      expect(result.value).toBeCloseTo(expected, 10);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(3);
    });
  });

  // ===========================================================================
  // Diagnostic metadata correctness
  // ===========================================================================

  describe("diagnostic metadata", () => {
    it("reports correct totalPeriods", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 110 },
        { value: 120 },
        { value: 130 },
      ]);
      expect(result.diagnostics.totalPeriods).toBe(3);
    });

    it("reports NaN entry as skipped with reason", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: NaN },
        { value: 120 },
      ]);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].index).toBe(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_finite_current",
      );
    });

    it("reports invalid starting value as insufficient", () => {
      const result = twrWithDiagnostics([{ value: -100 }, { value: 100 }]);
      expect(result.diagnostics.quality).toBe("insufficient");
      expect(result.diagnostics.reason).toContain("-100");
    });

    it("marks as degraded when <20% periods are skipped", () => {
      // 10 periods, 1 skipped = 10%
      const entries: TwrEntry[] = [{ value: 100 }];
      for (let i = 1; i <= 10; i++) {
        if (i === 5) {
          entries.push({ value: NaN });
        } else {
          entries.push({ value: 100 + i });
        }
      }
      const result = twrWithDiagnostics(entries);
      expect(result.diagnostics.quality).toBe("degraded");
      // NaN at index 5 is skipped; index 6 uses frozen chainDenominator (no second skip)
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
    });
  });

  // ===========================================================================
  // Critical edge case #1: Deposit larger than portfolio value
  // ===========================================================================

  describe("deposit larger than portfolio value", () => {
    it("skips period and reports non_positive_adjusted", () => {
      // value=250, transfer=300 → adjustedEnd = -50
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 250, transferAmount: 300 },
      ]);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_positive_adjusted",
      );
      // Only 1 period total, and it was skipped → validPeriods=0 → insufficient
      expect(result.diagnostics.quality).toBe("insufficient");
    });

    it("advances chainDenominator to currValue after skip", () => {
      // Day 0: 100
      // Day 1: 250, transfer=300 → adjustedEnd=-50 → SKIP, chainDenom=250
      // Day 2: 275 → periodReturn = 275/250 = 1.10
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 250, transferAmount: 300 },
        { value: 275 },
      ]);
      expect(result.value).toBeCloseTo(0.1, 10);
      expect(result.diagnostics.validPeriods).toBe(1);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
    });
  });

  // ===========================================================================
  // Critical edge case #2: Transfer exactly equals value (zero-lock prevention)
  // ===========================================================================

  describe("transfer equals value (zero-lock prevention)", () => {
    it("skips period where adjustedEnd=0 instead of zero-locking", () => {
      // value=200, transfer=200 → adjustedEnd=0 → skip
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 200, transferAmount: 200 },
      ]);
      expect(result.value).not.toBe(-1); // Must NOT zero-lock
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_positive_adjusted",
      );
    });

    it("continues chain correctly after zero-adjusted skip", () => {
      // Day 0: 100
      // Day 1: 200, transfer=200 → adjustedEnd=0 → SKIP, chainDenom=200
      // Day 2: 220 → periodReturn = 220/200 = 1.10
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 200, transferAmount: 200 },
        { value: 220 },
      ]);
      expect(result.value).toBeCloseTo(0.1, 10);
      expect(result.diagnostics.validPeriods).toBe(1);
    });
  });

  // ===========================================================================
  // Critical edge case #3: Return of -100% (total wipeout)
  // ===========================================================================

  describe("total wipeout (-100% return)", () => {
    it("handles value dropping to 0 (adjustedEnd=0 with no transfer)", () => {
      // value=0, transfer=0 → adjustedEnd=0 → non_positive_adjusted skip
      const result = twrWithDiagnostics([{ value: 100 }, { value: 0 }]);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_positive_adjusted",
      );
      // Value is 0 (no valid periods), quality is degraded
      expect(result.value).toBe(0);
    });
  });

  // ===========================================================================
  // Critical edge case #4: Return exceeding +100% (doubling+)
  // ===========================================================================

  describe("extreme positive returns", () => {
    it("handles 250% return in single period (no guard)", () => {
      const result = twrWithDiagnostics([{ value: 100 }, { value: 350 }]);
      expect(result.value).toBeCloseTo(2.5, 10);
      expect(result.diagnostics.quality).toBe("exact");
    });

    it("handles 10x return (no artificial cap)", () => {
      const result = twrWithDiagnostics([{ value: 100 }, { value: 1000 }]);
      expect(result.value).toBeCloseTo(9.0, 10);
      expect(result.diagnostics.quality).toBe("exact");
    });
  });

  // ===========================================================================
  // Critical edge case #5: Alternating deposits and withdrawals
  // ===========================================================================

  describe("alternating deposits and withdrawals", () => {
    it("handles real-world pattern with mixed flows", () => {
      const entries: TwrEntry[] = [
        { value: 1000 },
        { value: 1200, transferAmount: 100 }, // deposit
        { value: 1050, transferAmount: -200 }, // withdrawal
        { value: 1300, transferAmount: 50 }, // deposit
        { value: 1100, transferAmount: -100 }, // withdrawal
      ];

      // Period 1: (1200-100)/1000 = 1.1
      // Period 2: (1050+200)/1200 = 1250/1200
      // Period 3: (1300-50)/1050 = 1250/1050
      // Period 4: (1100+100)/1300 = 1200/1300
      const expected =
        (1100 / 1000) * (1250 / 1200) * (1250 / 1050) * (1200 / 1300) - 1;

      const result = twrWithDiagnostics(entries);
      expect(result.value).toBeCloseTo(expected, 10);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(4);
    });
  });

  // ===========================================================================
  // Critical edge case #6: 100+ periods precision test
  // ===========================================================================

  describe("long series precision", () => {
    it("maintains precision over 252 periods (1 trading year)", () => {
      const dailyFactor = 1.0004; // ~0.04% daily ≈ ~10.6% annual
      const entries: TwrEntry[] = [{ value: 10000 }];

      for (let i = 1; i <= 252; i++) {
        const prevValue = entries[i - 1].value;
        entries.push({ value: prevValue * dailyFactor, transferAmount: 0 });
      }

      const expected = Math.pow(dailyFactor, 252) - 1;
      const result = twrWithDiagnostics(entries);

      // Should match to at least 8 decimal places
      expect(result.value).toBeCloseTo(expected, 8);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(252);
    });

    it("maintains precision over 252 periods with daily deposits", () => {
      const dailyReturn = 1.0004;
      const dailyDeposit = 50;
      const entries: TwrEntry[] = [{ value: 10000 }];

      for (let i = 1; i <= 252; i++) {
        const prevValue = entries[i - 1].value;
        // Portfolio grows, then deposit arrives
        const grownValue = prevValue * dailyReturn;
        entries.push({
          value: grownValue + dailyDeposit,
          transferAmount: dailyDeposit,
        });
      }

      // Each period: (value - deposit) / prevValue = prevValue * dailyReturn / prevValue = dailyReturn
      const expected = Math.pow(dailyReturn, 252) - 1;
      const result = twrWithDiagnostics(entries);

      expect(result.value).toBeCloseTo(expected, 8);
      expect(result.diagnostics.quality).toBe("exact");
      expect(result.diagnostics.validPeriods).toBe(252);
    });
  });

  // ===========================================================================
  // Critical edge case #7: CFA textbook reference example
  // ===========================================================================

  describe("CFA textbook reference", () => {
    it("matches standard quarterly example with mid-period deposit", () => {
      // Standard CFA example:
      // Q1: $1,000,000 grows to $1,150,000 (+15%)
      // Deposit $100,000 at start of Q2 (total = $1,250,000)
      // Q2: $1,250,000 grows to $1,380,000 → adjusted = 1380000-100000 = 1280000
      // Q3: $1,380,000 drops to $1,242,000 (-10%)
      const entries: TwrEntry[] = [
        { value: 1000000 },
        { value: 1150000 }, // +15%
        { value: 1380000, transferAmount: 100000 }, // deposit, +10.43% investment
        { value: 1242000 }, // -10%
      ];

      // TWR = (1150000/1000000) * (1280000/1150000) * (1242000/1380000) - 1
      const expected =
        (1150000 / 1000000) * (1280000 / 1150000) * (1242000 / 1380000) - 1;

      const result = twrWithDiagnostics(entries);
      expect(result.value).toBeCloseTo(expected, 10);
      expect(result.diagnostics.quality).toBe("exact");

      // Verify the known answer: 1.15 * (1280000/1150000) * (1242000/1380000) - 1
      // = 1.15 * 1.11304... * 0.9 - 1 = 0.152 (15.2%)
      expect(result.value).toBeCloseTo(0.152, 3);
    });
  });

  // ===========================================================================
  // Critical edge case #8: Recovery after total loss
  // ===========================================================================

  describe("recovery after total loss", () => {
    it("reports degraded when portfolio hits zero then recovers via deposit", () => {
      // Day 0: 100
      // Day 1: 0 (total loss) → adjustedEnd=0 → SKIP
      // Day 2: 500, deposit 500 → adjustedEnd=0 → SKIP (new money, not recovery)
      // Day 3: 550 → periodReturn = 550/500 = 1.10
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 0 },
        { value: 500, transferAmount: 500 },
        { value: 550 },
      ]);
      expect(result.diagnostics.quality).toBe("degraded");
      expect(result.diagnostics.skippedPeriods.length).toBeGreaterThan(0);
      // The only measurable return is the 10% from day 2→3
      expect(result.value).toBeCloseTo(0.1, 10);
    });
  });

  // ===========================================================================
  // Critical edge case #9: Negative current value
  // ===========================================================================

  describe("negative current value", () => {
    it("treats negative adjusted end as skip (not a valid return)", () => {
      // value=-50 with no transfer → adjustedEnd=-50 → non_positive_adjusted
      const result = twrWithDiagnostics([{ value: 100 }, { value: -50 }]);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_positive_adjusted",
      );
    });
  });

  // ===========================================================================
  // Critical edge case #10: Cumulative (not annualized) verification
  // ===========================================================================

  describe("result is cumulative, not annualized", () => {
    it("returns raw cumulative TWR over 252 days", () => {
      // 252 days of 0.04% daily = cumulative ~10.6%, NOT annualized
      const entries: TwrEntry[] = [{ value: 1000 }];
      const dailyFactor = Math.pow(1.1, 1 / 252); // exactly 10% over 252 days
      for (let i = 1; i <= 252; i++) {
        entries.push({ value: 1000 * Math.pow(dailyFactor, i) });
      }

      const result = twrWithDiagnostics(entries);
      // Should be ~0.10 (10% cumulative), not transformed
      expect(result.value).toBeCloseTo(0.1, 6);
      expect(result.diagnostics.quality).toBe("exact");
    });
  });

  // ===========================================================================
  // Critical edge case #11: NaN gap bridging with denominator-freeze
  // ===========================================================================

  describe("NaN gap bridging", () => {
    it("bridges single NaN gap using frozen denominator", () => {
      // Day 0: 100
      // Day 1: NaN → SKIP (non_finite_current), chainDenom stays 100
      // Day 2: 120 → but prev entry is NaN, so chainDenom = 100 still
      //         periodReturn = 120/100 = 1.20 (spans the gap)
      // Wait — need to check: after NaN at index 1, index 2 checks chainDenominator.
      // chainDenominator was never advanced (freeze on skip), so it's still 100.
      // Period at index 2: adjustedEnd = 120, periodReturn = 120/100 = 1.20
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: NaN },
        { value: 120 },
      ]);
      expect(result.value).toBeCloseTo(0.2, 10);
      expect(result.diagnostics.validPeriods).toBe(1);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.quality).toBe("degraded");
    });

    it("bridges multiple consecutive NaN gaps", () => {
      // chainDenom freezes at 100 across all NaN entries
      // Final valid period: 130/100 = 1.30
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: NaN },
        { value: NaN },
        { value: NaN },
        { value: 130 },
      ]);
      expect(result.value).toBeCloseTo(0.3, 10);
      expect(result.diagnostics.validPeriods).toBe(1);
      expect(result.diagnostics.skippedPeriods).toHaveLength(3);
    });
  });

  // ===========================================================================
  // Critical edge case #12: Single period with deposit AND market loss
  // ===========================================================================

  describe("deposit masking a loss", () => {
    it("shows negative TWR even when nominal value increased", () => {
      // Portfolio started at 1000, received 200 deposit, but only worth 1100
      // Investment return: (1100 - 200) / 1000 = 900/1000 = -10%
      const result = twrWithDiagnostics([
        { value: 1000 },
        { value: 1100, transferAmount: 200 },
      ]);
      expect(result.value).toBeCloseTo(-0.1, 10);
      expect(result.diagnostics.quality).toBe("exact");
    });
  });

  // ===========================================================================
  // Denominator-freeze behavior (the key fix from the debate)
  // ===========================================================================

  describe("denominator-freeze on non-finite skip", () => {
    it("does not use NaN-containing entry as denominator for next period", () => {
      // If we used entries[i-1] naively, the NaN entry would fail the isFinite check
      // and skip. But with chainDenominator, we keep the last good value.
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 110 }, // valid: 110/100 = 1.10, chainDenom → 110
        { value: NaN }, // skip, chainDenom stays 110
        { value: 121 }, // valid: 121/110 = 1.10, chainDenom → 121
      ]);
      expect(result.value).toBeCloseTo(0.21, 10); // 1.10 * 1.10 - 1
      expect(result.diagnostics.validPeriods).toBe(2);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
    });

    it("does not use Infinity transfer entry as denominator", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 110, transferAmount: Infinity }, // adjustedEnd = -Inf → skip
        { value: 120 }, // uses chainDenom=100 → 120/100 = 1.20
      ]);
      expect(result.value).toBeCloseTo(0.2, 10);
      expect(result.diagnostics.skippedPeriods).toHaveLength(1);
      expect(result.diagnostics.skippedPeriods[0].reason).toBe(
        "non_finite_adjusted",
      );
    });
  });

  // ===========================================================================
  // Quality classification thresholds
  // ===========================================================================

  describe("quality classification", () => {
    it("exact when no skips", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: 110 },
        { value: 121 },
      ]);
      expect(result.diagnostics.quality).toBe("exact");
    });

    it("degraded when 1 skip out of 10 periods (<20%)", () => {
      const entries: TwrEntry[] = [{ value: 100 }];
      for (let i = 1; i <= 10; i++) {
        entries.push({ value: i === 5 ? 0 : 100 + i * 2 });
      }
      const result = twrWithDiagnostics(entries);
      expect(result.diagnostics.quality).toBe("degraded");
    });

    it("insufficient when all periods skipped", () => {
      const result = twrWithDiagnostics([
        { value: 100 },
        { value: NaN },
        { value: NaN },
      ]);
      // Both periods skipped (NaN current, then NaN prev via chainDenom freeze)
      // Actually: period 1 NaN → skip. Period 2 NaN → skip. validPeriods=0
      expect(result.diagnostics.quality).toBe("insufficient");
    });
  });

  // ===========================================================================
  // Backward compatibility: undefined transferAmount treated as 0
  // ===========================================================================

  describe("backward compatibility", () => {
    it("undefined transferAmount same as 0", () => {
      const withUndefined = twrWithDiagnostics([
        { value: 100 },
        { value: 110 },
      ]);
      const withZero = twrWithDiagnostics([
        { value: 100 },
        { value: 110, transferAmount: 0 },
      ]);
      expect(withUndefined.value).toBe(withZero.value);
      expect(withUndefined.diagnostics.quality).toBe(
        withZero.diagnostics.quality,
      );
    });
  });
});
