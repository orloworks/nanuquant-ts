# Contributing to nanuquant-ts

## Development Setup

```bash
git clone https://github.com/orloworks/nanuquant-ts.git
cd nanuquant-ts
npm install
```

## Commands

```bash
npm test              # Run all tests
npm run test:watch    # Watch mode
npm run test:coverage # Coverage report (90% threshold)
npm run typecheck     # Type checking
npm run lint          # Lint
npm run build         # Build CJS + ESM + types
```

## Adding a New Metric

1. Implement in the appropriate `src/core/` module
2. Export from `src/index.ts`
3. Add tests in `tests/` -- validate against a known reference (Python nanuquant, QuantStats, or a textbook formula)
4. Add the function signature to `API.md`

## Adding a Portfolio Feature

1. Implement in `src/portfolio/`
2. Export from `src/portfolio/index.ts` and `src/index.ts`
3. Add tests in `tests/portfolio/`

## Conventions

- **Zero dependencies** -- Do not add runtime dependencies. Everything is pure TypeScript.
- **Decimal fractions** -- Returns are always decimals (0.01 = 1%)
- **Validate inputs** -- Use `validateReturns()` at the top of every public function
- **Safe division** -- Use `safeDivide()` instead of bare division
- **Sample std** -- Default `ddof=1` unless there's a specific reason not to
- **Iterative min/max** -- Use the `min`/`max` from `utils.ts`, not `Math.min(...arr)` (stack overflow on large arrays)

## Python Parity

This library aims to match [nanuquant](https://github.com/orloworks/nanuquant) (Python) numerically. When adding metrics that exist in both libraries, validate output matches within the tolerance levels defined in `tests/helpers.ts`.

To regenerate Python fixtures:

```bash
npm run generate-fixtures  # requires Python with numpy/scipy
```

## Pull Requests

- Keep PRs focused -- one feature or fix per PR
- All tests must pass (`npm test`)
- Type checking must pass (`npm run typecheck`)
- Add tests for new code
