# Monte Carlo Position Sizer

[![Tests](https://github.com/SBNAV/monte-carlo-position-sizer/actions/workflows/test.yml/badge.svg)](https://github.com/SBNAV/monte-carlo-position-sizer/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Monte Carlo simulation engine for evaluating fractional Kelly and fixed-ratio position sizing from empirical trade distributions. Estimates full Kelly, fractional Kelly multipliers (`0.25x` to `1.0x`), fixed-ratio lot progression, tail drawdown distributions, and ruin probability curves without assuming parametric normality.

## Key Design Choices

- **Empirical Input Guard (`EmpiricalInputGuard`):** Enforces minimum trade sample validation and checks consistency when raw `r_multiples` arrays are passed, preserving empirical skewness and fat tails instead of sampling from fitted Gaussian or lognormal curves.
- **Fail-Fast Configuration (`MCConfig`):** Validates simulation count, horizon, capital, ruin threshold, and Kelly multipliers at initialization.
- **Sizing Schemes Compared:**
  - Full Kelly: `f* = (p * b - q) / b`, where `b = avg_win / avg_loss`, clipped to `[0, 1]`
  - Fractional Kelly (`0.25x`, `0.50x`, `0.75x`, `1.00x`)
  - Fixed-Ratio (Ryan Jones): `lots = 0.5 * (1 + sqrt(1 + 8 * profit / delta))`
- **Tail Risk Reporting:** Reports median return, ruin probability, median max drawdown, and 95th-percentile worst-case drawdown (`5th` percentile of path max drawdowns), plus a Kelly multiplier ruin-probability sweep.

## Quickstart

```bash
pip install -r requirements.txt
python monte_carlo_position_sizer.py
```

## Library Usage

```python
import numpy as np
from monte_carlo_position_sizer import MCConfig, MonteCarloSizer

cfg = MCConfig(
    n_simulations=5_000,
    n_trades=252,
    starting_capital=100_000.0,
    ruin_threshold=0.20,
    random_seed=42,
)
sizer = MonteCarloSizer(cfg)

result = sizer.simulate(
    win_rate=0.55,
    avg_win=1.77,
    avg_loss=1.00,
    n_obs=200,
)

print(result.summary())
ruin_curve = sizer.ruin_probability_curve(
    win_rate=0.55,
    avg_win=1.77,
    avg_loss=1.00,
    n_obs=200,
)
```

## Running Tests

```bash
pytest tests/ -v --cov=monte_carlo_position_sizer --cov-report=term-missing
```

## Notes

- Built-in CLI demo uses synthetic vertical-spread parameters strictly for illustration and smoke testing.
- Designed as a standalone research and sizing module; does not model brokerage margin requirements, intraday correlation, or slippage.

## License

MIT
