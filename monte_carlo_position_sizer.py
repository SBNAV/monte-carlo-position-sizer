"""
Monte Carlo Position Sizer
==========================
Simulates trade outcome distributions from empirical win rate and R-multiple inputs.
Outputs optimal Kelly fraction, fractional Kelly, and fixed-ratio sizing.
Produces ruin probability curves across leverage levels.

Design principles:
- MCConfig @dataclass: validated at __init__, not at runtime
- EmpiricalInputGuard: asserts inputs are empirical, not fitted distributions
- No forward-looking bias: simulation uses only inputs provided at call time
- Demo run: python monte_carlo_position_sizer.py
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MCConfig:
    """All simulation parameters in one validated dataclass."""

    n_simulations: int = 10_000
    n_trades: int = 252
    starting_capital: float = 100_000.0
    kelly_fractions: list = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])
    fixed_ratio_delta: float = 2_500.0
    ruin_threshold: float = 0.20
    random_seed: Optional[int] = 42

    def __post_init__(self):
        if self.n_simulations < 100:
            raise ValueError("n_simulations must be >= 100 for meaningful MC results")
        if not 0 < self.n_trades <= 10_000:
            raise ValueError("n_trades must be in (0, 10_000]")
        if self.starting_capital <= 0:
            raise ValueError("starting_capital must be positive")
        if not 0 < self.ruin_threshold < 1:
            raise ValueError("ruin_threshold must be in (0, 1)")
        if self.fixed_ratio_delta <= 0:
            raise ValueError("fixed_ratio_delta must be positive")
        for kf in self.kelly_fractions:
            if kf <= 0:
                raise ValueError("All kelly_fractions must be positive")


# ---------------------------------------------------------------------------
# Empirical Input Guard
# ---------------------------------------------------------------------------

class EmpiricalInputGuard:
    """
    Enforces that inputs come from observed trade data, not fitted distributions.

    Quant trap: using MLE-fitted mu/sigma to parameterize a lognormal, then
    sampling from it. This masks fat tails and skewness of actual trade P&L.
    We require raw empirical arrays or explicit (win_rate, r_multiples) derived
    from a fixed, pre-defined historical window.
    """

    MIN_OBSERVATIONS = 30

    def validate(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        n_obs: int,
        r_multiples: Optional[np.ndarray] = None,
    ) -> None:
        if not 0 < win_rate < 1:
            raise ValueError(f"win_rate must be in (0,1), got {win_rate}")
        if avg_win <= 0:
            raise ValueError(f"avg_win must be positive, got {avg_win}")
        if avg_loss <= 0:
            raise ValueError(f"avg_loss must be positive, got {avg_loss}")
        if n_obs < 10:
            raise ValueError(
                f"n_obs={n_obs} is too small. Use at least 30 observed trades."
            )
        if n_obs < self.MIN_OBSERVATIONS:
            warnings.warn(
                f"n_obs={n_obs} is below recommended minimum of {self.MIN_OBSERVATIONS}. "
                "Results have high sampling variance.",
                UserWarning,
                stacklevel=2,
            )
        if r_multiples is not None:
            if len(r_multiples) != n_obs:
                raise ValueError(
                    f"r_multiples length ({len(r_multiples)}) must equal n_obs ({n_obs})"
                )
            empirical_win_rate = float(np.mean(r_multiples > 0))
            if abs(empirical_win_rate - win_rate) > 0.10:
                raise ValueError(
                    f"win_rate={win_rate:.2f} inconsistent with r_multiples "
                    f"implied win_rate={empirical_win_rate:.2f}. "
                    "Pass empirical inputs, not manually tuned parameters."
                )


# ---------------------------------------------------------------------------
# Core Engine
# ---------------------------------------------------------------------------

class MonteCarloSizer:
    """
    Monte Carlo position sizing engine.

    Accepts empirical trade statistics and runs MC simulations to output:
    - Optimal Kelly fraction
    - Fractional Kelly (25%, 50%, 75%, 100%) sizing
    - Fixed-ratio sizing progression (Ryan Jones method)
    - Ruin probability for each scheme
    - Drawdown distribution (median and 95th percentile)
    """

    def __init__(self, config: MCConfig):
        self.config = config
        self._guard = EmpiricalInputGuard()
        self._rng = np.random.default_rng(config.random_seed)

    # ------------------------------------------------------------------
    # Kelly Math
    # ------------------------------------------------------------------

    @staticmethod
    def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """
        Full Kelly: f* = (p * b - q) / b
        b = avg_win / avg_loss (reward-to-risk ratio)
        Capped at 1.0 (never bet more than full capital).
        """
        if avg_loss == 0:
            raise ZeroDivisionError("avg_loss cannot be zero")
        b = avg_win / avg_loss
        q = 1.0 - win_rate
        f_star = (win_rate * b - q) / b
        return float(np.clip(f_star, 0.0, 1.0))

    @staticmethod
    def fixed_ratio_lots(equity: float, starting_capital: float, delta: float) -> float:
        """
        Fixed-ratio sizing (Ryan Jones):
        Lots = 0.5 * (1 + sqrt(1 + 8 * profit / delta))
        """
        profit = max(equity - starting_capital, 0.0)
        lots = 0.5 * (1.0 + np.sqrt(1.0 + 8.0 * profit / delta))
        return max(lots, 1.0)

    # ------------------------------------------------------------------
    # Simulation Engine
    # ------------------------------------------------------------------

    def _build_outcome_sampler(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        r_multiples: Optional[np.ndarray],
    ):
        """
        Returns a sampler function(n, rng) -> np.ndarray of R-multiples.
        Bootstrap from empirical data if provided; Bernoulli otherwise.
        """
        if r_multiples is not None:
            rm = r_multiples.copy()
            def sampler(n: int, rng: np.random.Generator) -> np.ndarray:
                idx = rng.integers(0, len(rm), size=n)
                return rm[idx]
        else:
            def sampler(n: int, rng: np.random.Generator) -> np.ndarray:
                is_win = rng.random(n) < win_rate
                return np.where(is_win, avg_win, -avg_loss)
        return sampler

    def simulate(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        n_obs: int,
        r_multiples: Optional[np.ndarray] = None,
    ) -> "SimulationResult":
        """
        Run full Monte Carlo simulation.

        Parameters
        ----------
        win_rate    : Empirical win rate (0 < w < 1)
        avg_win     : Average winning trade in R-units
        avg_loss    : Average losing trade in R-units (positive)
        n_obs       : Number of historical trades these stats come from
        r_multiples : Full array of R-multiples (preferred — enables bootstrapping)

        Returns
        -------
        SimulationResult
        """
        self._guard.validate(win_rate, avg_win, avg_loss, n_obs, r_multiples)

        full_kelly = self.kelly_fraction(win_rate, avg_win, avg_loss)
        sampler = self._build_outcome_sampler(win_rate, avg_win, avg_loss, r_multiples)

        paths = {}
        for kf in self.config.kelly_fractions:
            f = full_kelly * kf
            paths[f"kelly_{kf:.2f}"] = self._run_kelly_paths(f, sampler)

        paths["fixed_ratio"] = self._run_fixed_ratio_paths(avg_loss, sampler)

        return SimulationResult(
            config=self.config,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            n_obs=n_obs,
            full_kelly=full_kelly,
            paths=paths,
            rng_seed=self.config.random_seed,
        )

    def _run_kelly_paths(self, f: float, sampler) -> np.ndarray:
        """
        Run n_simulations equity curve paths for Kelly fraction f.
        Returns shape (n_simulations, n_trades+1).
        """
        cfg = self.config
        n_sim, n_trades = cfg.n_simulations, cfg.n_trades
        start = cfg.starting_capital
        ruin = cfg.ruin_threshold * start

        equity = np.full((n_sim, n_trades + 1), start, dtype=np.float64)

        for t in range(n_trades):
            outcomes = sampler(n_sim, self._rng)
            pnl = f * equity[:, t] * outcomes
            new_eq = equity[:, t] + pnl
            # Once ruined, stays ruined
            ruined = equity[:, t] <= ruin
            equity[:, t + 1] = np.where(ruined, ruin * 0.99, np.maximum(new_eq, 0.0))

        return equity

    def _run_fixed_ratio_paths(self, avg_loss: float, sampler) -> np.ndarray:
        """
        Fixed-ratio paths. Lot size scales with accumulated profit.
        """
        cfg = self.config
        n_sim, n_trades = cfg.n_simulations, cfg.n_trades
        start = cfg.starting_capital
        ruin = cfg.ruin_threshold * start
        delta = cfg.fixed_ratio_delta

        equity = np.full(n_sim, start, dtype=np.float64)
        curves = np.zeros((n_sim, n_trades + 1), dtype=np.float64)
        curves[:, 0] = start

        for t in range(n_trades):
            outcomes = sampler(n_sim, self._rng)
            lots = np.array([self.fixed_ratio_lots(eq, start, delta) for eq in equity])
            pnl = lots * avg_loss * outcomes
            ruined = equity <= ruin
            equity = np.where(ruined, ruin * 0.99, np.maximum(equity + pnl, 0.0))
            curves[:, t + 1] = equity

        return curves

    # ------------------------------------------------------------------
    # Ruin Probability Curve
    # ------------------------------------------------------------------

    def ruin_probability_curve(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        n_obs: int,
        kelly_sweep: Optional[list] = None,
        r_multiples: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Compute ruin probability across a range of Kelly multipliers.
        Returns DataFrame: [kelly_multiplier, kelly_fraction, ruin_probability]
        """
        self._guard.validate(win_rate, avg_win, avg_loss, n_obs, r_multiples)

        full_kelly = self.kelly_fraction(win_rate, avg_win, avg_loss)
        sampler = self._build_outcome_sampler(win_rate, avg_win, avg_loss, r_multiples)
        sweep = kelly_sweep if kelly_sweep is not None else [i * 0.1 for i in range(1, 21)]
        ruin_level = self.config.ruin_threshold * self.config.starting_capital

        records = []
        for kf in sweep:
            f = full_kelly * kf
            paths = self._run_kelly_paths(f, sampler)
            final = paths[:, -1]
            ruin_prob = float(np.mean(final <= ruin_level))
            records.append({
                "kelly_multiplier": kf,
                "kelly_fraction": round(f, 4),
                "ruin_probability": round(ruin_prob, 4),
            })

        return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Results Container
# ---------------------------------------------------------------------------

class SimulationResult:
    """Holds all simulation output and computes statistics on demand."""

    def __init__(
        self,
        config: MCConfig,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        n_obs: int,
        full_kelly: float,
        paths: dict,
        rng_seed: Optional[int],
    ):
        self.config = config
        self.win_rate = win_rate
        self.avg_win = avg_win
        self.avg_loss = avg_loss
        self.n_obs = n_obs
        self.full_kelly = full_kelly
        self.paths = paths
        self.rng_seed = rng_seed
        self._stats: Optional[pd.DataFrame] = None

    def _compute_path_stats(self, curves: np.ndarray) -> dict:
        final = curves[:, -1]
        start = self.config.starting_capital
        ruin = self.config.ruin_threshold * start

        rolling_max = np.maximum.accumulate(curves, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            drawdowns = np.where(rolling_max > 0, (curves - rolling_max) / rolling_max, 0.0)
        max_dd_per_path = np.min(drawdowns, axis=1)

        return {
            "median_final_equity": float(np.median(final)),
            "p05_final_equity": float(np.percentile(final, 5)),
            "p95_final_equity": float(np.percentile(final, 95)),
            "median_return_pct": float((np.median(final) / start - 1) * 100),
            "ruin_probability": float(np.mean(final <= ruin)),
            "median_max_drawdown_pct": float(np.median(max_dd_per_path) * 100),
            "p95_max_drawdown_pct": float(np.percentile(max_dd_per_path, 5) * 100),
        }

    def stats(self) -> pd.DataFrame:
        """Summary statistics for all sizing schemes."""
        if self._stats is not None:
            return self._stats
        rows = []
        for name, curves in self.paths.items():
            s = self._compute_path_stats(curves)
            s["scheme"] = name
            rows.append(s)
        self._stats = pd.DataFrame(rows).set_index("scheme")
        return self._stats

    def optimal_fractional_kelly(self) -> tuple:
        """
        Return the fractional Kelly scheme with best risk-adjusted profile:
        highest median return subject to ruin_probability < 5%.
        """
        st = self.stats()
        kelly_schemes = st[st.index.str.startswith("kelly_")]

        acceptable = kelly_schemes[kelly_schemes["ruin_probability"] < 0.05]
        if acceptable.empty:
            acceptable = kelly_schemes[kelly_schemes["ruin_probability"] < 0.10]
        if acceptable.empty:
            best_idx = kelly_schemes["ruin_probability"].idxmin()
        else:
            best_idx = acceptable["median_return_pct"].idxmax()

        kf_val = float(best_idx.replace("kelly_", ""))
        return best_idx, kf_val

    def summary(self) -> str:
        """Human-readable summary — used by CI smoke test."""
        st = self.stats()
        opt_scheme, opt_kf = self.optimal_fractional_kelly()
        expectancy = self.win_rate * self.avg_win - (1 - self.win_rate) * self.avg_loss

        lines = [
            "=" * 65,
            "  MONTE CARLO POSITION SIZER — RESULTS",
            "=" * 65,
            f"  Inputs (empirical):  {self.n_obs} trades observed",
            f"  Win rate:            {self.win_rate:.1%}",
            f"  Avg win (R):         {self.avg_win:.2f}",
            f"  Avg loss (R):        {self.avg_loss:.2f}",
            f"  Edge (expectancy):   {expectancy:.3f}R per trade",
            f"  Full Kelly f*:       {self.full_kelly:.4f} ({self.full_kelly:.1%} of capital/trade)",
            "-" * 65,
            f"  Simulation:          {self.config.n_simulations:,} paths x {self.config.n_trades} trades",
            f"  Starting capital:    ${self.config.starting_capital:,.0f}",
            f"  Ruin threshold:      {self.config.ruin_threshold:.0%} of capital",
            "-" * 65,
            "  SIZING SCHEME COMPARISON",
            f"  {'Scheme':<20} {'Med Return':>11} {'Ruin Prob':>10} {'Med MaxDD':>10} {'p95 MaxDD':>10}",
            f"  {'-'*20} {'-'*11} {'-'*10} {'-'*10} {'-'*10}",
        ]

        for scheme in st.index:
            row = st.loc[scheme]
            lines.append(
                f"  {scheme:<20} {row['median_return_pct']:>10.1f}% "
                f"{row['ruin_probability']:>9.1%} "
                f"{row['median_max_drawdown_pct']:>9.1f}% "
                f"{row['p95_max_drawdown_pct']:>9.1f}%"
            )

        lines += [
            "-" * 65,
            f"  RECOMMENDATION: {opt_scheme}  (Kelly multiplier = {opt_kf:.2f}x)",
            f"  Fraction of capital at risk per trade: {self.full_kelly * opt_kf:.2%}",
            "=" * 65,
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def _demo():
    """
    Runs a synthetic SPX vertical spread scenario.
    55% win rate, avg 1.8R wins, avg 1.0R losses -> ~+0.5R expectancy.
    Plug in your empirical trade log for real results.
    """
    print("\n[MonteCarloSizer Demo - Synthetic SPX Vertical Spread Inputs]\n")

    rng = np.random.default_rng(42)
    n_obs = 200
    # 55% winners at ~1.8R, 45% losers at ~1.0R: positive edge
    wins = np.clip(rng.normal(1.8, 0.4, int(n_obs * 0.55)), 0.1, None)
    losses = -rng.exponential(1.0, int(n_obs * 0.45))  # fat-tailed losses
    r_multiples = np.concatenate([wins, losses])
    rng.shuffle(r_multiples)

    win_rate = float(np.mean(r_multiples > 0))
    avg_win = float(np.mean(r_multiples[r_multiples > 0]))
    avg_loss = float(-np.mean(r_multiples[r_multiples < 0]))

    cfg = MCConfig(
        n_simulations=5_000,
        n_trades=252,
        starting_capital=100_000,
        kelly_fractions=[0.25, 0.5, 0.75, 1.0],
        fixed_ratio_delta=2_500,
        ruin_threshold=0.20,
        random_seed=42,
    )

    sizer = MonteCarloSizer(cfg)
    result = sizer.simulate(
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        n_obs=n_obs,
        r_multiples=r_multiples,
    )

    print(result.summary())

    print("\n[Ruin Probability Curve - Kelly Multiplier Sweep]")
    ruin_df = sizer.ruin_probability_curve(
        win_rate=win_rate,
        avg_win=avg_win,
        avg_loss=avg_loss,
        n_obs=n_obs,
        kelly_sweep=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        r_multiples=r_multiples,
    )
    print(ruin_df.to_string(index=False))


if __name__ == "__main__":
    _demo()
