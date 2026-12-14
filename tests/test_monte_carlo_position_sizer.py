"""
pytest suite for MonteCarloSizer
Target: 40+ tests, 80%+ coverage

Sections:
  TestConfig          — MCConfig validation at init
  TestEmpiricalGuard  — EmpiricalInputGuard enforcement
  TestKellyMath       — Kelly formula correctness
  TestFixedRatio      — Fixed-ratio lot calculation
  TestSimulation      — Simulation output shape and properties
  TestRuinCurve       — ruin_probability_curve output
  TestSimulationResult— SimulationResult stats and summary
  TestEdgeCases       — NaN, zero division, boundary inputs
  TestIntegration     — Full end-to-end run on synthetic data
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from monte_carlo_position_sizer import (
    EmpiricalInputGuard,
    MCConfig,
    MonteCarloSizer,
    SimulationResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_cfg():
    return MCConfig(
        n_simulations=200,
        n_trades=50,
        starting_capital=100_000,
        kelly_fractions=[0.25, 0.5, 1.0],
        fixed_ratio_delta=2_500,
        ruin_threshold=0.20,
        random_seed=0,
    )


@pytest.fixture
def sizer(small_cfg):
    return MonteCarloSizer(small_cfg)


@pytest.fixture
def synthetic_r():
    rng = np.random.default_rng(99)
    wins = rng.normal(0.8, 0.15, 90)
    losses = -rng.exponential(1.2, 60)
    rm = np.concatenate([wins, losses])
    rng.shuffle(rm)
    return rm


@pytest.fixture
def empirical_inputs(synthetic_r):
    win_rate = float(np.mean(synthetic_r > 0))
    avg_win = float(np.mean(synthetic_r[synthetic_r > 0]))
    avg_loss = float(-np.mean(synthetic_r[synthetic_r < 0]))
    return win_rate, avg_win, avg_loss


# ===========================================================================
# TestConfig
# ===========================================================================

class TestConfig:
    def test_defaults_valid(self):
        cfg = MCConfig()
        assert cfg.n_simulations == 10_000
        assert cfg.n_trades == 252
        assert cfg.ruin_threshold == 0.20

    def test_rejects_too_few_simulations(self):
        with pytest.raises(ValueError):
            MCConfig(n_simulations=50)

    def test_rejects_zero_trades(self):
        with pytest.raises(ValueError):
            MCConfig(n_trades=0)

    def test_rejects_negative_trades(self):
        with pytest.raises(ValueError):
            MCConfig(n_trades=-1)

    def test_rejects_excessive_trades(self):
        with pytest.raises(ValueError):
            MCConfig(n_trades=10_001)

    def test_rejects_nonpositive_capital(self):
        with pytest.raises(ValueError):
            MCConfig(starting_capital=0)

    def test_rejects_negative_capital(self):
        with pytest.raises(ValueError):
            MCConfig(starting_capital=-5000)

    def test_rejects_ruin_at_zero(self):
        with pytest.raises(ValueError):
            MCConfig(ruin_threshold=0.0)

    def test_rejects_ruin_at_one(self):
        with pytest.raises(ValueError):
            MCConfig(ruin_threshold=1.0)

    def test_rejects_nonpositive_delta(self):
        with pytest.raises(ValueError):
            MCConfig(fixed_ratio_delta=0)

    def test_rejects_nonpositive_kelly_fraction(self):
        with pytest.raises(ValueError):
            MCConfig(kelly_fractions=[0.5, -0.1])

    def test_accepts_exact_boundary_trades(self):
        cfg = MCConfig(n_trades=10_000)
        assert cfg.n_trades == 10_000

    def test_custom_kelly_fractions_stored(self):
        cfg = MCConfig(kelly_fractions=[0.1, 0.2, 0.3])
        assert cfg.kelly_fractions == [0.1, 0.2, 0.3]


# ===========================================================================
# TestEmpiricalGuard
# ===========================================================================

class TestEmpiricalGuard:
    def setup_method(self):
        self.guard = EmpiricalInputGuard()

    def test_valid_inputs_pass(self):
        self.guard.validate(0.55, 1.5, 1.0, 100)

    def test_rejects_win_rate_zero(self):
        with pytest.raises(ValueError):
            self.guard.validate(0.0, 1.0, 1.0, 50)

    def test_rejects_win_rate_one(self):
        with pytest.raises(ValueError):
            self.guard.validate(1.0, 1.0, 1.0, 50)

    def test_rejects_win_rate_negative(self):
        with pytest.raises(ValueError):
            self.guard.validate(-0.1, 1.0, 1.0, 50)

    def test_rejects_nonpositive_avg_win(self):
        with pytest.raises(ValueError):
            self.guard.validate(0.5, 0.0, 1.0, 50)

    def test_rejects_nonpositive_avg_loss(self):
        with pytest.raises(ValueError):
            self.guard.validate(0.5, 1.0, 0.0, 50)

    def test_rejects_very_small_n_obs(self):
        with pytest.raises(ValueError):
            self.guard.validate(0.5, 1.0, 1.0, 5)

    def test_warns_below_minimum_obs(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.guard.validate(0.5, 1.0, 1.0, 20)
        assert any(issubclass(x.category, UserWarning) for x in w)

    def test_no_warning_at_minimum(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.guard.validate(0.5, 1.0, 1.0, 30)
        assert not any("sampling variance" in str(x.message) for x in w)

    def test_rejects_inconsistent_r_multiples_win_rate(self):
        rm = np.concatenate([np.ones(30), -np.ones(70)])  # 30% win rate
        with pytest.raises(ValueError):
            self.guard.validate(0.7, 1.0, 1.0, 100, r_multiples=rm)

    def test_rejects_mismatched_r_multiples_length(self):
        rm = np.ones(50)
        with pytest.raises(ValueError):
            self.guard.validate(1.0, 1.0, 1.0, 100, r_multiples=rm)

    def test_consistent_r_multiples_pass(self):
        rm = np.concatenate([np.ones(55), -np.ones(45)])
        np.random.shuffle(rm)
        self.guard.validate(0.55, 1.0, 1.0, 100, r_multiples=rm)


# ===========================================================================
# TestKellyMath
# ===========================================================================

class TestKellyMath:
    def test_known_value(self):
        # p=0.6, b=1 (1:1 payoff): f* = 0.6 - 0.4 = 0.2
        f = MonteCarloSizer.kelly_fraction(0.6, 1.0, 1.0)
        assert abs(f - 0.20) < 1e-9

    def test_negative_edge_clipped_to_zero(self):
        # Win rate too low to be profitable
        f = MonteCarloSizer.kelly_fraction(0.3, 1.0, 1.0)
        assert f == 0.0

    def test_extreme_win_rate_capped_at_one(self):
        f = MonteCarloSizer.kelly_fraction(0.99, 10.0, 1.0)
        assert f <= 1.0

    def test_zero_avg_loss_raises(self):
        with pytest.raises(ZeroDivisionError):
            MonteCarloSizer.kelly_fraction(0.6, 1.0, 0.0)

    def test_symmetry_with_higher_win_rate(self):
        f1 = MonteCarloSizer.kelly_fraction(0.55, 1.0, 1.0)
        f2 = MonteCarloSizer.kelly_fraction(0.60, 1.0, 1.0)
        assert f2 > f1

    def test_return_is_float(self):
        f = MonteCarloSizer.kelly_fraction(0.55, 1.5, 1.0)
        assert isinstance(f, float)


# ===========================================================================
# TestFixedRatio
# ===========================================================================

class TestFixedRatio:
    def test_at_starting_capital_returns_one(self):
        lots = MonteCarloSizer.fixed_ratio_lots(100_000, 100_000, 2_500)
        assert lots == 1.0

    def test_lots_increase_with_profit(self):
        lots_base = MonteCarloSizer.fixed_ratio_lots(100_000, 100_000, 2_500)
        lots_profit = MonteCarloSizer.fixed_ratio_lots(110_000, 100_000, 2_500)
        assert lots_profit > lots_base

    def test_below_starting_capital_stays_at_one(self):
        lots = MonteCarloSizer.fixed_ratio_lots(90_000, 100_000, 2_500)
        assert lots == 1.0

    def test_return_is_float(self):
        lots = MonteCarloSizer.fixed_ratio_lots(105_000, 100_000, 2_500)
        assert isinstance(lots, float)


# ===========================================================================
# TestSimulation
# ===========================================================================

class TestSimulation:
    def test_output_is_simulation_result(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        assert isinstance(result, SimulationResult)

    def test_paths_have_correct_shape(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        for name, curves in result.paths.items():
            assert curves.shape == (sizer.config.n_simulations, sizer.config.n_trades + 1), \
                f"Scheme {name} has wrong shape {curves.shape}"

    def test_equity_starts_at_starting_capital(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        for name, curves in result.paths.items():
            assert np.allclose(curves[:, 0], sizer.config.starting_capital), \
                f"Scheme {name} doesn't start at starting_capital"

    def test_equity_stays_nonnegative(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        for name, curves in result.paths.items():
            assert np.all(curves >= 0), f"Scheme {name} has negative equity"

    def test_full_kelly_stored(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        expected = MonteCarloSizer.kelly_fraction(win_rate, avg_win, avg_loss)
        assert abs(result.full_kelly - expected) < 1e-9

    def test_scheme_names_present(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        assert "kelly_0.25" in result.paths
        assert "kelly_1.00" in result.paths
        assert "fixed_ratio" in result.paths

    def test_bernoulli_sampler_used_without_r_multiples(self, small_cfg):
        sizer = MonteCarloSizer(small_cfg)
        result = sizer.simulate(0.55, 1.5, 1.0, 50)  # no r_multiples
        assert isinstance(result, SimulationResult)


# ===========================================================================
# TestRuinCurve
# ===========================================================================

class TestRuinCurve:
    def test_returns_dataframe(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, len(synthetic_r),
            kelly_sweep=[0.5, 1.0], r_multiples=synthetic_r
        )
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, len(synthetic_r),
            kelly_sweep=[0.5, 1.0], r_multiples=synthetic_r
        )
        assert set(df.columns) == {"kelly_multiplier", "kelly_fraction", "ruin_probability"}

    def test_ruin_probability_in_unit_interval(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, len(synthetic_r),
            kelly_sweep=[0.25, 0.5, 1.0, 2.0], r_multiples=synthetic_r
        )
        assert (df["ruin_probability"] >= 0).all()
        assert (df["ruin_probability"] <= 1).all()

    def test_ruin_increases_with_leverage(self, sizer, empirical_inputs, synthetic_r):
        """Higher Kelly multiplier should (in expectation) have higher ruin prob."""
        win_rate, avg_win, avg_loss = empirical_inputs
        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, len(synthetic_r),
            kelly_sweep=[0.25, 2.0], r_multiples=synthetic_r
        )
        low_lev = df[df["kelly_multiplier"] == 0.25]["ruin_probability"].values[0]
        high_lev = df[df["kelly_multiplier"] == 2.0]["ruin_probability"].values[0]
        assert high_lev >= low_lev

    def test_row_count_matches_sweep(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        sweep = [0.25, 0.5, 0.75, 1.0]
        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, len(synthetic_r),
            kelly_sweep=sweep, r_multiples=synthetic_r
        )
        assert len(df) == len(sweep)


# ===========================================================================
# TestSimulationResult
# ===========================================================================

class TestSimulationResult:
    def test_stats_returns_dataframe(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        st = result.stats()
        assert isinstance(st, pd.DataFrame)

    def test_stats_cached(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        st1 = result.stats()
        st2 = result.stats()
        assert st1 is st2  # same object returned

    def test_stats_contains_required_columns(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        st = result.stats()
        required = {
            "median_final_equity", "p05_final_equity", "p95_final_equity",
            "median_return_pct", "ruin_probability",
            "median_max_drawdown_pct", "p95_max_drawdown_pct"
        }
        assert required.issubset(set(st.columns))

    def test_ruin_probability_in_bounds(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        st = result.stats()
        assert (st["ruin_probability"] >= 0).all()
        assert (st["ruin_probability"] <= 1).all()

    def test_p05_le_median_le_p95(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        st = result.stats()
        assert (st["p05_final_equity"] <= st["median_final_equity"]).all()
        assert (st["median_final_equity"] <= st["p95_final_equity"]).all()

    def test_optimal_fractional_kelly_returns_tuple(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        opt = result.optimal_fractional_kelly()
        assert isinstance(opt, tuple)
        assert len(opt) == 2

    def test_optimal_scheme_name_starts_with_kelly(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        scheme_name, _ = result.optimal_fractional_kelly()
        assert scheme_name.startswith("kelly_")

    def test_summary_is_string(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        s = result.summary()
        assert isinstance(s, str)
        assert len(s) > 0

    def test_summary_contains_key_fields(self, sizer, empirical_inputs, synthetic_r):
        win_rate, avg_win, avg_loss = empirical_inputs
        result = sizer.simulate(win_rate, avg_win, avg_loss, len(synthetic_r), synthetic_r)
        s = result.summary()
        assert "Win rate" in s
        assert "Full Kelly" in s
        assert "RECOMMENDATION" in s


# ===========================================================================
# TestEdgeCases
# ===========================================================================

class TestEdgeCases:
    def test_very_low_win_rate_produces_negative_kelly(self):
        # Kelly should clip to 0 for losing strategies
        f = MonteCarloSizer.kelly_fraction(0.1, 1.0, 1.0)
        assert f == 0.0

    def test_simulate_with_barely_minimum_n_obs(self, sizer):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = sizer.simulate(0.55, 1.5, 1.0, 15)
        assert isinstance(result, SimulationResult)

    def test_single_kelly_fraction_config(self):
        cfg = MCConfig(
            n_simulations=100, n_trades=20,
            kelly_fractions=[0.5], random_seed=1
        )
        sizer = MonteCarloSizer(cfg)
        result = sizer.simulate(0.55, 1.5, 1.0, 50)
        assert "kelly_0.50" in result.paths

    def test_large_fixed_ratio_delta_conservative(self, small_cfg):
        """Very large delta => lots barely exceed 1 — conservative sizing."""
        sizer = MonteCarloSizer(small_cfg)
        lots_small_delta = MonteCarloSizer.fixed_ratio_lots(200_000, 100_000, 1_000)
        lots_large_delta = MonteCarloSizer.fixed_ratio_lots(200_000, 100_000, 100_000)
        assert lots_small_delta > lots_large_delta

    def test_ruin_threshold_at_boundary_values(self):
        cfg = MCConfig(n_simulations=100, n_trades=10, ruin_threshold=0.01)
        assert cfg.ruin_threshold == 0.01
        cfg2 = MCConfig(n_simulations=100, n_trades=10, ruin_threshold=0.99)
        assert cfg2.ruin_threshold == 0.99


# ===========================================================================
# TestIntegration
# ===========================================================================

class TestIntegration:
    def test_full_run_produces_coherent_output(self):
        """End-to-end: build, simulate, check stats, check summary."""
        rng = np.random.default_rng(7)
        n_obs = 150
        wins = rng.normal(1.2, 0.3, 90)
        losses = -rng.exponential(1.0, 60)
        rm = np.concatenate([wins, losses])
        rng.shuffle(rm)

        win_rate = float(np.mean(rm > 0))
        avg_win = float(np.mean(rm[rm > 0]))
        avg_loss = float(-np.mean(rm[rm < 0]))

        cfg = MCConfig(
            n_simulations=500,
            n_trades=100,
            starting_capital=50_000,
            kelly_fractions=[0.25, 0.5],
            fixed_ratio_delta=1_000,
            ruin_threshold=0.25,
            random_seed=7,
        )
        sizer = MonteCarloSizer(cfg)
        result = sizer.simulate(win_rate, avg_win, avg_loss, n_obs, rm)

        st = result.stats()
        assert st is not None
        assert not st.isnull().all().all()

        summary = result.summary()
        assert "RECOMMENDATION" in summary

        opt_scheme, opt_kf = result.optimal_fractional_kelly()
        assert 0 < opt_kf <= 1.0

    def test_ruin_curve_integration(self):
        """Ruin curve sweep completes without error."""
        rng = np.random.default_rng(13)
        n_obs = 100
        wins = rng.normal(0.9, 0.2, 55)
        losses = -rng.exponential(1.1, 45)
        rm = np.concatenate([wins, losses])
        rng.shuffle(rm)

        win_rate = float(np.mean(rm > 0))
        avg_win = float(np.mean(rm[rm > 0]))
        avg_loss = float(-np.mean(rm[rm < 0]))

        cfg = MCConfig(n_simulations=300, n_trades=60, random_seed=13)
        sizer = MonteCarloSizer(cfg)

        df = sizer.ruin_probability_curve(
            win_rate, avg_win, avg_loss, n_obs,
            kelly_sweep=[0.25, 0.5, 1.0, 1.5, 2.0],
            r_multiples=rm,
        )
        assert len(df) == 5
        assert df["ruin_probability"].between(0, 1).all()
