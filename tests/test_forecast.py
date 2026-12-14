import numpy as np
import pytest

from app.tools.forecast import fit_forecast


def test_linear_ramp_predicts_exact_crossing() -> None:
    t = np.arange(0, 60)
    y = 0.5 + 0.01 * t  # reaches 1.25 at t = 75 -> 16 minutes after t = 59
    out = fit_forecast(t, y, limit=1.25)
    assert out["status"] == "will_cross"
    assert out["minutes_to_limit"] == pytest.approx(16.0, abs=0.2)
    assert out["confidence"] == "high"


def test_exponential_growth_prefers_exponential_model() -> None:
    t = np.arange(0, 60)
    y = 5 * np.exp(0.03 * t)  # ~29.5 at t = 59; reaches 50 at ln(10)/0.03 = 76.75
    out = fit_forecast(t, y, limit=50)
    assert out["model"] == "exponential"
    assert out["minutes_to_limit"] == pytest.approx(17.75, abs=0.5)


def test_falling_trend_is_not_expected_to_cross() -> None:
    t = np.arange(0, 60)
    out = fit_forecast(t, 1.0 - 0.005 * t, limit=1.25)
    assert out["status"] == "not_expected"
    assert out["minutes_to_limit"] is None


def test_crossing_beyond_horizon_is_not_reported() -> None:
    t = np.arange(0, 60)
    out = fit_forecast(t, 0.3 + 0.0001 * t, limit=1.25)  # ~9000 minutes away
    assert out["status"] == "not_expected"


def test_already_exceeded() -> None:
    t = np.arange(0, 30)
    out = fit_forecast(t, np.full(30, 1.4) + 0.001 * t, limit=1.25)
    assert out["status"] == "already_exceeded"
    assert out["minutes_to_limit"] == 0.0


def test_oxygen_falling_toward_lower_limit() -> None:
    t = np.arange(0, 60)
    y = 20.5 - 0.02 * t  # 19.32 at t = 59; reaches 19.0 at t = 75
    out = fit_forecast(t, y, limit=19.0, direction="below")
    assert out["status"] == "will_cross"
    assert out["minutes_to_limit"] == pytest.approx(16.0, abs=0.5)


def test_noisy_flat_signal_has_low_confidence() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0, 60)
    out = fit_forecast(t, 0.3 + rng.normal(0, 0.05, 60), limit=1.25)
    assert out["confidence"] == "low"


def test_insufficient_data() -> None:
    out = fit_forecast(np.arange(5), np.ones(5), limit=1.25)
    assert out["status"] == "insufficient_data"
