import numpy as np
import pandas as pd
import pytest

from stock_ml import FEATURE_COLUMNS, make_features, train_and_predict, validate_ticker


def synthetic_frame(rows: int = 400) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=rows)
    close = (
        100
        + np.linspace(0, 20, rows)
        + 5 * np.sin(np.arange(rows) / 5)
        + np.arange(rows) % 7
    )
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=dates,
    )


def test_validate_ticker() -> None:
    assert validate_ticker("spy") == "SPY"
    with pytest.raises(ValueError):
        validate_ticker("AAPL")


def test_target_uses_next_close() -> None:
    frame = synthetic_frame(50)
    featured = make_features(frame)
    for position in (10, 20, 30):
        expected = int(frame["Close"].iloc[position + 1] > frame["Close"].iloc[position])
        assert featured["target_up"].iloc[position] == expected
    assert pd.isna(featured["target_up"].iloc[-1])


def test_features_do_not_use_future() -> None:
    frame = synthetic_frame(100)
    baseline = make_features(frame)
    changed = frame.copy()
    changed.loc[changed.index[60] :, "Close"] += 50
    updated = make_features(changed)
    pd.testing.assert_frame_equal(
        baseline[FEATURE_COLUMNS].iloc[:60],
        updated[FEATURE_COLUMNS].iloc[:60],
    )


def test_train_and_predict() -> None:
    result = train_and_predict(synthetic_frame(), min_samples=100)
    assert result["direction"] in {"hausse", "baisse"}
    assert 0 <= result["probability_up"] <= 1
    assert 0 <= result["confidence"] <= 1
    assert 0 <= result["metrics"]["accuracy"] <= 1
    assert result["metrics"]["test_samples"] > 0
    assert set(result["features"]) == set(FEATURE_COLUMNS)


def test_insufficient_history() -> None:
    with pytest.raises(ValueError, match="insuffisant"):
        train_and_predict(synthetic_frame(60), min_samples=100)
