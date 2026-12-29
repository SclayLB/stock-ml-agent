from __future__ import annotations

from typing import Any

import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SUPPORTED_TICKERS = ("SPY", "QQQ")
FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_20d",
    "ma_10_ratio",
    "ma_20_ratio",
    "volatility_20",
]
MIN_SAMPLES = 250
OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def validate_ticker(ticker: str) -> str:
    normalized = ticker.upper()
    if normalized not in SUPPORTED_TICKERS:
        raise ValueError("Ticker non supporté. Choisissez SPY ou QQQ.")
    return normalized


def load_ohlcv(ticker: str, period: str = "5y") -> pd.DataFrame:
    ticker = validate_ticker(ticker)
    history = yf.Ticker(ticker).history(
        period=period,
        interval="1d",
        auto_adjust=False,
    )
    if history.empty:
        raise ValueError(f"Aucune donnée historique récupérée pour {ticker}.")
    missing = [column for column in OHLCV_COLUMNS if column not in history.columns]
    if missing:
        raise ValueError(f"Données incomplètes pour {ticker} : colonnes manquantes {missing}.")
    frame = history[OHLCV_COLUMNS].copy()
    index = pd.to_datetime(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame.index = index.normalize()
    frame = frame.sort_index().dropna(subset=["Close"])
    if frame.empty:
        raise ValueError(f"Aucune donnée exploitable pour {ticker}.")
    return frame


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    if "Close" not in frame.columns:
        raise ValueError("La colonne Close est requise.")
    data = frame.copy()
    close = data["Close"].astype(float)
    data["return_1d"] = close.pct_change()
    data["return_5d"] = close.pct_change(5)
    data["return_20d"] = close.pct_change(20)
    data["ma_10_ratio"] = close / close.rolling(10).mean() - 1
    data["ma_20_ratio"] = close / close.rolling(20).mean() - 1
    data["volatility_20"] = data["return_1d"].rolling(20).std()
    next_close = close.shift(-1)
    data["target_up"] = (next_close > close).astype(int).where(next_close.notna())
    return data


def _new_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )


def train_and_predict(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    min_samples: int = MIN_SAMPLES,
) -> dict[str, Any]:
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1.")
    featured = make_features(frame).sort_index()
    labeled = featured.dropna(subset=FEATURE_COLUMNS + ["target_up"]).copy()
    labeled["target_up"] = labeled["target_up"].astype(int)
    if len(labeled) < min_samples:
        raise ValueError(
            f"Historique insuffisant : {len(labeled)} échantillons exploitables, {min_samples} requis."
        )
    if labeled["target_up"].nunique() < 2:
        raise ValueError("Les deux classes hausse/baisse sont nécessaires pour entraîner le modèle.")

    split = int(len(labeled) * (1 - test_size))
    split = max(1, min(split, len(labeled) - 1))
    train = labeled.iloc[:split]
    test = labeled.iloc[split:]
    if train["target_up"].nunique() < 2:
        raise ValueError("La partie entraînement ne contient pas les deux classes.")

    model = _new_model()
    model.fit(train[FEATURE_COLUMNS], train["target_up"])
    test_proba_up = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    test_predictions = (test_proba_up >= 0.5).astype(int)
    balanced_accuracy = None
    if test["target_up"].nunique() == 2:
        balanced_accuracy = round(
            float(balanced_accuracy_score(test["target_up"], test_predictions)),
            4,
        )

    final_model = _new_model()
    final_model.fit(labeled[FEATURE_COLUMNS], labeled["target_up"])
    unlabeled = featured[
        featured["target_up"].isna()
        & featured[FEATURE_COLUMNS].notna().all(axis=1)
    ]
    if unlabeled.empty:
        raise ValueError("Aucune ligne récente exploitable pour la prédiction.")
    latest = unlabeled.iloc[-1]
    latest_features = latest[FEATURE_COLUMNS].to_frame().T
    probability_up = float(final_model.predict_proba(latest_features)[0, 1])
    direction = "hausse" if probability_up >= 0.5 else "baisse"
    confidence = probability_up if direction == "hausse" else 1 - probability_up

    return {
        "as_of": latest.name.strftime("%Y-%m-%d"),
        "target": "prochaine_seance",
        "direction": direction,
        "probability_up": round(probability_up, 4),
        "confidence": round(float(confidence), 4),
        "latest_close": round(float(latest["Close"]), 2),
        "model": "regression_logistique",
        "metrics": {
            "accuracy": round(float(accuracy_score(test["target_up"], test_predictions)), 4),
            "balanced_accuracy": balanced_accuracy,
            "brier_score": round(float(brier_score_loss(test["target_up"], test_proba_up)), 4),
            "train_samples": int(len(train)),
            "test_samples": int(len(test)),
            "test_start": test.index[0].strftime("%Y-%m-%d"),
            "test_end": test.index[-1].strftime("%Y-%m-%d"),
        },
        "features": {
            column: round(float(latest[column]), 6)
            for column in FEATURE_COLUMNS
        },
        "warning": "Prototype d'aide à la décision, pas un conseil financier.",
    }
