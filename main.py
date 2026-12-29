from __future__ import annotations

import asyncio
import sys
from typing import Literal

from mistralai import agents

from stock_ml import load_ohlcv, train_and_predict, validate_ticker


@agents.tool
def get_market_data(ticker: Literal["SPY", "QQQ"] = "SPY") -> dict:
    """Donne un aperçu des données historiques quotidiennes de SPY ou QQQ."""
    try:
        normalized = validate_ticker(ticker)
        frame = load_ohlcv(normalized)
    except ValueError as error:
        raise agents.ToolError(str(error)) from error
    latest = frame.iloc[-1]
    return {
        "ticker": normalized,
        "rows": int(len(frame)),
        "latest_date": frame.index[-1].strftime("%Y-%m-%d"),
        "latest_close": round(float(latest["Close"]), 2),
        "last_5_close": [round(float(value), 2) for value in frame["Close"].tail(5)],
    }


@agents.tool
def predict_next_day(ticker: Literal["SPY", "QQQ"] = "SPY") -> dict:
    """Prédict la direction hausse/baisse de la prochaine séance de SPY ou QQQ."""
    try:
        normalized = validate_ticker(ticker)
        frame = load_ohlcv(normalized)
        prediction = train_and_predict(frame)
    except ValueError as error:
        raise agents.ToolError(str(error)) from error
    return {"ticker": normalized, **prediction}


agent = agents.Agent(
    model="mistral-large-latest",
    name="stock-ml-agent",
    instructions=(
        "Tu es un assistant d'aide à la décision boursière. "
        "Utilise predict_next_day pour SPY ou QQQ. "
        "Réponds en français avec la direction prévue, la probabilité de hausse, "
        "la confiance, les métriques sur données non vues et les features principales. "
        "Mentionne clairement les limites et ne donne pas de conseil financier personnalisé. "
        "N'exécute aucun ordre et n'invente jamais de données."
    ),
    tools=[get_market_data, predict_next_day],
)


async def main() -> None:
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"
    match await agent.run(f"Prédis la tendance J+1 de {ticker}."):
        case agents.Completed(text=text):
            print(text)
        case agents.Failed(error=error):
            print(f"Erreur : {error.message}")


if __name__ == "__main__":
    asyncio.run(main())
