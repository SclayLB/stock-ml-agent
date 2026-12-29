# stock-ml-agent

Prototype local d'agent IA qui prédit la tendance **hausse/baisse de la prochaine séance** pour SPY ou QQQ avec un modèle de régression logistique.

## Fonctionnement

- Télécharge les données historiques quotidiennes avec `yfinance`.
- Crée des features à partir des rendements, moyennes mobiles et volatilité.
- Évalue le modèle sur les dernières observations, dans l'ordre chronologique, pour limiter les fuites de données.
- Retourne la direction prévue, la probabilité de hausse, la confiance et les métriques de validation.

## Installation

```bash
uv sync
cp .env.example .env
```

Renseignez `MISTRAL_API_KEY` dans `.env`, sans la commiter.

## Exécution

```bash
uv run --env-file .env agents chat
```

Ou une prédiction en une commande :

```bash
uv run --env-file .env python main.py SPY
```

## Tests

```bash
uv run pytest
```

## Limites

Prototype d'aide à la décision, sans garantie de performance et sans conseil financier personnalisé. Aucun ordre n'est exécuté automatiquement.
