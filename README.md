# CausalLens — Causal Discovery from Observational Data

Recover causal graphs from raw macroeconomic data using constraint-based and score-based algorithms. No experiments, no interventions — purely observational.

## Algorithms

| Algorithm | Type | Description |
|-----------|------|-------------|
| **PC** | Constraint-based | Runs conditional independence tests (Fisher-Z / KCI) to orient edges |
| **GES** | Score-based | Greedy search over Markov equivalence classes, maximizes BIC |
| **FCI** | Constraint-based | Extends PC to handle latent confounders, returns a PAG |
| **Ensemble** | Hybrid | Runs all three, builds consensus by majority vote |

## Dataset

World Bank macroeconomic indicators (2000–2022), 10 countries, 10 variables:
- GDP Growth, Inflation (CPI), Unemployment, Trade Openness
- Government Expenditure, FDI Inflows, Current Account Balance
- Gross Savings, Lending Interest Rate, Broad Money Growth

Falls back to a structurally-grounded synthetic dataset if the API is unavailable.

## Results (PC, Fisher-Z, α=0.05)

Key causal relationships discovered:
- **Interest Rate → GDP Growth** (monetary policy transmission)
- **GDP Growth → Unemployment** (Okun's Law)
- **GDP Growth → Gross Savings** (income-savings link)
- **Gov. Expenditure → GDP Growth** (Keynesian multiplier)
- **Money Growth → Inflation** (quantity theory of money)

## Setup

```bash
pip install causal-learn flask flask-cors numpy pandas scipy statsmodels networkx plotly wbgapi
python run.py
```

Opens at `http://localhost:5050`

## Structure

```
causal_engine/
  data_loader.py    # World Bank fetch, preprocessing, stationarity
  algorithms.py     # PC, GES, FCI, Ensemble implementations
  visualizer.py     # Plotly + Matplotlib DAG rendering
app.py              # Flask REST API
frontend/
  index.html
  style.css
  app.js
run.py              # One-command launcher
```

## Requirements

- Python 3.10+
- causal-learn 0.1.4.x
- numpy, pandas, scipy, statsmodels, networkx, plotly, flask

## License

MIT
