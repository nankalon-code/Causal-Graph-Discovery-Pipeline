# CausalLens — Causal Discovery & Inference Suite

CausalLens is an advanced, production-grade macroeconomic causal discovery and inference engine. It transitions observational timeseries and structural data into rigorous causal DAGs using state-of-the-art constraint-based, score-based, time-series, and structural equation modeling (SEM) frameworks.

## 🚀 Key Visualizations

### Discovered Causal Graph (DAG)
![Causal Graph Discovery](docs/assets/dashboard_dag.png)

### Average Treatment Effect (ATE) Estimation via DoWhy
![Average Treatment Effect](docs/assets/dashboard_ate.png)

### Invariant Causal Prediction (ICP) Analysis
![Invariant Causal Prediction](docs/assets/dashboard_icp.png)

---

## ⚡ Key Features

1. **CPDAG Discovery (Markov Equivalence Class):**
   * **PC Algorithm:** Employs conditional independence tests (Fisher-Z or non-linear KCI) to orient edges.
   * **GES (Greedy Equivalence Search):** Score-based search maximizing Bayesian Information Criterion (BIC).
   * **FCI (Fast Causal Inference):** Extends PC to handle latent confounders, producing a Partial Ancestral Graph (PAG).
   * **Ensemble Consensus:** Combines algorithms with an adjustable majority-vote threshold and direction tie-breakers.

2. **Full DAG Orientation (DirectLiNGAM):**
   * Exploits the non-Gaussianity of real-world macroeconomic residuals to uniquely orient all causal directions, completely removing equivalence class ambiguity.

3. **Time-Series Causal Discovery (PCMCI / VAR-LiNGAM):**
   * Discovers both contemporaneous and lagged causal links across temporal horizons, crucial for lagged macroeconomic policies (e.g., Lending Rate changes propagating to GDP Growth).

4. **Rigorous Uncertainty & Stability Selection:**
   * Runs bootstrap subsampling ($B=50$) to evaluate edge selection probabilities, minimizing false-discovery rates.

5. **Downstream Causal Inference (DoWhy ATE & ICP):**
   * **ATE Quantification:** Uses DoWhy backdoor adjustment sets to estimate the actual policy impact (e.g., "$1\%$ interest rate hike $\rightarrow -0.3\%$ GDP growth").
   * **Invariant Causal Prediction (ICP):** Discovers direct causal parents invariant across country environments, establishing robust out-of-distribution causal models.

---

## 🛠️ Repository Structure

```
.
├── app.py                     # Flask Orchestration layer (Thread-safe, session-isolated caching)
├── run.py                     # Entry point (auto-configures environment variables)
├── requirements.txt           # Version-pinned dependencies
├── causal_engine/
│   ├── data_loader.py         # World Bank API fetch & stationarity preprocessing
│   ├── algorithms.py          # PC, GES, FCI, and Ensemble Consensus
│   ├── stability.py           # Stability selection via bootstrap subsampling
│   ├── lingam_discovery.py    # DirectLiNGAM and VAR-LiNGAM
│   ├── time_series.py         # PCMCI for lagged temporal graph discovery
│   └── effect_estimation.py   # DoWhy ATE and Invariant Causal Prediction (ICP)
├── tests/
│   └── test_causal_engine.py  # Comprehensive unit and integration test suite
└── docs/
    └── assets/                # Dashboard visualizations & screenshots
```

---

## 📦 Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/nankalon-code/Causal-Graph-Discovery-Pipeline.git
   cd Causal-Graph-Discovery-Pipeline
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch CausalLens Dashboard:**
   ```bash
   python run.py
   ```
   Opens automatically at `http://localhost:5050` with a pitch-black, high-end minimalist design.

---

## 🧪 Running Unit & Integration Tests

The test suite validates data loader sanitization, stationarity differencing, algorithm outputs, stability selection probabilities, LiNGAM DAG orientation, ATE estimation keys, and ICP environment invariants.

Run tests with:
```bash
python -m unittest tests/test_causal_engine.py
```

---

## 🌟 GitHub Repository Setup Guide

To optimize the repository presence and make it look clean and professional, configure these items in the GitHub web interface:

1. **Description & Metadata:**
   * Go to the repository homepage on GitHub.
   * Click the **Gear icon ⚙️** next to the **About** section on the right-hand panel.
   * Enter the **Description**:
     > Production-grade macroeconomic causal discovery and inference engine (PC, GES, FCI, DirectLiNGAM, PCMCI, DoWhy ATE, and Invariant Causal Prediction) applied to World Bank indicators.
   * Add **Topics**:
     `causal-inference`, `machine-learning`, `time-series`, `flask`, `statistics`, `python`, `data-science`, `econometrics`
   * Click **Save changes**.

2. **Interactive Demo:**
   * If you deploy the dashboard on a cloud provider (e.g., Render, Fly.io, or Heroku), add the link to the **Website** field in the About settings.
