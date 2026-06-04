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
├── app.py                     # Flask API Orchestration layer (Async, session-isolated, SQLite-backed)
├── run.py                     # Application launcher (loads environment variables)
├── requirements.txt           # Version-pinned dependencies
├── Dockerfile                 # Docker configuration for containerized deployment
├── .dockerignore              # Ignore files during Docker build
├── .env.example               # Configuration template file
├── causal_engine/
│   ├── db.py                  # SQLite database engine & schema definition
│   ├── data_loader.py         # World Bank API fetch & stationarity preprocessing
│   ├── algorithms.py          # PC, GES, FCI, and Ensemble Consensus
│   ├── stability.py           # Stability selection via bootstrap subsampling
│   ├── lingam_discovery.py    # DirectLiNGAM and VAR-LiNGAM
│   ├── time_series.py         # PCMCI for lagged temporal graph discovery
│   └── effect_estimation.py   # DoWhy ATE and Invariant Causal Prediction (ICP)
├── tests/
│   ├── test_causal_engine.py  # Algorithmic correctness unit tests
│   └── test_api.py            # API integration & async job flow tests
└── docs/
    └── assets/                # Dashboard visualizations & screenshots
```

---

## 🏛️ System Architecture

The following diagram illustrates the flow of dataset uploads, background job dispatching, SQLite state tracking, and Plotly dashboard rendering:

```mermaid
graph TD
    A["Frontend Dashboard (HTML/CSS/JS)"] <-->|AJAX / REST Polling| B["Flask Orchestrator (app.py)"]
    B <-->|Session Data & Job Tracking| C[("SQLite (causal_lens.db)")]
    B -->|Thread Pool Execution| D["ThreadPoolExecutor (Background Tasks)"]
    D -->|Causal Engines| E["Causal Discovery (PC/GES/FCI/LiNGAM/PCMCI)"]
    D -->|Inference Engines| F["Causal Inference (DoWhy ATE / ICP)"]
    E & F -->|Store serialized results| C
```

---

## ⚙️ Configuration Management

CausalLens supports environment configuration via a `.env` file. A template is provided in `.env.example`.

1. **Create your `.env` configuration:**
   ```bash
   cp .env.example .env
   ```
2. **Available parameters:**
   * `FLASK_DEBUG`: Enable/disable Werkzeug interactive debugger (`1` or `0`).
   * `FLASK_RUN_PORT`: Network port to bind the server to (default: `5050`).
   * `CORS_ORIGIN`: Allowed origins for cross-origin sharing (default: `*`).
   * `DB_PATH`: SQLite database file path (default: `causal_lens.db`).
   * `MAX_WORKERS`: Number of background worker threads in ThreadPoolExecutor (default: `4`).

---

## 📦 Installation & Setup

### Local Run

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

### Docker Run

1. **Build the Image:**
   ```bash
   docker build -t causallens .
   ```

2. **Run the Container:**
   ```bash
   docker run -p 5050:5050 --env-file .env causallens
   ```
   The application will be accessible at `http://localhost:5050`.

---

## 🧪 Running Unit & Integration Tests

We maintain high confidence in statistical and API correctness. The test suite is split into **algorithmic unit tests** and **API smoke/integration tests**.

* **Run all tests:**
  ```bash
   python -m unittest discover -s tests
   ```
* **Run Algorithmic tests only:**
  ```bash
   python -m unittest tests/test_causal_engine.py
   ```
* **Run API integration tests only:**
  ```bash
   python -m unittest tests/test_api.py
   ```

---

## 🔧 Troubleshooting Guide

* **Port 5050 already in use:**
  If Flask fails to start because port `5050` is bound, identify and stop the process holding it:
  * *Windows (PowerShell):*
    ```powershell
    Get-NetTCPConnection -LocalPort 5050 | Select-Object OwningProcess
    Stop-Process -Id <PID> -Force
    ```
  * *Linux/macOS:*
    ```bash
    kill -9 $(lsof -t -i:5050)
    ```
* **Locked SQLite Database:**
  If you hit a `database is locked` error, ensure multiple server workers aren't competing for sqlite connections. The app uses a connection helper with configured timeouts (`timeout=15.0`) to avoid locking collisions.
* **Non-Numeric CSV Upload Errors:**
  Ensure uploaded custom datasets do not contain non-numeric data (strings/datetimes). All columns must be parseable as floats for the linear algorithms to proceed.

---

## 🌟 GitHub Repository Setup Guide

To optimize the repository presence and make it look clean and professional, configure these items in the GitHub web interface:

1. **Description & Topics:**
   * Go to your repository settings page on GitHub.
   * Enter the **Description**:
     > Production-grade macroeconomic causal discovery and inference engine (PC, GES, FCI, DirectLiNGAM, PCMCI, DoWhy ATE, and Invariant Causal Prediction) applied to World Bank indicators.
   * Add **Topics**:
     `causal-inference`, `machine-learning`, `time-series`, `flask`, `statistics`, `python`, `data-science`, `econometrics`

2. **Interactive Demo:**
   * Link your live dashboard (e.g. on Render or Fly.io) in the "About" settings website section.
