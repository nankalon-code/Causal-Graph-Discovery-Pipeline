import os
import sys
# Force UTF-8 on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import logging
import traceback
import uuid
import threading
import sqlite3
import networkx as nx
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

# Load configuration from .env file
load_dotenv()

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory, session
from flask_cors import CORS

# Local modules
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "causal_engine"))
from data_loader  import fetch_world_bank_data, preprocess
from algorithms   import run_pc, run_ges, run_fci, build_consensus, graph_summary, CausalResult
from stability    import run_stability_selection
from lingam_discovery import run_lingam, run_var_lingam
from time_series  import run_pcmci
from effect_estimation import estimate_ate, run_icp, add_environment_labels
from visualizer   import build_correlation_heatmap, build_degree_chart, build_edge_agreement_heatmap, save_static_dag

# SQLite Persistence Module
from db import save_job, get_job, save_session_dataset, get_session_dataset, get_db_connection

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("causal-api")

# ── App setup ────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
STATIC = BASE / "frontend"
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/")
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "causallens_secure_session_key_98765")

cors_origin = os.environ.get("CORS_ORIGIN", "*")
CORS(app, resources={r"/api/*": {"origins": cors_origin}}, supports_credentials=True)


# ── Thread-safe Global Data Cache (Default World Bank) ───────────────────────
_DATA_CACHE = None
_DATA_LOCK = threading.Lock()

def _get_data_for_session():
    # If the user has uploaded a custom CSV, retrieve it from SQLite
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    sid = session["session_id"]
    
    session_data = get_session_dataset(sid)
    if session_data is not None:
        return session_data

    # Otherwise fallback to the default World Bank macro dataset
    global _DATA_CACHE
    with _DATA_LOCK:
        if _DATA_CACHE is None:
            log.info("Loading default World Bank dataset ...")
            raw = fetch_world_bank_data(use_cache=True)
            _DATA_CACHE = preprocess(raw)
    return _DATA_CACHE

# Reconstruct a CausalResult dummy container from serialized SQLite job details
def _reconstruct_causal_result(job_data):
    if not job_data or not job_data.get("result"):
        return None
    res = job_data["result"]
    g = nx.DiGraph()
    g.add_nodes_from(res.get("columns", []))
    for s, d, c in res.get("edge_list", []):
        g.add_edge(s, d, weight=c)
    return CausalResult(
        algorithm=res.get("algorithm", "UNKNOWN"),
        adj_matrix=None,
        edge_list=res.get("edge_list", []),
        pdag=None,
        nx_graph=g,
        runtime_s=res.get("runtime_s", 0.0),
        n_nodes=res.get("n_nodes", len(g.nodes)),
        n_edges=res.get("n_edges", len(g.edges)),
    )

# Retrieve the latest completed algorithm results from SQLite to feed degree and agreement charts
def _get_latest_cached_result(algo: str, session_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM jobs 
        WHERE algorithm = ? AND status = 'completed' AND job_id LIKE ? 
        ORDER BY created_at DESC LIMIT 1
    """, (algo, f"{session_id}_%"))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return _reconstruct_causal_result({
        "result": json.loads(row["result_json"]) if row["result_json"] else None
    })


# ── ThreadPoolExecutor for background causal discovery jobs ──────────────────
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

def _run_discovery_job(job_id: str, algo: str, params: dict, session_id: str):
    try:
        save_job(job_id, "running", algo)
        
        # Load the session-specific dataset (Custom CSV or World Bank default)
        session_data = get_session_dataset(session_id)
        if session_data is None:
            global _DATA_CACHE
            with _DATA_LOCK:
                if _DATA_CACHE is None:
                    raw = fetch_world_bank_data(use_cache=True)
                    _DATA_CACHE = preprocess(raw)
            session_data = _DATA_CACHE

        data = session_data["data"]
        col_names = session_data["columns"]

        log.info(f"[Job {job_id}] Initiating {algo.upper()} on {data.shape} matrix...")

        main_result = None
        if algo == "pc":
            alpha   = float(params.get("alpha", 0.05))
            ci_test = params.get("ci_test", "fisherz")
            main_result = run_pc(data, col_names, alpha=alpha, ci_test=ci_test)

        elif algo == "ges":
            score = params.get("score_fn", "local_score_BIC")
            main_result = run_ges(data, col_names, score_fn=score)

        elif algo == "fci":
            alpha   = float(params.get("alpha", 0.05))
            main_result = run_fci(data, col_names, alpha=alpha)

        elif algo == "ensemble":
            alpha     = float(params.get("alpha", 0.05))
            ci_test   = params.get("ci_test", "fisherz")
            score     = params.get("score_fn", "local_score_BIC")
            threshold = float(params.get("threshold", 0.5))

            pc_res    = run_pc(data, col_names, alpha=alpha, ci_test=ci_test)
            ges_res   = run_ges(data, col_names, score_fn=score)
            fci_res   = run_fci(data, col_names, alpha=alpha)

            main_result = build_consensus([pc_res, ges_res, fci_res], col_names, threshold=threshold)

        elif algo == "stability":
            B = int(params.get("B", 50))
            threshold = float(params.get("threshold", 0.60))
            alpha = float(params.get("alpha", 0.05))
            ci_test = params.get("ci_test", "fisherz")

            stab = run_stability_selection(data, col_names, B=B, threshold=threshold, alpha=alpha, ci_test=ci_test)
            
            adj_mat = np.zeros((len(col_names), len(col_names)), dtype=int)
            g = nx.DiGraph()
            g.add_nodes_from(col_names)
            for s, d, c in stab.stable_edges:
                i, j = col_names.index(s), col_names.index(d)
                adj_mat[i, j] = 1
                g.add_edge(s, d, weight=c)

            main_result = CausalResult(
                algorithm="STABILITY",
                adj_matrix=adj_mat,
                edge_list=stab.stable_edges,
                pdag=None,
                nx_graph=g,
                runtime_s=0.0,
                n_nodes=len(col_names),
                n_edges=len(stab.stable_edges),
            )

        elif algo == "lingam":
            main_result = run_lingam(data, col_names)

        elif algo == "var_lingam":
            lags = int(params.get("lags", 2))
            main_result = run_var_lingam(data, col_names, lags=lags)

        elif algo == "pcmci":
            lags = int(params.get("lags", 2))
            alpha = float(params.get("alpha", 0.05))
            ts_res = run_pcmci(data, col_names, tau_max=lags, alpha=alpha)
            
            adj_mat = np.zeros((len(col_names), len(col_names)), dtype=int)
            g = nx.DiGraph()
            g.add_nodes_from(col_names)
            
            edges = []
            for e in ts_res.contemp_edges:
                edges.append((e["src"], e["dst"], abs(e["coeff"])))
                i, j = col_names.index(e["src"]), col_names.index(e["dst"])
                adj_mat[i, j] = 1
                g.add_edge(e["src"], e["dst"], weight=abs(e["coeff"]))
                
            for e in ts_res.lagged_edges:
                label = f"{e['src']}(t-{e['lag']})"
                if label not in g:
                    g.add_node(label)
                g.add_edge(label, e["dst"], weight=abs(e["coeff"]))
                edges.append((label, e["dst"], abs(e["coeff"])))

            main_result = CausalResult(
                algorithm=ts_res.method,
                adj_matrix=adj_mat,
                edge_list=edges,
                pdag=None,
                nx_graph=g,
                runtime_s=ts_res.runtime_s,
                n_nodes=len(g.nodes),
                n_edges=len(edges),
            )
        else:
            raise ValueError(f"Unsupported algorithm: {algo}")

        # Serialize results to SQLite database
        result_dict = {
            "algorithm":  main_result.algorithm,
            "n_nodes":    main_result.n_nodes,
            "n_edges":    main_result.n_edges,
            "runtime_s":  round(main_result.runtime_s, 3),
            "edge_list":  [(s, d, round(c, 3)) for s, d, c in main_result.edge_list],
            "summary":    graph_summary(main_result) if hasattr(main_result, 'nx_graph') else {},
            "columns":    list(main_result.nx_graph.nodes) if hasattr(main_result, 'nx_graph') else col_names,
        }
        save_job(job_id, "completed", algo, result_dict=result_dict)
        log.info(f"[Job {job_id}] Finished successfully.")
    except Exception as e:
        log.error(f"[Job {job_id}] Execution error: {traceback.format_exc()}")
        save_job(job_id, "failed", algo, error_msg=str(e))


# ═══════════════════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(str(STATIC), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "version": "4.0.0"})


@app.route("/api/dataset/info")
def dataset_info():
    """Return metadata about the loaded session dataset."""
    try:
        p = _get_data_for_session()
        corr_matrix = p["df_clean"].corr().round(4).to_dict()
        return jsonify({
            "n_samples":   p["n_samples"],
            "n_variables": p["n_variables"],
            "columns":     p["columns"],
            "stationarity": p["stationarity"],
            "correlation": corr_matrix,
            "sample_data": p["df_clean"].head(20).round(4).to_dict(orient="list"),
        })
    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload_csv():
    """Custom CSV dataset upload endpoint with strict verification & sanitization."""
    try:
        if "session_id" not in session:
            session["session_id"] = str(uuid.uuid4())
        sid = session["session_id"]

        if "file" not in request.files:
            return jsonify({"error": "No file part in the multipart request"}), 400
        
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected for upload"}), 400

        # Parse CSV file
        try:
            df = pd.read_csv(file)
        except Exception as csv_err:
            return jsonify({"error": f"Failed to parse CSV file: {str(csv_err)}"}), 400

        # Validation Checks
        if df.empty:
            return jsonify({"error": "Uploaded CSV dataset is empty"}), 400
        
        if df.shape[1] < 3:
            return jsonify({"error": "Dataset must contain at least 3 variables (columns)"}), 400

        # Check for numeric columns
        non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            return jsonify({
                "error": f"All columns must be numeric. Found non-numeric columns: {non_numeric}"
            }), 400

        # Clean NaN/missing values (Median imputation fallback)
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        if total_missing > 0:
            log.warning(f"[Upload] Cleaning {total_missing} NaN values in custom upload.")
            for col in df.columns:
                if df[col].isnull().any():
                    median_val = df[col].median()
                    df[col].fillna(median_val if not pd.isna(median_val) else 0.0, inplace=True)

        # Warm warning for small sample sizes
        sample_warning = None
        if len(df) < 30:
            sample_warning = f"Small sample size warning: Only {len(df)} observations found. Causal discovery might produce high false-positive rates."

        # Preprocess stationarity, mean centering, and saving
        save_session_dataset(sid, df)
        log.info(f"[Upload] Custom CSV uploaded successfully for session {sid} (shape: {df.shape})")

        return jsonify({
            "status": "success",
            "message": "Custom CSV uploaded and loaded successfully.",
            "warning": sample_warning,
            "columns": df.columns.tolist(),
            "n_samples": len(df),
            "n_variables": len(df.columns)
        })

    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/discover", methods=["POST"])
def discover():
    """
    Run causal discovery asynchronously.
    Returns immediately with a unique job ID to prevent HTTP timeouts.
    """
    try:
        if "session_id" not in session:
            session["session_id"] = str(uuid.uuid4())
        sid = session["session_id"]

        body   = request.json or {}
        algo   = body.get("algorithm", "pc").lower()
        params = body.get("params", {})

        allowed_algos = {"pc", "ges", "fci", "ensemble", "stability", "lingam", "var_lingam", "pcmci"}
        if algo not in allowed_algos:
            return jsonify({"error": f"Unsupported or unknown algorithm: {algo}"}), 400

        # Generate a unique job ID tied to the session
        job_id = f"{sid}_{uuid.uuid4()}"
        save_job(job_id, "pending", algo)

        # Dispatch execution to background ThreadPoolExecutor
        _EXECUTOR.submit(_run_discovery_job, job_id, algo, params, sid)

        return jsonify({
            "job_id": job_id,
            "status": "pending",
            "message": "Causal discovery job successfully dispatched to background execution."
        })

    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/job/<job_id>")
def check_job_status(job_id):
    """Retrieve background job status and results."""
    try:
        job = get_job(job_id)
        if not job:
            return jsonify({"error": f"Job ID {job_id} not found"}), 404
        return jsonify(job)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/effect", methods=["POST"])
def calculate_effect():
    """Calculate ATE using backdoor adjustment for chosen treatment -> outcome."""
    try:
        if "session_id" not in session:
            session["session_id"] = str(uuid.uuid4())
        sid = session["session_id"]

        body = request.json or {}
        src = body.get("treatment")
        dst = body.get("outcome")
        algo = body.get("algo", "pc")

        # Input Sanitization and Schema Validation
        if not src or not dst:
            return jsonify({"error": "Both 'treatment' and 'outcome' variables are required."}), 400

        p = _get_data_for_session()
        col_names = p["columns"]

        if src not in col_names:
            return jsonify({"error": f"Treatment variable '{src}' not found in dataset columns."}), 400
        if dst not in col_names:
            return jsonify({"error": f"Outcome variable '{dst}' not found in dataset columns."}), 400

        # Retrieve the latest completed job from SQLite to reconstruct the causal graph
        result = _get_latest_cached_result(algo, sid)
        if not result:
            return jsonify({"error": f"Run {algo.upper()} discovery first to establish a causal graph."}), 400

        # ATE Estimation
        try:
            ate_res = estimate_ate(p["df_clean"], col_names, result.edge_list, src, dst)
        except Exception as ate_err:
            return jsonify({"error": f"ATE computation failed: {str(ate_err)}"}), 500

        return jsonify({
            "treatment": ate_res.treatment,
            "outcome": ate_res.outcome,
            "ate": ate_res.ate,
            "ci_lower": ate_res.ci_lower,
            "ci_upper": ate_res.ci_upper,
            "p_value": ate_res.p_value,
            "std_error": ate_res.std_error,
            "backdoor_vars": ate_res.backdoor_vars,
        })
    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/icp", methods=["POST"])
def calculate_icp():
    """Run Invariant Causal Prediction for a target variable."""
    try:
        body = request.json or {}
        target = body.get("target")
        alpha = float(body.get("alpha", 0.05))

        if not target:
            return jsonify({"error": "Target variable is required for ICP analysis."}), 400

        p = _get_data_for_session()
        df = p["df_clean"]
        col_names = p["columns"]

        if target not in col_names:
            return jsonify({"error": f"Target variable '{target}' not found in dataset columns."}), 400

        # Run ICP analysis
        df_env = add_environment_labels(df, n_environments=4)
        icp_res = run_icp(df_env, col_names, target, env_col="environment", alpha=alpha)

        return jsonify({
            "target": icp_res.target,
            "accepted_sets": [list(s) for s in icp_res.accepted_sets],
            "causal_parents": icp_res.causal_parents,
            "p_values": icp_res.p_values,
        })
    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/correlation")
def viz_correlation():
    """Interactive correlation heatmap."""
    try:
        p    = _get_data_for_session()
        html = build_correlation_heatmap(p["df_clean"], p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/degree_chart")
def viz_degree_chart():
    """Degree comparison chart across latest session results in SQLite."""
    try:
        if "session_id" not in session:
            return jsonify({"error": "No session established."}), 400
        sid = session["session_id"]

        p = _get_data_for_session()
        cached = []
        for algo in ("pc", "ges", "fci"):
            res = _get_latest_cached_result(algo, sid)
            if res:
                cached.append(res)
        
        if not cached:
            return jsonify({"error": "No PC, GES, or FCI results completed yet. Run discovery first."}), 400
        
        html = build_degree_chart(cached, p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/edge_agreement")
def viz_edge_agreement():
    """Edge agreement heatmap across latest session results in SQLite."""
    try:
        if "session_id" not in session:
            return jsonify({"error": "No session established."}), 400
        sid = session["session_id"]

        p = _get_data_for_session()
        cached = []
        for algo in ("pc", "ges", "fci"):
            res = _get_latest_cached_result(algo, sid)
            if res:
                cached.append(res)

        if not cached:
            return jsonify({"error": "Run PC, GES, or FCI discovery first."}), 400
        
        html = build_edge_agreement_heatmap(cached, p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/dag")
def export_dag():
    """Export current DAG as a static publication-ready PNG."""
    try:
        if "session_id" not in session:
            return jsonify({"error": "No session established."}), 400
        sid = session["session_id"]

        algo = request.args.get("algo", "pc")
        result = _get_latest_cached_result(algo, sid)
        if not result:
            return jsonify({"error": f"No completed graph for algorithm '{algo}' in this session."}), 400
        
        p = _get_data_for_session()
        path = OUTPUTS / f"dag_{algo}.png"
        save_static_dag(result, p["columns"], path)
        return jsonify({"path": str(path), "saved": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/edges")
def export_edges():
    """Export discovered edges as JSON."""
    try:
        if "session_id" not in session:
            return jsonify({"error": "No session established."}), 400
        sid = session["session_id"]

        algo = request.args.get("algo", "pc")
        result = _get_latest_cached_result(algo, sid)
        if not result:
            return jsonify({"error": f"No completed graph for algorithm '{algo}' in this session."}), 400
        
        edges = [
            {"source": s, "target": d, "confidence": round(c, 4)}
            for s, d, c in result.edge_list
        ]
        return jsonify({"algorithm": result.algorithm, "edges": edges})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    host = os.environ.get("FLASK_RUN_HOST", "0.0.0.0")
    port = int(os.environ.get("FLASK_RUN_PORT", "5050"))
    log.info(f"🚀 Causal Discovery Engine API — http://{host}:{port}")
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug_mode)

