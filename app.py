import os
import sys
# Force UTF-8 on Windows consoles
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import logging
import traceback
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# Local modules
import sys
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "causal_engine"))
from data_loader  import fetch_world_bank_data, preprocess
from algorithms   import run_pc, run_ges, run_fci, build_consensus, graph_summary
from visualizer   import (
    build_plotly_dag,
    build_correlation_heatmap,
    build_degree_chart,
    build_edge_agreement_heatmap,
    save_static_dag,
)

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
CORS(app)

# ── Global cache (avoids re-running on every request) ────────────────────────
_CACHE = {}


def _get_data():
    if "processed" not in _CACHE:
        log.info("Loading dataset …")
        raw = fetch_world_bank_data(use_cache=True)
        _CACHE["raw"] = raw
        _CACHE["processed"] = preprocess(raw)
    return _CACHE["processed"]


# ═══════════════════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(str(STATIC), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "version": "2.0.0"})


@app.route("/api/dataset/info")
def dataset_info():
    """Return metadata about the loaded dataset."""
    try:
        p = _get_data()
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


@app.route("/api/discover", methods=["POST"])
def discover():
    """
    Run causal discovery.
    Body: { "algorithm": "pc"|"ges"|"fci"|"ensemble",
             "params": { "alpha": 0.05, "ci_test": "fisherz", ... } }
    """
    try:
        body      = request.json or {}
        algo      = body.get("algorithm", "pc").lower()
        params    = body.get("params", {})
        layout    = body.get("layout", "hierarchical")

        p         = _get_data()
        data      = p["data"]
        col_names = p["columns"]

        log.info(f"Running {algo.upper()} on {data.shape} array …")

        results = []
        if algo in ("pc", "ensemble"):
            alpha   = float(params.get("alpha", 0.05))
            ci_test = params.get("ci_test", "fisherz")
            pc_res  = run_pc(data, col_names, alpha=alpha, ci_test=ci_test)
            results.append(pc_res)
            _CACHE["pc"] = pc_res

        if algo in ("ges", "ensemble"):
            score = params.get("score_fn", "local_score_BIC")
            ges_res = run_ges(data, col_names, score_fn=score)
            results.append(ges_res)
            _CACHE["ges"] = ges_res

        if algo in ("fci", "ensemble"):
            alpha   = float(params.get("alpha", 0.05))
            fci_res = run_fci(data, col_names, alpha=alpha)
            results.append(fci_res)
            _CACHE["fci"] = fci_res

        if algo == "ensemble" and len(results) >= 2:
            threshold = float(params.get("threshold", 0.5))
            consensus = build_consensus(results, col_names, threshold=threshold)
            main_result = consensus
            _CACHE["ensemble"] = consensus
        elif results:
            main_result = results[-1]
        else:
            return jsonify({"error": f"Unknown algorithm: {algo}"}), 400

        # ── Generate visualizations ─────────────────────────────────────
        dag_html  = build_plotly_dag(main_result, col_names, layout=layout)

        # Build response payload
        return jsonify({
            "algorithm":  main_result.algorithm,
            "n_nodes":    main_result.n_nodes,
            "n_edges":    main_result.n_edges,
            "runtime_s":  round(main_result.runtime_s, 3),
            "edge_list":  [(s, d, round(c, 3)) for s, d, c in main_result.edge_list],
            "summary":    graph_summary(main_result),
            "dag_html":   dag_html,
            "columns":    col_names,
        })

    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/correlation")
def viz_correlation():
    """Interactive correlation heatmap."""
    try:
        p    = _get_data()
        html = build_correlation_heatmap(p["df_clean"], p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/degree_chart")
def viz_degree_chart():
    """Degree comparison chart across cached algorithm results."""
    try:
        p       = _get_data()
        cached  = [_CACHE.get(k) for k in ("pc", "ges", "fci") if k in _CACHE]
        if not cached:
            return jsonify({"error": "No algorithm results cached yet. Run /api/discover first."}), 400
        html = build_degree_chart(cached, p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/visualize/edge_agreement")
def viz_edge_agreement():
    """Edge agreement heatmap across cached algorithms."""
    try:
        p      = _get_data()
        cached = [_CACHE.get(k) for k in ("pc", "ges", "fci") if k in _CACHE]
        if not cached:
            return jsonify({"error": "Run ensemble first."}), 400
        html = build_edge_agreement_heatmap(cached, p["columns"])
        return jsonify({"html": html})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/dag")
def export_dag():
    """Export current DAG as static PNG."""
    try:
        algo   = request.args.get("algo", "pc")
        result = _CACHE.get(algo)
        if not result:
            return jsonify({"error": f"No cached result for {algo}"}), 400
        p    = _get_data()
        path = OUTPUTS / f"dag_{algo}.png"
        save_static_dag(result, p["columns"], path)
        return jsonify({"path": str(path), "saved": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/export/edges")
def export_edges():
    """Export discovered edges as JSON."""
    try:
        algo   = request.args.get("algo", "pc")
        result = _CACHE.get(algo)
        if not result:
            return jsonify({"error": f"No cached result for {algo}"}), 400
        edges = [
            {"source": s, "target": d, "confidence": round(c, 4)}
            for s, d, c in result.edge_list
        ]
        return jsonify({"algorithm": result.algorithm, "edges": edges})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    log.info("🚀 Causal Discovery Engine API — http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=True)
