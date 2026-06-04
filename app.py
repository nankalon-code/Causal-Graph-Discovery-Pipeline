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
from stability    import run_stability_selection
from lingam_discovery import run_lingam, run_var_lingam
from time_series  import run_pcmci
from effect_estimation import estimate_ate, batch_ate, run_icp, add_environment_labels
from visualizer   import build_correlation_heatmap, build_degree_chart, build_edge_agreement_heatmap, save_static_dag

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

import threading
import uuid

app = Flask(__name__, static_folder=str(STATIC), static_url_path="/")
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "causallens_secure_session_key_98765")
CORS(app, supports_credentials=True)

# ── Thread-safe Global Data Cache (Shared) ───────────────────────────────────
_DATA_CACHE = None
_DATA_LOCK = threading.Lock()


def _get_data():
    global _DATA_CACHE
    with _DATA_LOCK:
        if _DATA_CACHE is None:
            log.info("Loading dataset ...")
            raw = fetch_world_bank_data(use_cache=True)
            _DATA_CACHE = preprocess(raw)
    return _DATA_CACHE


# ── Thread-safe Session-Isolated Causal Results Cache ────────────────────────
_SESSION_CACHES = {}
_CACHES_LOCK = threading.Lock()


def _get_session_cache():
    from flask import session
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    sid = session["session_id"]
    with _CACHES_LOCK:
        if sid not in _SESSION_CACHES:
            # Prune to prevent memory growth if too many sessions accumulate
            if len(_SESSION_CACHES) > 100:
                oldest_sid = next(iter(_SESSION_CACHES))
                _SESSION_CACHES.pop(oldest_sid, None)
            _SESSION_CACHES[sid] = {}
        return _SESSION_CACHES[sid]


# ═══════════════════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(str(STATIC), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "version": "3.0.0"})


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
    Body: { "algorithm": "pc"|"ges"|"fci"|"ensemble"|"stability"|"lingam"|"var_lingam"|"pcmci",
             "params": { ... } }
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

        main_result = None
        cache = _get_session_cache()

        if algo == "pc":
            alpha   = float(params.get("alpha", 0.05))
            ci_test = params.get("ci_test", "fisherz")
            res     = run_pc(data, col_names, alpha=alpha, ci_test=ci_test)
            cache["pc"] = res
            main_result = res

        elif algo == "ges":
            score = params.get("score_fn", "local_score_BIC")
            res   = run_ges(data, col_names, score_fn=score)
            cache["ges"] = res
            main_result = res

        elif algo == "fci":
            alpha   = float(params.get("alpha", 0.05))
            res     = run_fci(data, col_names, alpha=alpha)
            cache["fci"] = res
            main_result = res

        elif algo == "ensemble":
            alpha     = float(params.get("alpha", 0.05))
            ci_test   = params.get("ci_test", "fisherz")
            score     = params.get("score_fn", "local_score_BIC")
            threshold = float(params.get("threshold", 0.5))

            pc_res    = run_pc(data, col_names, alpha=alpha, ci_test=ci_test)
            ges_res   = run_ges(data, col_names, score_fn=score)
            fci_res   = run_fci(data, col_names, alpha=alpha)

            cache["pc"]  = pc_res
            cache["ges"] = ges_res
            cache["fci"] = fci_res

            consensus = build_consensus([pc_res, ges_res, fci_res], col_names, threshold=threshold)
            cache["ensemble"] = consensus
            main_result = consensus

        elif algo == "stability":
            B = int(params.get("B", 50))
            threshold = float(params.get("threshold", 0.60))
            alpha = float(params.get("alpha", 0.05))
            ci_test = params.get("ci_test", "fisherz")

            stab = run_stability_selection(data, col_names, B=B, threshold=threshold, alpha=alpha, ci_test=ci_test)
            
            # Pack into a CausalResult dummy container for the visualizer
            import networkx as nx
            from algorithms import CausalResult
            adj_mat = np.zeros((len(col_names), len(col_names)), dtype=int)
            g = nx.DiGraph()
            g.add_nodes_from(col_names)
            for s, d, c in stab.stable_edges:
                i, j = col_names.index(s), col_names.index(d)
                adj_mat[i, j] = 1
                g.add_edge(s, d, weight=c)

            res = CausalResult(
                algorithm="STABILITY",
                adj_matrix=adj_mat,
                edge_list=stab.stable_edges,
                pdag=None,
                nx_graph=g,
                runtime_s=0.0,  # calculated internally or omitted
                n_nodes=len(col_names),
                n_edges=len(stab.stable_edges),
            )
            cache["stability"] = res
            main_result = res

        elif algo == "lingam":
            res = run_lingam(data, col_names)
            cache["lingam"] = res
            main_result = res

        elif algo == "var_lingam":
            lags = int(params.get("lags", 2))
            res = run_var_lingam(data, col_names, lags=lags)
            cache["var_lingam"] = res
            main_result = res

        elif algo == "pcmci":
            lags = int(params.get("lags", 2))
            alpha = float(params.get("alpha", 0.05))
            ts_res = run_pcmci(data, col_names, tau_max=lags, alpha=alpha)
            
            # Wrap as CausalResult
            import networkx as nx
            from algorithms import CausalResult
            adj_mat = np.zeros((len(col_names), len(col_names)), dtype=int)
            g = nx.DiGraph()
            g.add_nodes_from(col_names)
            
            # Combine contemp and lagged edges
            edges = []
            for e in ts_res.contemp_edges:
                edges.append((e["src"], e["dst"], abs(e["coeff"])))
                i, j = col_names.index(e["src"]), col_names.index(e["dst"])
                adj_mat[i, j] = 1
                g.add_edge(e["src"], e["dst"], weight=abs(e["coeff"]))
                
            for e in ts_res.lagged_edges:
                label = f"{e['src']}(t-{e['lag']})"
                # To prevent layout issues, we map lagged nodes as virtual nodes or simple edges
                if label not in g:
                    g.add_node(label)
                g.add_edge(label, e["dst"], weight=abs(e["coeff"]))
                edges.append((label, e["dst"], abs(e["coeff"])))

            res = CausalResult(
                algorithm=ts_res.method,
                adj_matrix=adj_mat,
                edge_list=edges,
                pdag=ts_res,
                nx_graph=g,
                runtime_s=ts_res.runtime_s,
                n_nodes=len(g.nodes),
                n_edges=len(edges),
            )
            cache["pcmci"] = res
            main_result = res

        else:
            return jsonify({"error": f"Unknown algorithm: {algo}"}), 400

        # Build response payload
        return jsonify({
            "algorithm":  main_result.algorithm,
            "n_nodes":    main_result.n_nodes,
            "n_edges":    main_result.n_edges,
            "runtime_s":  round(main_result.runtime_s, 3),
            "edge_list":  [(s, d, round(c, 3)) for s, d, c in main_result.edge_list],
            "summary":    graph_summary(main_result) if hasattr(main_result, 'nx_graph') else {},
            "columns":    list(main_result.nx_graph.nodes) if hasattr(main_result, 'nx_graph') else col_names,
        })

    except Exception as e:
        log.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/api/effect", methods=["POST"])
def calculate_effect():
    """Calculate ATE using backdoor adjustment for chosen src -> dst."""
    try:
        body = request.json or {}
        src = body.get("treatment")
        dst = body.get("outcome")
        algo = body.get("algo", "pc")
        
        p = _get_data()
        df = p["df_clean"]
        col_names = p["columns"]
        
        result = _get_session_cache().get(algo)
        if not result:
            return jsonify({"error": f"Run {algo.upper()} first to generate a causal graph"}), 400
            
        ate_res = estimate_ate(df, col_names, result.edge_list, src, dst)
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
    """Run Invariant Causal Prediction for a given target variable."""
    try:
        body = request.json or {}
        target = body.get("target")
        alpha = float(body.get("alpha", 0.05))
        
        p = _get_data()
        df = p["df_clean"]
        col_names = p["columns"]
        
        # Add synthetic environment labels based on split groups (simulating countries or epochs)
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
        cache   = _get_session_cache()
        cached  = [cache.get(k) for k in ("pc", "ges", "fci") if k in cache]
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
        cache  = _get_session_cache()
        cached = [cache.get(k) for k in ("pc", "ges", "fci") if k in cache]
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
        result = _get_session_cache().get(algo)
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
        result = _get_session_cache().get(algo)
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
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=5050, debug=debug_mode)
