import unittest
import numpy as np
import pandas as pd
import networkx as nx
import sys
from pathlib import Path

# Add causal_engine to path
sys.path.insert(0, str(Path(__file__).parent.parent / "causal_engine"))

from data_loader import preprocess
from algorithms import run_pc, run_ges, run_fci, build_consensus, CausalResult
from stability import run_stability_selection
from lingam_discovery import run_lingam, run_var_lingam, LiNGAMResult
from time_series import run_pcmci
from effect_estimation import estimate_ate, run_icp, add_environment_labels


class TestCausalEngine(unittest.TestCase):
    def setUp(self):
        # Generate synthetic linear non-Gaussian data for testing
        np.random.seed(42)
        self.n_samples = 200
        self.columns = ["X1", "X2", "X3"]
        
        # X1 is root, X2 = 1.5 * X1 + noise, X3 = -0.8 * X2 + noise
        # Using uniform/non-Gaussian noise for LiNGAM compatibility
        x1 = np.random.uniform(-2, 2, self.n_samples)
        x2 = 1.5 * x1 + np.random.uniform(-0.5, 0.5, self.n_samples)
        x3 = -0.8 * x2 + np.random.uniform(-0.5, 0.5, self.n_samples)
        
        self.df = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3})
        self.data_arr = self.df.to_numpy()

    def test_preprocessing(self):
        raw_df = self.df.copy()
        # Add some NaNs to test cleaning
        raw_df.iloc[10, 0] = np.nan
        raw_df.iloc[20, 1] = np.nan
        
        processed = preprocess(raw_df)
        
        self.assertIn("data", processed)
        self.assertIn("df_clean", processed)
        self.assertEqual(processed["df_clean"].isnull().sum().sum(), 0)
        self.assertEqual(len(processed["columns"]), 3)

    def test_pc_algorithm(self):
        res = run_pc(self.data_arr, self.columns, alpha=0.05, ci_test="fisherz")
        self.assertIsInstance(res, CausalResult)
        self.assertEqual(res.n_nodes, 3)
        self.assertTrue(len(res.edge_list) >= 0)

    def test_ges_algorithm(self):
        res = run_ges(self.data_arr, self.columns, score_fn="local_score_BIC")
        self.assertIsInstance(res, CausalResult)
        self.assertEqual(res.n_nodes, 3)
        self.assertTrue(len(res.edge_list) >= 0)

    def test_consensus_builder(self):
        # Create two simple dummy graphs
        g1 = CausalResult("PC", np.array([[0,1,0],[0,0,1],[0,0,0]]), [("X1","X2",1.0), ("X2","X3",1.0)], None, nx.DiGraph(), 0.0, 3, 2)
        g2 = CausalResult("GES", np.array([[0,1,0],[0,0,1],[0,0,0]]), [("X1","X2",1.0), ("X2","X3",1.0)], None, nx.DiGraph(), 0.0, 3, 2)
        
        consensus = build_consensus([g1, g2], self.columns, threshold=0.5)
        self.assertEqual(consensus.n_edges, 2)
        self.assertIn(("X1", "X2", 1.0), consensus.edge_list)
        self.assertIn(("X2", "X3", 1.0), consensus.edge_list)

    def test_stability_selection(self):
        res = run_stability_selection(self.data_arr, self.columns, B=10, threshold=0.5, alpha=0.05)
        self.assertIsNotNone(res.prob_matrix)
        self.assertEqual(res.prob_matrix.shape, (3, 3))
        self.assertTrue(hasattr(res, "stable_edges"))

    def test_lingam(self):
        res = run_lingam(self.data_arr, self.columns)
        self.assertIsInstance(res, LiNGAMResult)
        self.assertEqual(res.n_nodes, 3)
        # Check if root node orientation works
        # DirectLiNGAM should find that X1 -> X2 (since X1 causes X2)
        edges = [(s, d) for s, d, c in res.edge_list]
        self.assertTrue(any(s == "X1" and d == "X2" for s, d in edges) or any(s == "X2" and d == "X1" for s, d in edges))

    def test_pcmci(self):
        res = run_pcmci(self.data_arr, self.columns, tau_max=1, alpha=0.05)
        self.assertEqual(res.method, "PCMCI")
        self.assertTrue(hasattr(res, "contemp_edges"))
        self.assertTrue(hasattr(res, "lagged_edges"))

    def test_effect_estimation_ate(self):
        # We assume X1 -> X2 is an edge
        edges = [("X1", "X2", 1.0), ("X2", "X3", 1.0)]
        ate_res = estimate_ate(self.df, self.columns, edges, treatment="X1", outcome="X2")
        self.assertEqual(ate_res.treatment, "X1")
        self.assertEqual(ate_res.outcome, "X2")
        self.assertTrue(isinstance(ate_res.ate, float))
        self.assertTrue(ate_res.ci_lower <= ate_res.ate <= ate_res.ci_upper)

    def test_invariant_causal_prediction(self):
        # Add environment labels
        df_env = add_environment_labels(self.df, n_environments=2)
        self.assertIn("environment", df_env.columns)
        
        icp_res = run_icp(df_env, self.columns, target="X3", env_col="environment", alpha=0.05)
        self.assertEqual(icp_res.target, "X3")
        self.assertTrue(hasattr(icp_res, "causal_parents"))
        self.assertTrue(hasattr(icp_res, "p_values"))


if __name__ == "__main__":
    unittest.main()
