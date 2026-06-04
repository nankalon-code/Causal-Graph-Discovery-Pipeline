import json
import unittest
import uuid
import time
from pathlib import Path
import sys

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "causal_engine"))

from app import app
from db import init_db

class TestCausalAPI(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True
        init_db()  # Ensure database tables are created

    def test_health(self):
        response = self.app.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data["status"], "ok")

    def test_dataset_info(self):
        response = self.app.get("/api/dataset/info")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("columns", data)
        self.assertIn("n_samples", data)
        self.assertGreater(data["n_samples"], 0)

    def test_discover_job_flow(self):
        # 1. Dispatch discovery job
        payload = {
            "algorithm": "pc",
            "params": {"alpha": 0.05, "ci_test": "fisherz"}
        }
        res = self.app.post("/api/discover", 
                            data=json.dumps(payload),
                            content_type="application/json")
        self.assertEqual(res.status_code, 200)
        data = json.loads(res.data)
        self.assertIn("job_id", data)
        self.assertEqual(data["status"], "pending")
        
        job_id = data["job_id"]
        
        # 2. Poll job status until complete
        completed = False
        for _ in range(10):  # poll up to 10 times
            time.sleep(0.5)
            status_res = self.app.get(f"/api/job/{job_id}")
            self.assertEqual(status_res.status_code, 200)
            status_data = json.loads(status_res.data)
            
            if status_data["status"] == "completed":
                self.assertIn("result", status_data)
                self.assertEqual(status_data["result"]["algorithm"], "PC")
                completed = True
                break
            elif status_data["status"] == "failed":
                self.fail(f"Job failed with error: {status_data.get('error')}")
                
        self.assertTrue(completed, "Job execution did not complete within the test window.")

    def test_effect_validation(self):
        # Missing treatment/outcome
        payload = {"treatment": "GDP_GROWTH"}
        res = self.app.post("/api/effect",
                            data=json.dumps(payload),
                            content_type="application/json")
        self.assertEqual(res.status_code, 400)
        data = json.loads(res.data)
        self.assertIn("error", data)

        # Invalid column names
        payload = {"treatment": "INVALID_COL", "outcome": "GDP_GROWTH"}
        res = self.app.post("/api/effect",
                            data=json.dumps(payload),
                            content_type="application/json")
        self.assertEqual(res.status_code, 400)

    def test_icp_validation(self):
        # Missing target
        payload = {}
        res = self.app.post("/api/icp",
                            data=json.dumps(payload),
                            content_type="application/json")
        self.assertEqual(res.status_code, 400)

        # Invalid target column
        payload = {"target": "INVALID_COL"}
        res = self.app.post("/api/icp",
                            data=json.dumps(payload),
                            content_type="application/json")
        self.assertEqual(res.status_code, 400)

    def test_upload_validation(self):
        # No file in request
        res = self.app.post("/api/upload")
        self.assertEqual(res.status_code, 400)
        data = json.loads(res.data)
        self.assertIn("error", data)

if __name__ == "__main__":
    unittest.main()
