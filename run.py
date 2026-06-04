"""
run.py — CausalLens launcher
Usage: python run.py  (or double-click)
"""
import sys
import time
import threading
import webbrowser
import os
from pathlib import Path
from dotenv import load_dotenv

# Load configurations from .env
load_dotenv()

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "causal_engine"))

host = os.environ.get("FLASK_RUN_HOST", "0.0.0.0")
port = int(os.environ.get("FLASK_RUN_PORT", "5050"))

def open_browser():
    time.sleep(2.8)
    webbrowser.open(f"http://localhost:{port}")

if __name__ == "__main__":
    print("=" * 60)
    print("  CausalLens — Causal Discovery Engine")
    print(f"  Running on http://{host}:{port}")
    print("=" * 60)
    threading.Thread(target=open_browser, daemon=True).start()
    from app import app
    app.run(host=host, port=port, debug=False, use_reloader=False)

