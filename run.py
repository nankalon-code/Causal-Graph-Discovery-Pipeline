"""
run.py — CausalLens launcher
Usage: python run.py  (or double-click)
"""
import sys
import time
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "causal_engine"))

def open_browser():
    time.sleep(2.8)
    webbrowser.open("http://localhost:5050")

if __name__ == "__main__":
    print("=" * 60)
    print("  CausalLens — Causal Discovery Engine")
    print("  http://localhost:5050")
    print("=" * 60)
    threading.Thread(target=open_browser, daemon=True).start()
    from app import app
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=False)
