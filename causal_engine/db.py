import sqlite3
import json
import pandas as pd
from pathlib import Path
import logging
import os
from dotenv import load_dotenv

load_dotenv()

DB_PATH = Path(os.environ.get("DB_PATH", str(Path(__file__).parent.parent / "causal_lens.db")))

log = logging.getLogger("causal-db")

def get_db_connection():
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create jobs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        job_id TEXT PRIMARY KEY,
        status TEXT NOT NULL,
        algorithm TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        result_json TEXT,
        error_msg TEXT
    )
    """)
    
    # Create session_datasets table to persist user-uploaded CSVs across server worker restarts
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS session_datasets (
        session_id TEXT PRIMARY KEY,
        csv_data TEXT NOT NULL,
        columns_json TEXT NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()
    log.info(f"Database initialized at {DB_PATH}")

def save_job(job_id: str, status: str, algorithm: str, result_dict: dict = None, error_msg: str = None):
    conn = get_db_connection()
    cursor = conn.cursor()
    result_json = json.dumps(result_dict) if result_dict else None
    cursor.execute("""
    INSERT INTO jobs (job_id, status, algorithm, result_json, error_msg)
    VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(job_id) DO UPDATE SET
        status = excluded.status,
        result_json = excluded.result_json,
        error_msg = excluded.error_msg
    """, (job_id, status, algorithm, result_json, error_msg))
    conn.commit()
    conn.close()

def get_job(job_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "job_id": row["job_id"],
        "status": row["status"],
        "algorithm": row["algorithm"],
        "created_at": row["created_at"],
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "error": row["error_msg"]
    }

def save_session_dataset(session_id: str, df: pd.DataFrame):
    conn = get_db_connection()
    cursor = conn.cursor()
    csv_data = df.to_csv(index=False)
    columns_json = json.dumps(df.columns.tolist())
    cursor.execute("""
    INSERT INTO session_datasets (session_id, csv_data, columns_json)
    VALUES (?, ?, ?)
    ON CONFLICT(session_id) DO UPDATE SET
        csv_data = excluded.csv_data,
        columns_json = excluded.columns_json
    """, (session_id, csv_data, columns_json))
    conn.commit()
    conn.close()

def get_session_dataset(session_id: str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM session_datasets WHERE session_id = ?", (session_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    
    from io import StringIO
    df = pd.read_csv(StringIO(row["csv_data"]))
    cols = json.loads(row["columns_json"])
    return {
        "df_clean": df,
        "data": df.to_numpy(),
        "columns": cols,
        "n_samples": len(df),
        "n_variables": len(cols),
        "stationarity": {c: "stationary (user upload)" for c in cols}
    }

# Initialize database immediately upon importing this module
init_db()
