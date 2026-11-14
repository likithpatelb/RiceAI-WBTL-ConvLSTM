import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "history.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            district TEXT NOT NULL,
            year INTEGER NOT NULL,
            season TEXT NOT NULL,
            soil_type TEXT NOT NULL,
            predicted_yield REAL NOT NULL,
            land_area REAL,
            estimated_production REAL,
            satellite_mode TEXT NOT NULL,
            selected_feature_count INTEGER NOT NULL,
            total_feature_count INTEGER NOT NULL,
            raw_inputs_json TEXT NOT NULL,
            bsoa_selected_features_json TEXT NOT NULL,
            shap_values_json TEXT,
            agronomic_recommendations_json TEXT
        )
    """)
    cursor.execute("PRAGMA table_info(prediction_history)")
    cols = [col["name"] for col in cursor.fetchall()]
    if "agronomic_recommendations_json" not in cols:
        cursor.execute("ALTER TABLE prediction_history ADD COLUMN agronomic_recommendations_json TEXT")
    conn.commit()
    conn.close()

def save_prediction(data: dict):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_history (
            timestamp, district, year, season, soil_type,
            predicted_yield, land_area, estimated_production,
            satellite_mode, selected_feature_count, total_feature_count,
            raw_inputs_json, bsoa_selected_features_json, shap_values_json,
            agronomic_recommendations_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("timestamp", datetime.utcnow().isoformat()),
        data.get("district", ""),
        int(data.get("year", 2026)),
        data.get("season", "Kharif"),
        data.get("soil_type", ""),
        float(data.get("predicted_yield", 0.0)),
        data.get("land_area"),
        data.get("estimated_production"),
        data.get("satellite_mode", "manual"),
        int(data.get("selected_feature_count", 11)),
        int(data.get("total_feature_count", 59)),
        json.dumps(data.get("raw_inputs", {})),
        json.dumps(data.get("bsoa_selected_features", [])),
        json.dumps(data.get("shap_values", {})) if data.get("shap_values") else None,
        json.dumps(data.get("agronomic_recommendations", [])) if data.get("agronomic_recommendations") else None
    ))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id

def get_all_history(search: str = None, district: str = None, limit: int = 50):
    conn = get_db()
    cursor = conn.cursor()
    query = "SELECT * FROM prediction_history WHERE 1=1"
    params = []
    
    if district and district != "All" and district != "all":
        query += " AND district = ?"
        params.append(district)
    
    if search:
        query += " AND (district LIKE ? OR season LIKE ? OR soil_type LIKE ?)"
        term = f"%{search}%"
        params.extend([term, term, term])
        
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    
    cursor.execute(query, params)
    rows = cursor.fetchall()
    
    results = []
    for r in rows:
        results.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "district": r["district"],
            "year": r["year"],
            "season": r["season"],
            "soil_type": r["soil_type"],
            "predicted_yield": r["predicted_yield"],
            "land_area": r["land_area"],
            "estimated_production": r["estimated_production"],
            "satellite_mode": r["satellite_mode"],
            "selected_feature_count": r["selected_feature_count"],
            "total_feature_count": r["total_feature_count"],
            "raw_inputs": json.loads(r["raw_inputs_json"]) if r["raw_inputs_json"] else {},
            "bsoa_selected_features": json.loads(r["bsoa_selected_features_json"]) if r["bsoa_selected_features_json"] else [],
            "shap_values": json.loads(r["shap_values_json"]) if r["shap_values_json"] else None,
            "agronomic_recommendations": json.loads(r["agronomic_recommendations_json"]) if r["agronomic_recommendations_json"] else []
        })
    conn.close()
    return results

def get_history_by_id(record_id: int):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM prediction_history WHERE id = ?", (record_id,))
    r = cursor.fetchone()
    conn.close()
    if not r:
        return None
    return {
        "id": r["id"],
        "timestamp": r["timestamp"],
        "district": r["district"],
        "year": r["year"],
        "season": r["season"],
        "soil_type": r["soil_type"],
        "predicted_yield": r["predicted_yield"],
        "land_area": r["land_area"],
        "estimated_production": r["estimated_production"],
        "satellite_mode": r["satellite_mode"],
        "selected_feature_count": r["selected_feature_count"],
        "total_feature_count": r["total_feature_count"],
        "raw_inputs": json.loads(r["raw_inputs_json"]) if r["raw_inputs_json"] else {},
        "bsoa_selected_features": json.loads(r["bsoa_selected_features_json"]) if r["bsoa_selected_features_json"] else [],
        "shap_values": json.loads(r["shap_values_json"]) if r["shap_values_json"] else None,
        "agronomic_recommendations": json.loads(r["agronomic_recommendations_json"]) if r["agronomic_recommendations_json"] else []
    }

def delete_history_by_id(record_id: int):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM prediction_history WHERE id = ?", (record_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted

init_db()
