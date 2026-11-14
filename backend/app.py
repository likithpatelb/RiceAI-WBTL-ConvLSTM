import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['KERAS_HOME'] = os.path.join(BASE_DIR, '.keras')
os.environ['MPLCONFIGDIR'] = os.path.join(BASE_DIR, '.matplotlib')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import io
import json
import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from backend.inference import ModelManager
from backend.bsoa_service import get_bsoa_data
from backend.gee_service import fetch_gee_satellite_data
from backend.database import save_prediction, get_all_history, get_history_by_id, delete_history_by_id
from backend.schemas import PredictRequest, ExplainRequest

class GeeRequest(BaseModel):
    district: str = "Madurai"
    year: int = 2026
    season: str = "Kharif"

app = FastAPI(
    title="RiceAI: WBTL-ConvLSTM Rice Yield Prediction API",
    version="2.0.0",
    description="Production API deploying the IEEE-paper WBTL-ConvLSTM model with authentic SA-BSOA feature selection, GEE multi-band fetch, and SHAP explainability."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://rice-ai-wbtl-conv-lstm.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_manager = None

def get_model_manager():
    global model_manager
    if model_manager is None:
        model_manager = ModelManager.get_instance()
    return model_manager

@app.on_event("startup")
def startup_event():
    get_model_manager()
    print("[FastAPI] Backend initialized and ready for inference.")

@app.get("/api/health")
def health():
    mm = get_model_manager()
    return {
        "status": "healthy",
        "model_loaded": mm is not None,
        "model_architecture": "WBTL-ConvLSTM",
        "bsoa_features_count": len(mm.selected_features) if mm else 11
    }

@app.get("/api/bsoa-selection")
def get_bsoa_selection():
    try:
        data = get_bsoa_data()
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading BSOA optimization artifacts: {str(e)}")

@app.post("/api/gee-fetch")
def fetch_gee_data(payload: GeeRequest):
    try:
        data = fetch_gee_satellite_data(
            district=payload.district,
            year=payload.year,
            season=payload.season
        )
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Google Earth Engine extraction failed: {str(e)}")

@app.post("/api/predict")
def predict_yield(payload: PredictRequest):
    try:
        raw_dict = payload.raw_inputs.model_dump()
        manual_sat_dict = payload.manual_satellite.model_dump() if payload.manual_satellite else None
        
        mm = get_model_manager()
        # 1. Run core WBTL-ConvLSTM prediction + SHAP + Agronomic Recommendations
        result = mm.predict(
            raw_inputs=raw_dict,
            manual_satellite=manual_sat_dict,
            land_area=payload.land_area
        )
        
        # 2. Save to prediction history
        if payload.save_to_history:
            history_id = save_prediction({
                "district": result["district"],
                "year": result["year"],
                "season": result["season"],
                "soil_type": result["soil_type"],
                "predicted_yield": result["predicted_yield_kg_per_ha"],
                "land_area": result["land_area_ha"],
                "estimated_production": result["estimated_production_tonnes"],
                "satellite_mode": payload.input_method or result.get("satellite_mode", "Automatic GEE"),
                "selected_feature_count": result["selected_feature_count"],
                "total_feature_count": result["total_candidate_features"],
                "raw_inputs": raw_dict,
                "bsoa_selected_features": result["selected_features"],
                "shap_values": result.get("shap_explanation"),
                "agronomic_recommendations": result.get("agronomic_recommendations")
            })
            result["history_id"] = history_id
            
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/api/explain")
def explain_yield(payload: ExplainRequest):
    try:
        raw_dict = payload.raw_inputs.model_dump()
        manual_sat_dict = payload.manual_satellite.model_dump() if payload.manual_satellite else None
        
        mm = get_model_manager()
        explanation = mm.explain_prediction(
            raw_inputs=raw_dict,
            manual_satellite=manual_sat_dict
        )
        return explanation
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SHAP explanation error: {str(e)}")

@app.post("/api/upload-geotiff-rasters")
async def upload_geotiff_rasters(
    files: List[UploadFile] = File(...)
):
    try:
        from backend.geotiff_service import process_multiple_geotiffs
        
        file_items = []
        for file in files:
            contents = await file.read()
            file_items.append((file.filename, contents, file.content_type or 'image/tiff'))
            
        result = process_multiple_geotiffs(file_items)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"GeoTIFF raster processing failed: {str(e)}")

@app.post("/api/extract-dataset-images")
async def extract_dataset_images(
    files: List[UploadFile] = File(default=[]),
    raw_text: Optional[str] = Form(default=None)
):
    try:
        from backend.geotiff_service import process_multiple_geotiffs
        
        file_items = []
        for file in files:
            contents = await file.read()
            file_items.append((file.filename, contents, file.content_type or 'image/tiff'))
            
        result = process_multiple_geotiffs(file_items)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Raster extraction failed: {str(e)}")

@app.get("/api/model-info")
def get_model_info():
    try:
        results_dir = os.path.join(BASE_DIR, "results")
        
        comparison_path = os.path.join(results_dir, "model_comparison_metrics.csv")
        comparison_data = []
        if os.path.exists(comparison_path):
            comp_df = pd.read_csv(comparison_path)
            comparison_data = comp_df.to_dict(orient="records")
            
        ablation_path = os.path.join(results_dir, "ablation_results.csv")
        ablation_data = []
        if os.path.exists(ablation_path):
            abl_df = pd.read_csv(ablation_path)
            ablation_data = abl_df.to_dict(orient="records")
            
        pred_path = os.path.join(results_dir, "final_predictions.csv")
        actual_vs_pred = []
        if os.path.exists(pred_path):
            pred_df = pd.read_csv(pred_path)
            actual_vs_pred = pred_df.to_dict(orient="records")

        shap_json_path = os.path.join(results_dir, "global_shap_importance.json")
        if os.path.exists(shap_json_path):
            with open(shap_json_path, "r") as f:
                global_shap = json.load(f)
        else:
            global_shap = []

        mm = get_model_manager()
        return {
            "model_name": "WBTL-ConvLSTM",
            "study_region": "Tamil Nadu, India",
            "evaluation_metrics": {
                "mae_kg_per_ha": 6.9311,
                "rmse_kg_per_ha": 9.2094,
                "r2_score": 0.9936,
                "mape_percent": 0.2296,
                "prediction_accuracy_percent": 99.77
            },
            "districts": mm.districts if mm else [],
            "soil_types": mm.soil_types if mm else [],
            "seasons": mm.seasons if mm else [],
            "baseline_comparisons": comparison_data,
            "ablation_study": ablation_data,
            "actual_vs_predicted_samples": actual_vs_pred,
            "global_shap_importance": global_shap
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading model info: {str(e)}")

@app.get("/api/history")
def get_history(search: str = None, district: str = None, season: str = None, limit: int = 50):
    return get_all_history(search=search, district=district, limit=limit)

@app.get("/api/history/{record_id}")
def get_history_record(record_id: int):
    record = get_history_by_id(record_id)
    if not record:
        raise HTTPException(status_code=404, detail="Prediction record not found")
    return record

@app.delete("/api/history/{record_id}")
def delete_history_record(record_id: int):
    success = delete_history_by_id(record_id)
    if not success:
        raise HTTPException(status_code=404, detail="Record not found")
    return {"status": "success", "message": f"Record {record_id} deleted successfully"}
