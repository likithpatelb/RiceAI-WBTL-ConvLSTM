from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List

class RawInputs(BaseModel):
    # Location & Context
    district: str = Field(default="Madurai")
    year: int = Field(default=2026)
    season: str = Field(default="Kharif")
    soil_type: str = Field(default="Clay Loam")
    
    # Agricultural Management & Soil
    fertilizer: float = Field(default=95.0, description="Fertilizer in kg/ha")
    pesticide: float = Field(default=2.5, description="Pesticide in kg/ha")
    soil_ph: float = Field(default=6.8, description="Soil pH level (4.0 - 9.0)")
    nitrogen: float = Field(default=120.0, description="Nitrogen (N) kg/ha")
    phosphorus: float = Field(default=45.0, description="Phosphorus (P) kg/ha")
    potassium: float = Field(default=55.0, description="Potassium (K) kg/ha")
    soil_moisture: float = Field(default=35.0, description="Soil moisture percentage")
    
    # Weather & Meteorological
    temperature: float = Field(default=28.5, description="Temperature in °C")
    rainfall: float = Field(default=750.0, description="Rainfall in mm")
    humidity: float = Field(default=75.0, description="Relative humidity %")
    wind_speed: float = Field(default=12.0, description="Wind speed km/h")
    
    # Satellite Indices
    ndvi: float = Field(default=0.4205, description="Normalized Difference Vegetation Index")
    evi: float = Field(default=0.6470, description="Enhanced Vegetation Index")
    lst_day: float = Field(default=39.65, description="Land Surface Temperature Day °C")
    satellite_rainfall: float = Field(default=512.89, description="Satellite precipitation estimate mm")

class ManualSatellite(BaseModel):
    ndvi: float = 0.4205
    evi: float = 0.6470
    lst_day: float = 39.65
    satellite_rainfall: float = 512.89

class PredictRequest(BaseModel):
    raw_inputs: RawInputs
    manual_satellite: Optional[ManualSatellite] = None
    land_area: Optional[float] = Field(default=None, description="Land Area in hectares for estimated production")
    input_method: Optional[str] = Field(default="Automatic GEE", description="'Automatic GEE' or 'Dataset Image'")
    uploaded_images: Optional[List[str]] = Field(default=[], description="Filenames of uploaded dataset images")
    save_to_history: bool = True

class ExplainRequest(BaseModel):
    raw_inputs: RawInputs
    manual_satellite: Optional[ManualSatellite] = None
