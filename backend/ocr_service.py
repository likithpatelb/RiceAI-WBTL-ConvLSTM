import re
import os
import io
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
import tifffile
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_CSV = os.path.join(BASE_DIR, 'results', 'spatial_integrated_dataset.csv')

DISTRICTS = [
    'Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 
    'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 
    'Tirunelveli', 'Virudhunagar'
]

SOIL_TYPES = [
    'Alluvial Soil', 'Black Soil', 'Clay Loam', 'Coastal Alluvium', 
    'Lateritic Soil', 'Red Loam', 'Red Sandy Loam'
]

SEASONS = ['Kharif', 'Rabi', 'Zaid']

FIELD_PATTERNS = {
    'nitrogen': {
        'label': 'Nitrogen (N)',
        'category': 'Agricultural / Soil',
        'unit': 'kg/ha',
        'patterns': [
            r'(?:nitrogen|\bnitrate\b|soil\s*n|\bn\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)',
            r'(?:available\s*n|n\s*value)\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 500.0, 'default': 50.0
    },
    'phosphorus': {
        'label': 'Phosphorus (P)',
        'category': 'Agricultural / Soil',
        'unit': 'kg/ha',
        'patterns': [
            r'(?:phosphorus|phosphate|soil\s*p|\bp\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)',
            r'(?:available\s*p|p\s*value)\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 300.0, 'default': 25.0
    },
    'potassium': {
        'label': 'Potassium (K)',
        'category': 'Agricultural / Soil',
        'unit': 'kg/ha',
        'patterns': [
            r'(?:potassium|potash|soil\s*k|\bk\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)',
            r'(?:available\s*k|k\s*value)\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 400.0, 'default': 20.0
    },
    'fertilizer': {
        'label': 'Fertilizer Applied',
        'category': 'Agricultural / Soil',
        'unit': 'kg/ha',
        'patterns': [
            r'(?:total\s*fertilizer|fertilizer\s*applied|fertilizer\s*rate|fertilizer|\bfert\b|\bnpk\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 600.0, 'default': 95.0
    },
    'soil_ph': {
        'label': 'Soil pH',
        'category': 'Agricultural / Soil',
        'unit': 'pH',
        'patterns': [
            r'(?:soil\s*ph|ph\s*level|\bph\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 3.0, 'max': 10.0, 'default': 6.8
    },
    'soil_moisture': {
        'label': 'Soil Moisture',
        'category': 'Agricultural / Soil',
        'unit': '%',
        'patterns': [
            r'(?:soil\s*moisture|moisture)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 100.0, 'default': 35.0
    },
    'pesticide': {
        'label': 'Pesticide',
        'category': 'Agricultural / Soil',
        'unit': 'kg/ha',
        'patterns': [
            r'(?:pesticide\s*applied|pesticide|\bpest\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 50.0, 'default': 2.5
    },
    'temperature': {
        'label': 'Temperature',
        'category': 'Weather',
        'unit': '°C',
        'patterns': [
            r'(?:temperature|air\s*temp|\btemp\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 5.0, 'max': 55.0, 'default': 28.5
    },
    'rainfall': {
        'label': 'Rainfall',
        'category': 'Weather',
        'unit': 'mm',
        'patterns': [
            r'(?:precipitation|rainfall|\brain\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 3000.0, 'default': 512.89
    },
    'humidity': {
        'label': 'Relative Humidity',
        'category': 'Weather',
        'unit': '%',
        'patterns': [
            r'(?:relative\s*humidity|humidity|\brh\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 10.0, 'max': 100.0, 'default': 75.0
    },
    'wind_speed': {
        'label': 'Wind Speed',
        'category': 'Weather',
        'unit': 'km/h',
        'patterns': [
            r'(?:wind\s*speed|wind\s*velocity|\bwind\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 0.0, 'max': 100.0, 'default': 12.0
    },
    'ndvi': {
        'label': 'NDVI (Vegetation)',
        'category': 'Satellite / Vegetation',
        'unit': 'index',
        'patterns': [
            r'(?:ndvi_max|ndvi_mean|ndvi_median|\bndvi\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': -1.0, 'max': 1.0, 'default': 0.4205
    },
    'evi': {
        'label': 'EVI Max (Biomass)',
        'category': 'Satellite / Vegetation',
        'unit': 'index',
        'patterns': [
            r'(?:evi_max|evi|evi_mean)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': -1.0, 'max': 1.5, 'default': 0.6470
    },
    'lst_day': {
        'label': 'LST Day (Surface Heat)',
        'category': 'Satellite / Vegetation',
        'unit': '°C',
        'patterns': [
            r'(?:lst_day|land\s*surface\s*temp|lst\s*max|\blst\b)\s*(?:\([^\)]*\))?\s*[:=]?\s*([0-9]+\.?[0-9]*)'
        ],
        'min': 10.0, 'max': 60.0, 'default': 39.65
    }
}

def extract_features_from_raster_file(contents: bytes, filename: str) -> Dict[str, Any]:
    """
    Extracts statistical metrics directly from binary satellite raster arrays (.tif, .tiff, .npy)
    """
    extracted = {}
    filename_lower = filename.lower()
    
    try:
        if filename_lower.endswith('.npy'):
            arr = np.load(io.BytesIO(contents)).astype(np.float32)
        else:
            arr = tifffile.imread(io.BytesIO(contents)).astype(np.float32)
            
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Determine band type from filename
        if 'evi' in filename_lower:
            val = float(np.max(arr))
            extracted['evi'] = {
                'value': round(val, 4),
                'confidence': 'High confidence (Raster Peak)',
                'label': 'EVI Max (Biomass)',
                'category': 'Satellite / Vegetation',
                'unit': 'index'
            }
        elif 'ndvi' in filename_lower:
            val = float(np.mean(arr))
            extracted['ndvi'] = {
                'value': round(val, 4),
                'confidence': 'High confidence (Raster Mean)',
                'label': 'NDVI (Vegetation)',
                'category': 'Satellite / Vegetation',
                'unit': 'index'
            }
        elif 'lst' in filename_lower or 'temp' in filename_lower:
            val = float(np.mean(arr))
            extracted['lst_day'] = {
                'value': round(val, 2),
                'confidence': 'High confidence (Thermal Raster Mean)',
                'label': 'LST Day (Surface Heat)',
                'category': 'Satellite / Vegetation',
                'unit': '°C'
            }
        elif 'rain' in filename_lower or 'precip' in filename_lower:
            val = float(np.mean(arr))
            extracted['rainfall'] = {
                'value': round(val, 2),
                'confidence': 'High confidence (Precipitation Raster Mean)',
                'label': 'Rainfall',
                'category': 'Weather',
                'unit': 'mm'
            }
    except Exception as e:
        print(f"[Raster Extract Warning] Could not process {filename}: {e}")
        
    return extracted

def lookup_dataset_record(district: str, year: int, season: str) -> Dict[str, Any]:
    """
    Looks up ground truth and environmental candidate features from spatial_integrated_dataset.csv
    """
    extracted = {}
    if not os.path.exists(DATASET_CSV):
        return extracted
        
    try:
        df = pd.read_csv(DATASET_CSV)
        match = df[(df['District'].str.lower() == district.lower()) & 
                   (df['Year'] == year) & 
                   (df['Season'].str.lower() == season.lower())]
                   
        if match.empty:
            # Fallback to District match
            match = df[(df['District'].str.lower() == district.lower()) & 
                       (df['Season'].str.lower() == season.lower())]
                       
        if not match.empty:
            row = match.iloc[0].to_dict()
            
            mapping = [
                ('temperature', 'Temperature', 'Temperature', 'Weather', '°C'),
                ('rainfall', 'Rainfall', 'Rainfall', 'Weather', 'mm'),
                ('humidity', 'Humidity', 'Relative Humidity', 'Weather', '%'),
                ('wind_speed', 'Wind_Speed', 'Wind Speed', 'Weather', 'km/h'),
                ('nitrogen', 'N', 'Nitrogen (N)', 'Agricultural / Soil', 'kg/ha'),
                ('phosphorus', 'P', 'Phosphorus (P)', 'Agricultural / Soil', 'kg/ha'),
                ('potassium', 'K', 'Potassium (K)', 'Agricultural / Soil', 'kg/ha'),
                ('fertilizer', 'Fertilizer', 'Fertilizer Applied', 'Agricultural / Soil', 'kg/ha'),
                ('soil_ph', 'Soil_PH', 'Soil pH', 'Agricultural / Soil', 'pH'),
                ('soil_moisture', 'Soil_Moisture', 'Soil Moisture', 'Agricultural / Soil', '%'),
                ('pesticide', 'Pesticide', 'Pesticide', 'Agricultural / Soil', 'kg/ha'),
                ('soil_type', 'Soil Type', 'Soil Classification', 'Agricultural / Soil', 'type'),
                ('ndvi', 'NDVI_mean', 'NDVI (Vegetation)', 'Satellite / Vegetation', 'index'),
                ('evi', 'EVI_max', 'EVI Max (Biomass)', 'Satellite / Vegetation', 'index'),
                ('lst_day', 'LST_Day_mean', 'LST Day (Surface Heat)', 'Satellite / Vegetation', '°C'),
            ]
            
            for key, col, label, cat, unit in mapping:
                if col in row and pd.notna(row[col]):
                    val = row[col]
                    if isinstance(val, (int, float)):
                        val = round(float(val), 4 if key in ['ndvi', 'evi'] else 2)
                    extracted[key] = {
                        'value': val,
                        'confidence': 'High confidence (Dataset Match)',
                        'label': label,
                        'category': cat,
                        'unit': unit
                    }
    except Exception as e:
        print(f"[Dataset Lookup Error] {e}")
        
    return extracted

def extract_features_from_text(text: str) -> Dict[str, Any]:
    """
    Parses text snippets and filenames using pattern recognition across candidate features.
    """
    cleaned_text = text.replace('\t', ' ').strip()
    extracted = {}
    
    # 1. District
    detected_district = None
    for dist in DISTRICTS:
        if re.search(rf'\b{re.escape(dist)}\b', cleaned_text, re.IGNORECASE):
            detected_district = dist
            extracted['district'] = {
                'value': dist,
                'confidence': 'High confidence',
                'label': 'District',
                'category': 'Regional Profile',
                'unit': 'name'
            }
            break
            
    # 2. Season
    detected_season = None
    for s in SEASONS:
        if re.search(rf'\b{re.escape(s)}\b', cleaned_text, re.IGNORECASE):
            detected_season = s
            extracted['season'] = {
                'value': s,
                'confidence': 'High confidence',
                'label': 'Crop Season',
                'category': 'Regional Profile',
                'unit': 'season'
            }
            break

    # 3. Year
    detected_year = None
    year_match = re.search(r'\b(20[0-3][0-9])\b', cleaned_text)
    if year_match:
        detected_year = int(year_match.group(1))
        extracted['year'] = {
            'value': detected_year,
            'confidence': 'High confidence',
            'label': 'Crop Year',
            'category': 'Regional Profile',
            'unit': 'year'
        }

    # 4. Soil Type
    for st in SOIL_TYPES:
        if re.search(rf'\b{re.escape(st)}\b', cleaned_text, re.IGNORECASE):
            extracted['soil_type'] = {
                'value': st,
                'confidence': 'High confidence',
                'label': 'Soil Classification',
                'category': 'Agricultural / Soil',
                'unit': 'type'
            }
            break

    # 5. Extract Numerical Fields
    for field_key, meta in FIELD_PATTERNS.items():
        for pattern in meta['patterns']:
            match = re.search(pattern, cleaned_text, re.IGNORECASE)
            if match:
                try:
                    val = float(match.group(1))
                    conf = 'High confidence' if meta['min'] <= val <= meta['max'] else 'Please verify'
                    extracted[field_key] = {
                        'value': val,
                        'confidence': conf,
                        'label': meta['label'],
                        'category': meta['category'],
                        'unit': meta['unit']
                    }
                    break
                except ValueError:
                    continue

    # 6. If District, Year, and Season were detected -> Look up dataset ground truth for remaining missing fields!
    if detected_district:
        yr = detected_year or 2015
        seas = detected_season or 'Kharif'
        dataset_records = lookup_dataset_record(detected_district, yr, seas)
        for k, v in dataset_records.items():
            if k not in extracted:
                extracted[k] = v

    # 7. Fertilizer remains an independent field; do not calculate it from N + P + K.
    return extracted
