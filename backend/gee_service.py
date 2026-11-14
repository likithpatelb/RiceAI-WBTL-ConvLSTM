import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from datetime import datetime

# ==========================================================
# PATHS & CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET_CSV = os.path.join(RESULTS_DIR, "spatial_integrated_dataset.csv")

# Google Earth Engine Cloud Project
# Google Earth Engine Cloud Project
GEE_PROJECT = "rice-yield-prediction-505316"

# Render service account
GEE_SERVICE_ACCOUNT = "riceai-render@rice-yield-prediction-505316.iam.gserviceaccount.com"
GEE_KEY_FILE = "/etc/secrets/gee-service-account.json"

# ==========================================================
# DISTRICT COORDINATES & BOUNDING BOXES (Tamil Nadu, India)
# ==========================================================

DISTRICT_COORDINATES = {
    "Dindigul": {
        "lat": 10.3673, "lon": 77.9803,
        "bbox": [77.50, 10.05, 78.30, 10.75]
    },
    "Kanyakumari": {
        "lat": 8.0883, "lon": 77.5385,
        "bbox": [77.15, 8.05, 77.60, 8.55]
    },
    "Madurai": {
        "lat": 9.9252, "lon": 78.1198,
        "bbox": [77.70, 9.60, 78.50, 10.25]
    },
    "Ramanathapuram": {
        "lat": 9.3639, "lon": 78.8395,
        "bbox": [78.25, 9.10, 79.35, 9.85]
    },
    "Sivagangai": {
        "lat": 9.8433, "lon": 78.4809,
        "bbox": [78.20, 9.50, 79.05, 10.30]
    },
    "The Nilgiris": {
        "lat": 11.4916, "lon": 76.7337,
        "bbox": [76.40, 11.15, 77.05, 11.75]
    },
    "Theni": {
        "lat": 10.0104, "lon": 77.4768,
        "bbox": [77.15, 9.60, 77.75, 10.25]
    },
    "Thoothukudi": {
        "lat": 8.7642, "lon": 78.1348,
        "bbox": [77.75, 8.40, 78.45, 9.25]
    },
    "Tirunelveli": {
        "lat": 8.7139, "lon": 77.7567,
        "bbox": [77.20, 8.20, 78.10, 9.35]
    },
    "Virudhunagar": {
        "lat": 9.5680, "lon": 77.9624,
        "bbox": [77.40, 9.20, 78.30, 9.85]
    }
}

# ==========================================================
# SEASONAL DATE WINDOWS
# ==========================================================

SEASON_DATES = {
    "Kharif": {
        "start": "06-01", "end": "09-30",
        "name": "Southwest Monsoon / Kharif"
    },
    "Rabi": {
        "start": "10-01", "end": "01-31",
        "name": "Northeast Monsoon / Rabi"
    },
    "Zaid": {
        "start": "02-01", "end": "05-31",
        "name": "Summer / Zaid"
    }
}

def safe_float(val, default=0.0):
    """Safely cast value to float."""
    try:
        if val is None or pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default

def get_season_date_range(year: int, season: str):
    """
    Constructs exact start and end date strings for a given crop year and season.
    For Rabi season, the end date automatically crosses into year+1 (e.g. 2025 Rabi -> 2025-10-01 to 2026-01-31).
    """
    season_info = SEASON_DATES.get(season, SEASON_DATES["Kharif"])
    start_date = f"{year}-{season_info['start']}"
    
    if season == "Rabi":
        end_date = f"{year + 1}-{season_info['end']}"
    else:
        end_date = f"{year}-{season_info['end']}"
        
    return start_date, end_date, season_info["name"]


def _get_historical_landsat_vegetation(roi, start_date: str, end_date: str):
    """Historical Landsat fallback for years before Sentinel-2 availability."""
    try:
        import ee

        def mask_landsat_sr(img):
            qa = img.select("QA_PIXEL")
            mask = (
                qa.bitwiseAnd(1 << 1).eq(0)
                .And(qa.bitwiseAnd(1 << 2).eq(0))
                .And(qa.bitwiseAnd(1 << 3).eq(0))
                .And(qa.bitwiseAnd(1 << 4).eq(0))
                .And(qa.bitwiseAnd(1 << 5).eq(0))
            )
            return img.updateMask(mask)

        landsat_collections = [
            ("LANDSAT/LT05/C02/T1_L2", "SR_B3", "SR_B4", "SR_B1", "Landsat 5 SR"),
            ("LANDSAT/LE07/C02/T1_L2", "SR_B3", "SR_B4", "SR_B1", "Landsat 7 SR"),
        ]

        for collection_id, red_band, nir_band, blue_band, label in landsat_collections:
            collection = (
                ee.ImageCollection(collection_id)
                .filterBounds(roi)
                .filterDate(start_date, end_date)
                .select([red_band, nir_band, blue_band, "QA_PIXEL"], ["red", "nir", "blue", "QA_PIXEL"])
            )
            collection_count = collection.size().getInfo()
            if collection_count == 0:
                continue

            def add_indices(image):
                red = image.select("red").multiply(0.0000275).add(-0.2)
                nir = image.select("nir").multiply(0.0000275).add(-0.2)
                blue = image.select("blue").multiply(0.0000275).add(-0.2)

                ndvi = nir.subtract(red).divide(nir.add(red).max(0.0001)).rename("NDVI")
                denom = nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0)
                denom = denom.where(denom.abs().lt(0.01), 0.01)
                evi = nir.subtract(red).multiply(2.5).divide(denom).rename("EVI")
                sr = image.select(["red", "nir", "blue"]).multiply(0.0000275).add(-0.2)
                return sr.addBands([ndvi, evi])

            proc = collection.map(mask_landsat_sr).map(add_indices)
            ndvi_res = proc.select("NDVI").mean().reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=30, maxPixels=1e9
            ).get("NDVI")
            evi_res = proc.select("EVI").max().reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=30, maxPixels=1e9
            ).get("EVI")

            ndvi_mean = safe_float(ndvi_res.getInfo(), None)
            evi_max = safe_float(evi_res.getInfo(), None)

            if ndvi_mean is not None and evi_max is not None:
                return ndvi_mean, evi_max, f"{collection_id} (historical Landsat fallback)"

        return None, None, None
    except Exception as exc:
        print(f"[GEE Landsat fallback] {exc}")
        return None, None, None


def fetch_gee_satellite_data(district: str, year: int, season: str) -> Dict[str, Any]:
    """
    Fetches satellite and environmental parameters strictly matching the WBTL-ConvLSTM pipeline.
    
    1. Historical Archive (2006-2016):
       Directly retrieves exact historical training records from results/spatial_integrated_dataset.csv.
       
    2. Current / Future / Live Years (e.g. 2024, 2025, 2026):
       Queries Google Earth Engine API using project 'rice-yield-prediction-505316':
       - Sentinel-2 SR Harmonized (COPERNICUS/S2_SR_HARMONIZED) for NDVI_mean & EVI_max
       - MODIS LST (MODIS/061/MOD11A2) for LST_Day_mean
       - CHIRPS Rainfall (UCSB-CHG/CHIRPS/DAILY) for Rainfall_mean

    3. Historical fallback (2000-2005):
       Sentinel-2 is unavailable before 2006; use Landsat Collection 2 SR when needed.
    """
    coords = DISTRICT_COORDINATES.get(district, {"lat": 10.0, "lon": 78.0, "bbox": [77.5, 9.5, 78.5, 10.5]})
    start_date, end_date, season_name = get_season_date_range(year, season)
    date_range = f"{start_date} to {end_date}"

    # ======================================================
    # 1. HISTORICAL TRAINING DATASET (2006–2016)
    # ======================================================
    if year <= 2016 and os.path.exists(DATASET_CSV):
        try:
            df = pd.read_csv(DATASET_CSV)
            df.columns = [str(c).strip() for c in df.columns]

            match = df[
                (df["District"].astype(str).str.strip().str.lower() == district.strip().lower()) &
                (pd.to_numeric(df["Year"], errors="coerce") == int(year)) &
                (df["Season"].astype(str).str.strip().str.lower() == season.strip().lower())
            ]

            if not match.empty:
                row = match.iloc[0]
                ndvi_val = safe_float(row["NDVI_mean"])
                evi_val = safe_float(row["EVI_max"])
                lst_val = safe_float(row["LST_Day_mean"])
                rain_val = safe_float(row["Rainfall_mean"])
                temp_val = safe_float(row["Temperature"])
                humidity_val = safe_float(row["Humidity"])
                wind_val = safe_float(row["Wind_Speed"])
                soil_type_val = str(row["Soil Type"]).strip()
                fertilizer_val = safe_float(row["Fertilizer"])

                n_val = safe_float(row.get("N", 50.0), 50.0)
                p_val = safe_float(row.get("P", 25.0), 25.0)
                k_val = safe_float(row.get("K", 20.0), 20.0)
                soil_ph_val = safe_float(row.get("Soil_PH", 6.8), 6.8)
                soil_moisture_val = safe_float(row.get("Soil_Moisture", 35.0), 35.0)
                pesticide_val = safe_float(row.get("Pesticide", 2.5), 2.5)

                return {
                    "status": "success",
                    "data_source_mode": "Historical Archive (Exact GEE Rasters)",
                    "is_historical_training_record": True,
                    "district": district,
                    "year": year,
                    "season": season,
                    "season_label": season_name,
                    "date_range": date_range,
                    "data_period": f"Archived Season ({date_range})",
                    "observation_date": f"Historical Archive ({year})",
                    "coordinates": coords,
                    "satellite_bands": {
                        "ndvi": round(ndvi_val, 4),
                        "evi": round(evi_val, 4),
                        "lst_day": round(lst_val, 2),
                        "satellite_rainfall": round(rain_val, 2)
                    },
                    "environmental_data": {
                        "rainfall": round(rain_val, 2),
                        "temperature": round(temp_val, 1),
                        "humidity": round(humidity_val, 1),
                        "wind_speed": round(wind_val, 1),
                        "soil_type": soil_type_val,
                        "fertilizer": round(fertilizer_val, 1),
                        "nitrogen": round(n_val, 1),
                        "phosphorus": round(p_val, 1),
                        "potassium": round(k_val, 1),
                        "soil_ph": round(soil_ph_val, 2),
                        "soil_moisture": round(soil_moisture_val, 1),
                        "pesticide": round(pesticide_val, 1)
                    },
                    "satellite_sources": {
                        "sentinel2": "COPERNICUS/S2_SR_HARMONIZED (Archived)",
                        "modis_lst": "MODIS/061/MOD11A2 (Archived)",
                        "chirps_rainfall": "UCSB-CHG/CHIRPS/DAILY (Archived)"
                    },
                    "provenance": {
                        "district": district,
                        "year": year,
                        "season": season,
                        "source": "Historical Training Archive (2006-2016)",
                        "validation_status": "✓ Authentic archived training record"
                    },
                    "message": f"Retrieved historical GEE features for {district} ({season} {year})."
                }
        except Exception as e:
            print(f"[GEE Service Archive Error] {e}")

    # ======================================================
    # 2. LIVE GOOGLE EARTH ENGINE EXTRACTION (e.g. 2024, 2025, 2026)
    # ======================================================
    try:
        import ee

        if os.path.exists(GEE_KEY_FILE):
            credentials = ee.ServiceAccountCredentials(
                GEE_SERVICE_ACCOUNT,
                key_file=GEE_KEY_FILE
            )
            ee.Initialize(credentials=credentials, project=GEE_PROJECT)
        else:
            # Use normal local authentication on your Mac
            ee.Initialize(project=GEE_PROJECT)


        
        bbox = coords["bbox"]
        roi = ee.Geometry.Rectangle(bbox)
        vegetation_source = "COPERNICUS/S2_SR_HARMONIZED"
        ndvi_mean = None
        evi_max = None

        # --------------------------------------------------
        # SENTINEL-2 (NDVI_mean & EVI_max) WITH PER-PIXEL SCL CLOUD MASKING
        # --------------------------------------------------
        def mask_s2_clouds(img):
            scl = img.select("SCL")
            mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10))
            return img.updateMask(mask)

        s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
            .filterBounds(roi) \
            .filterDate(start_date, end_date) \
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 35)) \
            .map(mask_s2_clouds)

        s2_count = s2.size().getInfo()

        if s2_count == 0 and year <= 2005:
            ndvi_mean, evi_max, vegetation_source = _get_historical_landsat_vegetation(roi, start_date, end_date)
            if ndvi_mean is None or evi_max is None:
                raise RuntimeError(
                    f"No usable vegetation source for {district} ({season} {year}) in {date_range}. "
                    f"Sentinel-2 (COPERNICUS/S2_SR_HARMONIZED) returned no cloud-free scenes, and the historical Landsat fallback "
                    f"(LANDSAT/LT05/C02/T1_L2 or LANDSAT/LE07/C02/T1_L2) also produced zero valid observations."
                )
        elif s2_count == 0:
            raise RuntimeError(
                f"No cloud-filtered Sentinel-2 images found for {district} between {start_date} and {end_date}. "
                f"The vegetation source COPERNICUS/S2_SR_HARMONIZED is required for this workflow."
            )

        if ndvi_mean is None and evi_max is None:
            def add_indices(image):
                nir = image.select("B8").multiply(0.0001)
                red = image.select("B4").multiply(0.0001)
                blue = image.select("B2").multiply(0.0001)

                ndvi = nir.subtract(red).divide(nir.add(red).max(0.0001)).rename("NDVI")
                denom = nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0)
                denom = denom.where(denom.abs().lt(0.01), 0.01)
                evi = nir.subtract(red).multiply(2.5).divide(denom)
                evi = evi.updateMask(evi.gte(-0.2).And(evi.lte(1.0))).rename("EVI")
                return image.addBands([ndvi, evi])

            s2_proc = s2.map(add_indices)
            ndvi_res = s2_proc.select("NDVI").mean().reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=200, maxPixels=1e9
            ).get("NDVI").getInfo()
            ndvi_mean = safe_float(ndvi_res, None)
            evi_res = s2_proc.select("EVI").max().reduceRegion(
                reducer=ee.Reducer.mean(), geometry=roi, scale=200, maxPixels=1e9
            ).get("EVI").getInfo()
            evi_max = safe_float(evi_res, None)

        # --------------------------------------------------
        # MODIS LST Day (LST_Day_mean in °C)
        # --------------------------------------------------
        modis = ee.ImageCollection("MODIS/061/MOD11A2") \
            .filterBounds(roi) \
            .filterDate(start_date, end_date)

        modis_count = modis.size().getInfo()

        if modis_count > 0:
            lst_res = modis.select("LST_Day_1km").mean() \
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=roi, scale=1000, maxPixels=1e9) \
                .get("LST_Day_1km").getInfo()
            lst_raw = safe_float(lst_res, None)
            lst_c = (lst_raw * 0.02 - 273.15) if lst_raw is not None else None
        else:
            lst_c = None

        # --------------------------------------------------
        # CHIRPS Daily Rainfall (Rainfall_mean in mm)
        # --------------------------------------------------
        chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY") \
            .filterBounds(roi) \
            .filterDate(start_date, end_date)

        chirps_count = chirps.size().getInfo()

        if chirps_count > 0:
            rain_res = chirps.select("precipitation").sum() \
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=roi, scale=5000, maxPixels=1e9) \
                .get("precipitation").getInfo()
            rain_total = safe_float(rain_res, None)
        else:
            rain_total = None

        # --------------------------------------------------
        # VALIDATE LIVE OBSERVATIONS
        # --------------------------------------------------
        if ndvi_mean is None or evi_max is None or lst_c is None or rain_total is None:
            missing_sources = []
            if ndvi_mean is None: missing_sources.append(f"NDVI ({vegetation_source})")
            if evi_max is None: missing_sources.append(f"EVI ({vegetation_source})")
            if lst_c is None: missing_sources.append("LST_Day (MODIS/061/MOD11A2)")
            if rain_total is None: missing_sources.append("Rainfall (UCSB-CHG/CHIRPS/DAILY)")
            raise RuntimeError(
                f"Missing required Earth Engine source(s): {', '.join(missing_sources)}. "
                f"Check collection availability and cloud masking for {district} ({season} {year}) in {date_range}."
            )

        today_str = datetime.now().strftime("%Y-%m-%d")

        # District-specific historical averages from spatial_integrated_dataset.csv
        dist_fertilizer = 95.0
        dist_soil_type = "Clay Loam"
        dist_n, dist_p, dist_k = 120.0, 45.0, 55.0
        dist_ph, dist_moisture, dist_pesticide = 6.8, 35.0, 2.5
        dist_humidity, dist_wind = 75.0, 12.0

        if os.path.exists(DATASET_CSV):
            try:
                df_bench = pd.read_csv(DATASET_CSV)
                df_bench.columns = [str(c).strip() for c in df_bench.columns]
                d_match = df_bench[df_bench["District"].astype(str).str.strip().str.lower() == district.strip().lower()]
                if not d_match.empty:
                    dist_fertilizer = safe_float(d_match["Fertilizer"].mean(), 95.0)
                    dist_soil_type = str(d_match["Soil Type"].mode()[0]).strip() if "Soil Type" in d_match else "Clay Loam"
                    dist_n = safe_float(d_match["N"].mean(), 120.0) if "N" in d_match else 120.0
                    dist_p = safe_float(d_match["P"].mean(), 45.0) if "P" in d_match else 45.0
                    dist_k = safe_float(d_match["K"].mean(), 55.0) if "K" in d_match else 55.0
                    dist_ph = safe_float(d_match["Soil_PH"].mean(), 6.8) if "Soil_PH" in d_match else 6.8
                    dist_moisture = safe_float(d_match["Soil_Moisture"].mean(), 35.0) if "Soil_Moisture" in d_match else 35.0
                    dist_pesticide = safe_float(d_match["Pesticide"].mean(), 2.5) if "Pesticide" in d_match else 2.5
                    dist_humidity = safe_float(d_match["Humidity"].mean(), 75.0) if "Humidity" in d_match else 75.0
                    dist_wind = safe_float(d_match["Wind_Speed"].mean(), 12.0) if "Wind_Speed" in d_match else 12.0
            except Exception as bench_err:
                print(f"[GEE District Benchmark Lookup] {bench_err}")

        return {
            "status": "success",
            "data_source_mode": f"GEE Satellite Data ({season} {year})",
            "is_historical_training_record": False,
            "district": district,
            "year": year,
            "season": season,
            "season_label": season_name,
            "date_range": date_range,
            "data_period": f"{season} {year} ({date_range})",
            "observation_date": f"{season} {year} ({start_date} to {end_date})",
            "coordinates": coords,
            "sentinel2_image_count": s2_count,
            "modis_image_count": modis_count,
            "chirps_image_count": chirps_count,
            "satellite_bands": {
                "ndvi": round(float(ndvi_mean), 4),
                "evi": round(float(evi_max), 4),
                "lst_day": round(float(lst_c), 2),
                "satellite_rainfall": round(float(rain_total), 2)
            },
            "environmental_data": {
                "rainfall": round(float(rain_total), 2),
                "temperature": round(float(lst_c), 1),
                "humidity": round(dist_humidity, 1),
                "wind_speed": round(dist_wind, 1),
                "soil_type": dist_soil_type,
                "fertilizer": round(dist_fertilizer, 1),
                "nitrogen": round(dist_n, 1),
                "phosphorus": round(dist_p, 1),
                "potassium": round(dist_k, 1),
                "soil_ph": round(dist_ph, 2),
                "soil_moisture": round(dist_moisture, 1),
                "pesticide": round(dist_pesticide, 1)
            },
            "parameter_provenance": {
                "ndvi": {"source": vegetation_source, "type": "live_remote_sensing", "used_by_neural_network": True},
                "evi": {"source": vegetation_source, "type": "live_remote_sensing", "used_by_neural_network": True},
                "lst_day": {"source": "MODIS LST Day (1km)", "type": "live_remote_sensing", "used_by_neural_network": True},
                "satellite_rainfall": {"source": "CHIRPS Daily Precipitation", "type": "live_remote_sensing", "used_by_neural_network": True},
                "fertilizer": {"source": "Historical District Mean Benchmark", "type": "historical_district_benchmark", "used_by_neural_network": True},
                "soil_type": {"source": "Historical District Primary Mode", "type": "historical_district_benchmark", "used_by_neural_network": True},
                "nitrogen": {"source": "Historical District Mean Benchmark", "type": "historical_district_benchmark", "used_by_neural_network": False, "note": "Used by Agronomic Action Engine"},
                "phosphorus": {"source": "Historical District Mean Benchmark", "type": "historical_district_benchmark", "used_by_neural_network": False, "note": "Used by Agronomic Action Engine"},
                "potassium": {"source": "Historical District Mean Benchmark", "type": "historical_district_benchmark", "used_by_neural_network": False, "note": "Used by Agronomic Action Engine"},
                "soil_ph": {"source": "Historical District Mean Benchmark", "type": "historical_district_benchmark", "used_by_neural_network": False, "note": "Used by Agronomic Action Engine"}
            },
            "satellite_sources": {
                "sentinel2": (f"{vegetation_source} ({s2_count} scenes)" if s2_count > 0 else f"{vegetation_source}"),
                "modis_lst": f"MODIS/061/MOD11A2 ({modis_count} scenes)",
                "chirps_rainfall": f"UCSB-CHG/CHIRPS/DAILY ({chirps_count} scenes)"
            },
            "provenance": {
                "district": district,
                "year": year,
                "season": season,
                "source": f"GEE Live Remote Sensing + District Historical Benchmarks ({start_date} to {end_date})",
                "validation_status": "✓ Authentic Earth Engine Satellite Observations & District Historical Benchmarks"
            },
            "message": f"Successfully fetched GEE satellite observations for {district} ({season} {year})."
        }

    except Exception as ee_err:
        print(f"[GEE Live Extraction Warning] {ee_err}")

    # ======================================================
    # 3. LIVE DATA UNAVAILABLE / ERROR RESPONSE
    # ======================================================
    return {
        "status": "unavailable",
        "data_source_mode": "Live Satellite Data Unavailable",
        "is_historical_training_record": False,
        "district": district,
        "year": year,
        "season": season,
        "season_label": season_name,
        "date_range": date_range,
        "data_period": f"Current Season ({date_range})",
        "observation_date": "Unavailable",
        "coordinates": coords,
        "satellite_bands": None,
        "environmental_data": None,
        "satellite_sources": None,
        "provenance": {
            "district": district,
            "year": year,
            "season": season,
            "note": f"Live satellite observation data for {district} ({season} {year}) could not be retrieved from Earth Engine."
        },
        "message": f"Current satellite data is unavailable for {district} ({season} {year}). Live GEE data retrieval was incomplete. Prediction was not performed."
    }
