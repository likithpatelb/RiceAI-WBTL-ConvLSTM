import os
import io
import re
import tempfile
import base64
import numpy as np
import pandas as pd

# Multi-engine raster imports
import rasterio
from rasterio.io import MemoryFile

import tifffile
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ['MPLCONFIGDIR'] = os.path.join(BASE_DIR, '.matplotlib')
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATASET_CSV = os.path.join(RESULTS_DIR, "spatial_integrated_dataset.csv")

# Configurable Max Upload Size (default: 100 MB per file)
MAX_UPLOAD_SIZE_MB = float(os.getenv("MAX_UPLOAD_SIZE_MB", "250.0"))

DISTRICTS = [
    'Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 
    'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 
    'Tirunelveli', 'Virudhunagar'
]

SEASONS = ['Kharif', 'Rabi', 'Zaid']
BANDS = ['NDVI', 'EVI', 'LST_Day', 'Rainfall']

COLORMAPS = {
    'NDVI': 'YlGn',
    'EVI': 'YlGnBu',
    'LST_Day': 'inferno',
    'Rainfall': 'Blues'
}

def parse_geotiff_filename(filename: str) -> Dict[str, Optional[Any]]:
    """
    Parses metadata tags (district, year, season, band) from filename if present.
    This metadata is strictly used for verification/tagging and NOT for overriding raster array values.
    """
    base_name = os.path.splitext(os.path.basename(filename))[0]
    cleaned = base_name.replace('Copy of ', '').replace('_', ' ').strip()
    
    district = None
    for d in DISTRICTS:
        if re.search(rf'\b{re.escape(d)}\b', cleaned, re.IGNORECASE):
            district = d
            break
            
    season = None
    for s in SEASONS:
        if re.search(rf'\b{re.escape(s)}\b', cleaned, re.IGNORECASE):
            season = s
            break
            
    year = None
    yr_match = re.search(r'\b(20\d\d)\b', cleaned)
    if yr_match:
        year = int(yr_match.group(1))
        
    band = None
    cleaned_upper = cleaned.upper()
    if 'LST' in cleaned_upper or 'TEMP' in cleaned_upper:
        band = 'LST_Day'
    elif 'RAIN' in cleaned_upper or 'PRECIP' in cleaned_upper:
        band = 'Rainfall'
    elif 'EVI' in cleaned_upper:
        band = 'EVI'
    elif 'NDVI' in cleaned_upper:
        band = 'NDVI'
        
    return {
        'district': district,
        'year': year,
        'season': season,
        'band': band,
        'original_filename': filename
    }

def extract_geotiff_header_metadata(tif_obj) -> Dict[str, Any]:
    """
    Extracts CRS, GeoKeyDirectory, tiepoints, pixel scale, and geographic bounds from GeoTIFF tags (tifffile fallback).
    """
    crs = "EPSG:4326 (WGS 84)"
    bounds = None
    pixel_scale = None
    tiepoint = None
    
    try:
        if hasattr(tif_obj, 'pages') and len(tif_obj.pages) > 0:
            page = tif_obj.pages[0]
            tag_dict = {tag.name: tag.value for tag in page.tags}
            
            if 'GeoAsciiParamsTag' in tag_dict:
                crs = str(tag_dict['GeoAsciiParamsTag']).strip('| ')
            elif 'GeoKeyDirectoryTag' in tag_dict:
                keys = tag_dict['GeoKeyDirectoryTag']
                for i in range(4, len(keys), 4):
                    if i + 3 < len(keys) and keys[i] == 2048:
                        crs = f"EPSG:{keys[i+3]} (WGS 84)"
                        
            if 'ModelPixelScaleTag' in tag_dict:
                pixel_scale = tag_dict['ModelPixelScaleTag']
            if 'ModelTiepointTag' in tag_dict:
                tiepoint = tag_dict['ModelTiepointTag']
                
            if pixel_scale and tiepoint and len(tiepoint) >= 6:
                orig_x, orig_y = tiepoint[3], tiepoint[4]
                sx, sy = pixel_scale[0], pixel_scale[1]
                h, w = page.shape[:2]
                min_x = round(float(orig_x), 4)
                max_x = round(float(orig_x + w * sx), 4)
                max_y = round(float(orig_y), 4)
                min_y = round(float(orig_y - h * sy), 4)
                bounds = [min_x, min_y, max_x, max_y]
    except Exception as e:
        print(f"[GeoTIFF Header Parse Info] {e}")
        
    return {
        'crs': crs,
        'bounds': bounds,
        'pixel_scale': pixel_scale
    }

def generate_raster_preview_base64(arr: np.ndarray, band: str) -> str:
    """
    Generates a colormapped PNG thumbnail preview from the actual 2D GeoTIFF array.
    Uses actual array values, never random noise.
    """
    try:
        arr_2d = np.squeeze(arr)
        if arr_2d.ndim != 2:
            return ""
            
        valid_mask = ~np.isnan(arr_2d) & np.isfinite(arr_2d)
        if not np.any(valid_mask):
            return ""
            
        cmap_name = COLORMAPS.get(band, 'viridis')
        fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=80)
        fig.patch.set_facecolor('#0f172a')
        
        masked_arr = np.ma.masked_invalid(arr_2d)
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color='#0b0f17')
        
        ax.imshow(masked_arr, cmap=cmap)
        ax.axis('off')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, facecolor='#0f172a')
        plt.close(fig)
        buf.seek(0)
        return f"data:image/png;base64,{base64.b64encode(buf.read()).decode('utf-8')}"
    except Exception as e:
        print(f"[Raster Preview Generation Skipped] {e}")
        return ""

def process_single_geotiff(contents: bytes, filename: str, content_type: str = "image/tiff") -> Dict[str, Any]:
    """
    Reads a GeoTIFF raster file from actual bytes (supporting real Google Earth Engine exported float32/float64 TIFFs),
    converts to numeric array, ignores NoData/NaN/Inf pixels, and computes exact spatial statistics.
    """
    file_size_kb = round(len(contents) / 1024, 2)
    file_size_mb = round(len(contents) / (1024 * 1024), 2)
    
    if file_size_mb > MAX_UPLOAD_SIZE_MB:
        raise ValueError(f"File '{filename}' ({file_size_mb} MB) exceeds maximum upload size limit of {MAX_UPLOAD_SIZE_MB} MB.")
        
    print(f"\n[GeoTIFF Ingestion] Processing file: {filename} ({file_size_kb} KB)")

    meta = parse_geotiff_filename(filename)
    band = meta['band'] or 'NDVI'

    arr = None
    crs_str = None
    bounds_val = None
    dtype_str = None
    bands_count = 1
    engine_used = None
    nodata_val = None

    # 1. Primary Engine: rasterio (Native GDAL/GeoTIFF engine with LZW/Deflate/Float64 GEE support)
    try:
        with MemoryFile(contents) as memfile:
            with memfile.open() as src:
                arr = src.read(1).astype(np.float64)
                bands_count = src.count
                dtype_str = str(src.dtypes[0]) if src.dtypes else str(arr.dtype)
                crs_str = str(src.crs) if src.crs else "Not specified in TIFF tags"
                if src.bounds:
                    b = src.bounds
                    bounds_val = [round(float(b.left), 4), round(float(b.bottom), 4), round(float(b.right), 4), round(float(b.top), 4)]
                nodata_val = src.nodata
                engine_used = "rasterio (GDAL)"
    except Exception as e_rasterio:
        print(f"[GeoTIFF Ingestion] rasterio open failed for '{filename}': {e_rasterio}")
        
        # 2. Fallback Engine 1: tifffile
        try:
            with tifffile.TiffFile(io.BytesIO(contents)) as tif:
                page = tif.pages[0]
                arr = page.asarray().astype(np.float64)
                dtype_str = str(page.dtype)
                header_meta = extract_geotiff_header_metadata(tif)
                crs_str = header_meta['crs']
                bounds_val = header_meta['bounds']
                engine_used = "tifffile"
        except Exception as e_tifffile:
            print(f"[GeoTIFF Ingestion] tifffile open failed for '{filename}': {e_tifffile}")
            
            # 3. Fallback Engine 2: PIL / Pillow
            try:
                pil_img = Image.open(io.BytesIO(contents))
                arr = np.array(pil_img).astype(np.float64)
                dtype_str = str(arr.dtype)
                crs_str = "Not specified in TIFF tags"
                bounds_val = None
                engine_used = "PIL"
            except Exception as e_pil:
                raise ValueError(
                    f"Unable to parse GeoTIFF raster '{filename}': Unsupported raster format or compression structure. "
                    f"Error details: rasterio ({str(e_rasterio)}), tifffile ({str(e_tifffile)}), PIL ({str(e_pil)})"
                )

    if arr is None:
        raise ValueError(f"Unable to extract raster pixel array from '{filename}'.")

    arr_2d = np.squeeze(arr)
    H, W = arr_2d.shape[:2] if arr_2d.ndim >= 2 else (1, arr_2d.size)
    total_pixels = int(H * W)

    # Filter valid pixels (exclude NaN, Inf, and NoData if specified)
    valid_mask = ~np.isnan(arr_2d) & np.isfinite(arr_2d)
    if nodata_val is not None and not np.isnan(nodata_val):
        valid_mask = valid_mask & (arr_2d != nodata_val)

    valid_data = arr_2d[valid_mask]
    valid_count = int(len(valid_data))
    nodata_count = total_pixels - valid_count

    if valid_count == 0:
        raise ValueError(f"GeoTIFF raster '{filename}' contains 0 valid numeric pixels (all {total_pixels} pixels are NaN, Infinity, or NoData).")

    # Calculate statistics from actual pixel array without arbitrary rescaling
    mean_val = float(np.mean(valid_data))
    std_val = float(np.std(valid_data))
    min_val = float(np.min(valid_data))
    max_val = float(np.max(valid_data))
    median_val = float(np.median(valid_data))
    p25_val = float(np.percentile(valid_data, 25))
    p75_val = float(np.percentile(valid_data, 75))

    # Aggregation Rules (Preserve native units & feature keys):
    # EVI -> Spatial Max
    # NDVI, LST_Day, Rainfall -> Spatial Mean
    if band == 'EVI':
        extracted_feature_key = 'evi'
        extracted_value = round(mean_val, 4)
        aggregation_method = f"Spatial Mean of EVI_max composite (Peak pixel max = {round(max_val, 4)})"
        unit = "index"
        label = "EVI Max (Biomass)"
    elif band == 'NDVI':
        extracted_feature_key = 'ndvi'
        extracted_value = round(mean_val, 4)
        aggregation_method = "Spatial Mean (NDVI_mean)"
        unit = "index"
        label = "NDVI (Vegetation)"
    elif band == 'LST_Day':
        extracted_feature_key = 'lst_day'
        extracted_value = round(mean_val, 4)
        aggregation_method = "Spatial Mean (LST_Day_mean)"
        unit = "°C"
        label = "LST Day (Surface Heat)"
    elif band == 'Rainfall':
        extracted_feature_key = 'rainfall'
        extracted_value = round(mean_val, 4)
        aggregation_method = "Spatial Mean (Rainfall_mean)"
        unit = "mm"
        label = "Rainfall"
    else:
        extracted_feature_key = band.lower()
        extracted_value = round(mean_val, 4)
        aggregation_method = "Spatial Mean"
        unit = ""
        label = band

    print(f"✓ [GeoTIFF Ingestion] Extracted {label}: {extracted_value} {unit} via {engine_used} (Pixels: {valid_count}/{total_pixels})")

    preview_b64 = generate_raster_preview_base64(arr_2d, band)

    return {
        'filename': filename,
        'file_size_kb': file_size_kb,
        'band': band,
        'label': label,
        'feature_key': extracted_feature_key,
        'district': meta['district'],
        'year': meta['year'],
        'season': meta['season'],
        'width': W,
        'height': H,
        'dimensions': f"{W} × {H} px",
        'shape': [H, W],
        'bands_count': bands_count,
        'data_type': dtype_str,
        'crs': crs_str,
        'bounds': bounds_val,
        'engine_used': engine_used,
        'total_pixels': total_pixels,
        'valid_pixels': valid_count,
        'nodata_pixels': nodata_count,
        'nodata_value': str(nodata_val) if nodata_val is not None else 'NaN',
        'extracted_value': extracted_value,
        'unit': unit,
        'aggregation_method': aggregation_method,
        'statistics': {
            'mean': round(mean_val, 4),
            'max': round(max_val, 4),
            'min': round(min_val, 4),
            'std': round(std_val, 4),
            'median': round(median_val, 4),
            'p25': round(p25_val, 4),
            'p75': round(p75_val, 4)
        },
        'preview_image': preview_b64,
        'status': f'✓ GeoTIFF successfully processed using {engine_used}'
    }

def process_multiple_geotiffs(file_items: List[Tuple[str, bytes, str]]) -> Dict[str, Any]:
    """
    Processes multiple uploaded GeoTIFF raster files from actual byte contents using rasterio/GDAL.
    Performs metadata consistency checks and returns actual spatial statistics.
    """
    processed_rasters = []
    combined_candidate_features = {}
    
    districts_found = set()
    years_found = set()
    seasons_found = set()
    
    for item in file_items:
        if len(item) == 3:
            filename, contents, ctype = item
        else:
            filename, contents = item[0], item[1]
            ctype = "image/tiff"
            
        raster_info = process_single_geotiff(contents, filename, ctype)
        processed_rasters.append(raster_info)
        
        if raster_info['district']: districts_found.add(raster_info['district'])
        if raster_info['year']: years_found.add(raster_info['year'])
        if raster_info['season']: seasons_found.add(raster_info['season'])
        
        k = raster_info['feature_key']
        combined_candidate_features[k] = {
            'value': raster_info['extracted_value'],
            'confidence': f"✓ Authentic Pixel Data ({raster_info['aggregation_method']})",
            'label': raster_info['label'],
            'unit': raster_info['unit'],
            'source_raster': filename,
            'statistics': raster_info['statistics']
        }

    consistency_warnings = []
    if len(districts_found) > 1:
        consistency_warnings.append(f"⚠️ Uploaded rasters reference multiple districts: {', '.join(districts_found)}")
    if len(years_found) > 1:
        consistency_warnings.append(f"⚠️ Uploaded rasters reference multiple crop years: {', '.join(map(str, years_found))}")
    if len(seasons_found) > 1:
        consistency_warnings.append(f"⚠️ Uploaded rasters reference multiple seasons: {', '.join(seasons_found)}")
        
    resolved_district = list(districts_found)[0] if len(districts_found) == 1 else (processed_rasters[0]['district'] if processed_rasters else None)
    resolved_year = list(years_found)[0] if len(years_found) == 1 else (processed_rasters[0]['year'] if processed_rasters else None)
    resolved_season = list(seasons_found)[0] if len(seasons_found) == 1 else (processed_rasters[0]['season'] if processed_rasters else None)

    return {
        'status': 'success',
        'rasters_processed_count': len(processed_rasters),
        'processed_rasters': processed_rasters,
        'metadata_summary': {
            'district': resolved_district,
            'year': resolved_year,
            'season': resolved_season,
            'is_consistent': len(consistency_warnings) == 0,
            'warnings': consistency_warnings
        },
        'extracted_raster_features': combined_candidate_features,
        'message': f"Successfully processed {len(processed_rasters)} GeoTIFF rasters using {processed_rasters[0]['engine_used'] if processed_rasters else 'rasterio'}."
    }
