# %% [markdown]
# # Module 2: Spatial Image Processing
# This notebook processes Google Earth Engine satellite GeoTIFF files, extracts spatial statistics, and creates spatial image tensors.
# Expected file count: 10 districts × 11 years × 3 seasons × 4 bands = 1320 valid files.

# %%
import os
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from tqdm import tqdm

# Path resolution
if os.path.basename(os.getcwd()) == "notebooks":
    res_dir = "../results"
    img_dir = "../Spatial_images"
else:
    res_dir = "results"
    img_dir = "Spatial_images"

os.makedirs(res_dir, exist_ok=True)

# %% [markdown]
# ## 1. Identify Extra and Duplicate Files
# We scan the images folder to identify and log extra files (e.g. starting with "Copy of ").

# %%
districts = ['Dindigul', 'Kanyakumari', 'Madurai', 'Ramanathapuram', 'Sivagangai', 'The Nilgiris', 'Theni', 'Thoothukudi', 'Tirunelveli', 'Virudhunagar']
years = list(range(2006, 2017))
seasons = ['Kharif', 'Rabi', 'Zaid']
bands = ['NDVI', 'EVI', 'LST_Day', 'Rainfall']

# Standardized District Bounding Box Geometries matching backend/gee_service.py
DISTRICT_COORDINATES = {
    "Dindigul": {"lat": 10.3673, "lon": 77.9803, "bbox": [77.50, 10.05, 78.30, 10.75]},
    "Kanyakumari": {"lat": 8.0883, "lon": 77.5385, "bbox": [77.15, 8.05, 77.60, 8.55]},
    "Madurai": {"lat": 9.9252, "lon": 78.1198, "bbox": [77.70, 9.60, 78.50, 10.25]},
    "Ramanathapuram": {"lat": 9.3639, "lon": 78.8395, "bbox": [78.25, 9.10, 79.35, 9.85]},
    "Sivagangai": {"lat": 9.8433, "lon": 78.4809, "bbox": [78.20, 9.50, 79.05, 10.30]},
    "The Nilgiris": {"lat": 11.4916, "lon": 76.7337, "bbox": [76.40, 11.15, 77.05, 11.75]},
    "Theni": {"lat": 10.0104, "lon": 77.4768, "bbox": [77.15, 9.60, 77.75, 10.25]},
    "Thoothukudi": {"lat": 8.7642, "lon": 78.1348, "bbox": [77.75, 8.40, 78.45, 9.25]},
    "Tirunelveli": {"lat": 8.7139, "lon": 77.7567, "bbox": [77.20, 8.20, 78.10, 9.35]},
    "Virudhunagar": {"lat": 9.5680, "lon": 77.9624, "bbox": [77.40, 9.20, 78.30, 9.85]}
}

# Expected valid files list
expected_filenames = set()
for d in districts:
    for y in years:
        for s in seasons:
            for b in bands:
                fn = f"{d.replace(' ', '_')}_{y}_{s}_{b}.tif"
                expected_filenames.add(fn)

print(f"Total expected valid files: {len(expected_filenames)}")

# Scan directory for all files
all_files = os.listdir(img_dir)
extra_files = []

for f in all_files:
    if f.startswith("Copy of ") or (f.endswith(".tif") and f not in expected_filenames):
        extra_files.append({
            'Filename': f,
            'Status': 'Ignored' if f.startswith("Copy of ") else 'Extra'
        })

extra_df = pd.DataFrame(extra_files)
extra_path = os.path.join(res_dir, "extra_spatial_files.csv")
extra_df.to_csv(extra_path, index=False)
print(f"Logged {len(extra_files)} extra/duplicate files to {extra_path}")

# %% [markdown]
# ## 2. Scan and Verify Missing Expected Files
# We verify if all expected TIFF files are present. If none are missing, we write a single row indicating completion.

# %%
missing_files = []
for d in districts:
    for y in years:
        for s in seasons:
            for b in bands:
                fn = f"{d.replace(' ', '_')}_{y}_{s}_{b}.tif"
                path = os.path.join(img_dir, fn)
                if not os.path.exists(path):
                    missing_files.append({
                        'District': d,
                        'Year': y,
                        'Season': s,
                        'Band': b,
                        'Filename': fn,
                        'Status': 'Missing'
                    })

missing_path = os.path.join(res_dir, "missing_spatial_files.csv")
if len(missing_files) == 0:
    missing_df = pd.DataFrame([{
        'District': 'ALL',
        'Year': 'ALL',
        'Season': 'ALL',
        'Band': 'ALL',
        'Filename': 'NONE',
        'Status': 'Complete'
    }])
else:
    missing_df = pd.DataFrame(missing_files)

missing_df.to_csv(missing_path, index=False)
print(f"Verification done: {len(missing_files)} missing expected files. Saved report to {missing_path}")

# %% [markdown]
# ## 3. Process TIFF Files and Extract Spatial Stats
# We read expected files, compute spatial statistics, and stack the resized 64x64 patches into a 3D grid.

# %%
features_records = []
X_image_list = []
metadata_list = []

pbar = tqdm(total=len(districts) * len(years) * len(seasons), desc="Processing District-Year-Seasons")

for d in districts:
    for y in years:
        for s in seasons:
            # One record per combo
            record = {
                'District': d,
                'Year': y,
                'Season': s
            }
            
            channels_data = []
            
            for b in bands:
                fn = f"{d.replace(' ', '_')}_{y}_{s}_{b}.tif"
                path = os.path.join(img_dir, fn)
                
                if os.path.exists(path) and not fn.startswith("Copy of "):
                    # Read using tifffile
                    arr = tifffile.imread(path)
                    
                    # Calculate spatial stats excluding NaNs
                    valid_mask = ~np.isnan(arr)
                    valid_data = arr[valid_mask]
                    
                    if len(valid_data) > 0:
                        mean_val = np.mean(valid_data)
                        std_val = np.std(valid_data)
                        min_val = np.min(valid_data)
                        max_val = np.max(valid_data)
                        median_val = np.median(valid_data)
                        p25_val = np.percentile(valid_data, 25)
                        p75_val = np.percentile(valid_data, 75)
                    else:
                        mean_val = std_val = min_val = max_val = median_val = p25_val = p75_val = 0.0
                        
                    # Resize to 64x64 using bilinear interpolation
                    fill_val = mean_val if len(valid_data) > 0 else 0.0
                    img_filled = np.nan_to_num(arr, nan=fill_val)
                    
                    img_pil = Image.fromarray(img_filled.astype(np.float32))
                    img_resized = img_pil.resize((64, 64), Image.Resampling.BILINEAR)
                    arr_resized = np.array(img_resized)
                else:
                    mean_val = std_val = min_val = max_val = median_val = p25_val = p75_val = 0.0
                    arr_resized = np.zeros((64, 64), dtype=np.float32)
                    
                record[f"{b}_mean"] = mean_val
                record[f"{b}_std"] = std_val
                record[f"{b}_min"] = min_val
                record[f"{b}_max"] = max_val
                record[f"{b}_median"] = median_val
                record[f"{b}_p25"] = p25_val
                record[f"{b}_p75"] = p75_val
                
                channels_data.append(arr_resized)
                
            grid_3d = np.stack(channels_data, axis=-1)
            X_image_list.append(grid_3d)
            
            features_records.append(record)
            metadata_list.append({
                'District': d,
                'Year': y,
                'Season': s
            })
            
            pbar.update(1)
            
pbar.close()

# %% [markdown]
# ## 4. Save Final Features and Tensors

# %%
# Save spatial_features.csv
features_df = pd.DataFrame(features_records)
features_path = os.path.join(res_dir, "spatial_features.csv")
features_df.to_csv(features_path, index=False)
print(f"Saved spatial features of shape {features_df.shape} to {features_path}")

# Save image tensor as .npy file
X_image_row_level = np.array(X_image_list)
tensor_path = os.path.join(res_dir, "image_tensor_row_level.npy")
np.save(tensor_path, X_image_row_level)
print(f"Saved image tensor row level of shape {X_image_row_level.shape} to {tensor_path}")

# Save image tensor metadata
metadata_df = pd.DataFrame(metadata_list)
metadata_path = os.path.join(res_dir, "image_tensor_metadata.csv")
metadata_df.to_csv(metadata_path, index=False)
print(f"Saved metadata to {metadata_path}")
