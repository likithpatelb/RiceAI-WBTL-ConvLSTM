# %% [markdown]
# # Module 3: Creating Integrated Spatial-Agricultural Dataset
# This notebook merges the raw crop yield dataset with the spatial image features extracted in Module 2.

# %%
import os
import pandas as pd

# Path resolution
if os.path.basename(os.getcwd()) == "notebooks":
    res_dir = "../results"
    data_dir = "../datasets"
else:
    res_dir = "results"
    data_dir = "datasets"

# %% [markdown]
# ## 1. Load Agricultural and Spatial Datasets

# %%
agri_path = os.path.join(data_dir, "TamilNadu_Agri_Dataset_2006_2016.xlsx")
spatial_features_path = os.path.join(res_dir, "spatial_features.csv")

agri = pd.read_excel(agri_path)
spatial = pd.read_csv(spatial_features_path)

# Clean column names
agri.columns = agri.columns.str.strip()
spatial.columns = spatial.columns.str.strip()

print(f"Agricultural dataset shape: {agri.shape}")
print(f"Spatial features shape: {spatial.shape}")

# %% [markdown]
# ## 2. Merge Datasets on District, Year, and Season
# We perform an inner merge to combine the two datasets. We expect exactly 330 rows (10 districts × 11 years × 3 seasons).

# %%
merged = pd.merge(agri, spatial, on=['District', 'Year', 'Season'], how='inner')
print(f"Merged dataset shape: {merged.shape} (Expected: 330 rows)")

# Identify columns added from satellite features
original_cols = set(agri.columns)
added_cols = [col for col in merged.columns if col not in original_cols]
print(f"Number of columns added from satellite features: {len(added_cols)}")
print(f"Satellite columns added:\n{added_cols}")

# %% [markdown]
# ## 3. Save the Merged Spatial-Agricultural Dataset

# %%
os.makedirs(res_dir, exist_ok=True)
output_path = os.path.join(res_dir, "spatial_integrated_dataset.csv")
merged.to_csv(output_path, index=False)
print(f"Successfully saved merged dataset to {output_path}")
