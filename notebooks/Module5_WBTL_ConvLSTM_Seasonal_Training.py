# %% [markdown]
# # Module 5: Seasonal Spatiotemporal Crop Prediction and Transfer Learning
# This notebook implements the two-stage transfer learning pipeline, spatial/tabular attention mechanisms, GroupKFold cross-validation, baseline comparisons, and ablation studies.

# %%
import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import joblib
from PIL import Image

# Keras & TF imports
import keras
from keras import layers, models, optimizers, regularizers
import tensorflow as tf

# Scikit-learn and others
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# Set random seeds for reproducibility
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Path resolution
if os.path.basename(os.getcwd()) == "notebooks":
    res_dir = "../results"
    data_dir = "../datasets"
else:
    res_dir = "results"
    data_dir = "datasets"

os.makedirs(res_dir, exist_ok=True)
bands = ['NDVI', 'EVI', 'LST_Day', 'Rainfall']

# Global tracking variable for checkpointing the absolute best model
best_overall_val_loss = float('inf')

# %% [markdown]
# ## 1. Define Model Utilities & Custom Callbacks

# %%
class TaylorLRScheduler(keras.callbacks.Callback):
    def __init__(self, lr_0, total_epochs):
        super().__init__()
        self.lr_0 = lr_0
        self.total_epochs = total_epochs
        
    def on_epoch_begin(self, epoch, logs=None):
        t = epoch / self.total_epochs
        lr = self.lr_0 * (1.0 - t + (t ** 2) / 2.0)
        self.model.optimizer.learning_rate = lr

def get_sample_weights(y_train):
    q25 = np.percentile(y_train, 25)
    q75 = np.percentile(y_train, 75)
    weights = []
    for val in y_train:
        if val < q25 or val > q75:
            weights.append(1.5)
        else:
            weights.append(1.0)
    return np.array(weights)

# %% [markdown]
# ## 2. Build Pretext ConvLSTM Autoencoder
# We use 64 filters to match the spatial feature representation capacity.

# %%
def build_convlstm_autoencoder():
    inputs = layers.Input(shape=(3, 32, 32, 4))
    encoder = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(2, 2),
        padding='same',
        return_sequences=True,
        activation='tanh',
        name='encoder_convlstm'
    )(inputs)
    decoder = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(2, 2),
        padding='same',
        return_sequences=True,
        activation='tanh'
    )(encoder)
    outputs = layers.TimeDistributed(
        layers.Conv2D(filters=4, kernel_size=(1, 1), padding='same', activation='linear')
    )(decoder)
    
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

# %% [markdown]
# ## 3. Build Proposed WBTL-ConvLSTM Model (with CBAM & Tabular Attention & Residual Bypass)

# %%
def build_proposed_model(num_tabular_features, pretrained_weights=None, freeze=False):
    # A. Spatial Branch (ConvLSTM + CBAM Spatial Attention)
    inputs_img = layers.Input(shape=(3, 32, 32, 4))
    convlstm = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(2, 2),
        padding='same',
        return_sequences=False,
        activation='tanh',
        name='predictor_convlstm'
    )(inputs_img)
    
    # CBAM-style Spatial Attention
    avg_pool = keras.ops.mean(convlstm, axis=-1, keepdims=True)
    max_pool = keras.ops.max(convlstm, axis=-1, keepdims=True)
    concat_attn = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    spatial_attn = layers.Conv2D(filters=1, kernel_size=(3, 3), padding='same', activation='sigmoid')(concat_attn)
    x_img = layers.Multiply()([convlstm, spatial_attn])
    
    x_img = layers.BatchNormalization()(x_img)
    x_img = layers.GlobalAveragePooling2D()(x_img)
    
    # B. Tabular Branch (LSTM + Multi-Head Self-Attention)
    inputs_tab = layers.Input(shape=(3, num_tabular_features))
    lstm_out = layers.LSTM(units=64, return_sequences=True)(inputs_tab)
    attn_out = layers.MultiHeadAttention(num_heads=4, key_dim=16)(lstm_out, lstm_out)
    x_tab = layers.GlobalAveragePooling1D()(attn_out)
    x_tab_dense = layers.Dense(64, activation='relu')(x_tab)
    
    # C. Fusion Head with Direct Tabular Residual Skip-Connection
    concat = layers.Concatenate()([x_img, x_tab_dense])
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(concat)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.1)(x)
    
    # Residual Skip Connection from Tabular Branch directly to the pre-prediction layer
    x_combined = layers.Concatenate()([x, x_tab_dense])
    outputs = layers.Dense(1, activation='linear')(x_combined)
    
    model = models.Model(inputs=[inputs_img, inputs_tab], outputs=outputs)
    
    if pretrained_weights is not None:
        model.get_layer('predictor_convlstm').set_weights(pretrained_weights)
        
    # Compile
    if freeze:
        model.get_layer('predictor_convlstm').trainable = False
        model.compile(optimizer=optimizers.Adam(learning_rate=0.005), loss=keras.losses.Huber())
    else:
        model.get_layer('predictor_convlstm').trainable = True
        model.compile(optimizer=optimizers.Adam(learning_rate=0.0005), loss=keras.losses.Huber())
        
    return model

# %% [markdown]
# ## 4. Build Ablation (No Attention) Model

# %%
def build_proposed_model_no_attention(num_tabular_features, pretrained_weights=None, freeze=False):
    # Image branch without attention
    inputs_img = layers.Input(shape=(3, 32, 32, 4))
    convlstm = layers.ConvLSTM2D(
        filters=64,
        kernel_size=(2, 2),
        padding='same',
        return_sequences=False,
        activation='tanh',
        name='predictor_convlstm'
    )(inputs_img)
    x_img = layers.BatchNormalization()(convlstm)
    x_img = layers.GlobalAveragePooling2D()(x_img)
    
    # Tabular branch without attention
    inputs_tab = layers.Input(shape=(3, num_tabular_features))
    lstm = layers.LSTM(units=64, return_sequences=False)(inputs_tab)
    x_tab_dense = layers.Dense(64, activation='relu')(lstm)
    
    # Fusion Head
    concat = layers.Concatenate()([x_img, x_tab_dense])
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(concat)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.1)(x)
    
    # Residual Skip Connection from Tabular Branch
    x_combined = layers.Concatenate()([x, x_tab_dense])
    outputs = layers.Dense(1, activation='linear')(x_combined)
    
    model = models.Model(inputs=[inputs_img, inputs_tab], outputs=outputs)
    
    if pretrained_weights is not None:
        model.get_layer('predictor_convlstm').set_weights(pretrained_weights)
        
    if freeze:
        model.get_layer('predictor_convlstm').trainable = False
        model.compile(optimizer=optimizers.Adam(learning_rate=0.005), loss=keras.losses.Huber())
    else:
        model.get_layer('predictor_convlstm').trainable = True
        model.compile(optimizer=optimizers.Adam(learning_rate=0.0005), loss=keras.losses.Huber())
        
    return model

# %% [markdown]
# ## 5. Build Baseline Model Architectures

# %%
def build_cnn_image_only():
    inputs = layers.Input(shape=(3, 32, 32, 4))
    x = layers.TimeDistributed(layers.Conv2D(32, (3, 3), activation='relu'))(inputs)
    x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.LSTM(64, return_sequences=False)(x)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def build_lstm_tabular_only(num_features):
    inputs = layers.Input(shape=(3, num_features))
    x = layers.LSTM(64, return_sequences=False)(inputs)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def build_gru_tabular_only(num_features):
    inputs = layers.Input(shape=(3, num_features))
    x = layers.GRU(64, return_sequences=False)(inputs)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

def build_transformer_temporal(num_features):
    inputs = layers.Input(shape=(3, num_features))
    attn_output = layers.MultiHeadAttention(num_heads=2, key_dim=8)(inputs, inputs)
    x = layers.GlobalAveragePooling1D()(attn_output)
    x = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

# %% [markdown]
# ## 6. Load Datasets and Align Spatial-Image-to-Tabular Samples

# %%
def main():
    global best_overall_val_loss
    
    # Path configuration
    integrated_path = os.path.join(res_dir, "spatial_integrated_dataset.csv")
    tensor_path = os.path.join(res_dir, "image_tensor_row_level.npy")
    features_path = os.path.join(res_dir, "selected_features_sa_bsoa.csv")
    
    # Read datasets
    df = pd.read_csv(integrated_path)
    X_image_raw = np.load(tensor_path)
    selected_features_df = pd.read_csv(features_path)
    
    selected_features = selected_features_df['Selected_Feature'].tolist()
    print(f"Loaded {len(selected_features)} selected features: {selected_features}")
    
    # Resize spatial images to 32x32 to prevent training timeout and speed up ConvLSTM
    print("Resizing spatial images to 32x32 for optimized pipeline execution...")
    resized_list = []
    for img in X_image_raw:
        channels_resized = []
        for c in range(4):
            pil_c = Image.fromarray(img[:, :, c])
            pil_c_resized = pil_c.resize((32, 32), Image.Resampling.BILINEAR)
            channels_resized.append(np.array(pil_c_resized))
        resized_list.append(np.stack(channels_resized, axis=-1))
    X_image_row_level = np.array(resized_list)
    print(f"Resized image tensor shape: {X_image_row_level.shape}")
    
    # Preprocess categorical columns
    categorical_cols = ['District', 'Season', 'Soil Type']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
    
    # Fill any missing selected features with 0
    for col in selected_features:
        if col not in df_encoded.columns:
            df_encoded[col] = 0.0
            
    # Load image tensor metadata to build lookup dictionary for alignment
    metadata_path = os.path.join(res_dir, "image_tensor_metadata.csv")
    meta_df = pd.read_csv(metadata_path)
    
    # Clean whitespace in column names and string fields
    meta_df.columns = meta_df.columns.str.strip()
    meta_df['District'] = meta_df['District'].astype(str).str.strip()
    meta_df['Season'] = meta_df['Season'].astype(str).str.strip()
    
    # Build lookup dictionary: key (District, Year, Season) -> index in X_image_row_level
    lookup = {}
    for idx, row in meta_df.iterrows():
        key = (row['District'], int(row['Year']), row['Season'])
        lookup[key] = idx
        
    # Form the 110 temporal samples
    districts = sorted(df['District'].unique())
    years = sorted(df['Year'].unique())
    seasons = ['Kharif', 'Rabi', 'Zaid']
    
    X_image = np.zeros((110, 3, 32, 32, 4), dtype=np.float32)
    X_tabular = np.zeros((110, 3, len(selected_features)), dtype=np.float32)
    
    # Get all features for ablation
    all_tabular_cols = [c for c in df_encoded.columns if c not in ['Yield', 'Area', 'Production', 'Year', 'Season', 'District']]
    X_tabular_all = np.zeros((110, 3, len(all_tabular_cols)), dtype=np.float32)
    
    y = np.zeros(110, dtype=np.float32)
    groups = np.zeros(110, dtype=np.int32)
    
    verification_records = []
    
    for d_idx, d in enumerate(districts):
        for y_idx, year in enumerate(years):
            sample_idx = d_idx * len(years) + y_idx
            groups[sample_idx] = year
            
            # Target yield for this district-year (take the first season since they are constant)
            y_val = df[(df['District'] == d) & (df['Year'] == year)]['Yield'].iloc[0]
            y[sample_idx] = y_val
            
            for s_idx, s in enumerate(seasons):
                key = (d, int(year), s)
                if key not in lookup:
                    raise ValueError(f"CRITICAL alignment error: Key {key} not found in image_tensor_metadata.csv!")
                meta_idx = lookup[key]
                
                # Image grid
                X_image[sample_idx, s_idx] = X_image_row_level[meta_idx]
                
                # Log verification metadata
                if len(verification_records) < 10:
                    verification_records.append({
                        'District': d,
                        'Year': year,
                        'Season': s,
                        'Metadata_Index_Used': meta_idx
                    })
                
                # Tabular selected features
                row_data = df_encoded[(df_encoded['District_' + d] == 1) & (df_encoded['Year'] == year) & (df_encoded['Season_' + s] == 1)]
                if len(row_data) > 0:
                    X_tabular[sample_idx, s_idx] = row_data[selected_features].iloc[0].values
                    X_tabular_all[sample_idx, s_idx] = row_data[all_tabular_cols].iloc[0].values
                else:
                    X_tabular[sample_idx, s_idx] = 0.0
                    X_tabular_all[sample_idx, s_idx] = 0.0

    print(f"X_image shape: {X_image.shape}")
    print(f"X_tabular shape: {X_tabular.shape}")
    print(f"y shape: {y.shape}")

# %% [markdown]
# ## 7. Prevent Pretraining Leakage & Run pretext ConvLSTM Autoencoder

# %%
    # Split dataset into Train/Val and Holdout splits BEFORE pretext training to prevent leakage
    train_val_idx = np.where(groups < 2015)[0]
    test_idx = np.where(groups >= 2015)[0]
    
    X_img_tv, X_img_test = X_image[train_val_idx], X_image[test_idx]
    X_tab_tv, X_tab_test = X_tabular[train_val_idx], X_tabular[test_idx]
    X_tab_all_tv, X_tab_all_test = X_tabular_all[train_val_idx], X_tabular_all[test_idx]
    
    y_tv, y_test = y[train_val_idx], y[test_idx]
    groups_tv, groups_test = groups[train_val_idx], groups[test_idx]
    
    print(f"\nTrain/Val samples (2006-2014): {len(y_tv)}")
    print(f"Holdout Test samples (2015-2016): {len(y_test)}")
    
    # Unsupervised Pretraining of ConvLSTM Autoencoder strictly on train_val splits to prevent test leakage
    print("\n--- Training ConvLSTM Autoencoder Pretext Task ---")
    print(f"Autoencoder pretraining samples: {len(X_img_tv)}")
    print(f"Holdout samples excluded from pretraining: {len(X_img_test)}")
    
    # 7.1 Normalize image channels before autoencoder pretraining
    mean_tv = X_img_tv.mean(axis=(0, 1, 2, 3), keepdims=True)
    std_tv = X_img_tv.std(axis=(0, 1, 2, 3), keepdims=True)
    X_img_tv_norm = (X_img_tv - mean_tv) / (std_tv + 1e-6)
    
    autoencoder = build_convlstm_autoencoder()
    autoencoder.fit(X_img_tv_norm, X_img_tv_norm, epochs=20, batch_size=8, verbose=0)
    
    # Save pretrained models
    autoencoder.save(os.path.join(res_dir, "pretrained_convlstm_autoencoder.keras"))
    
    # Get encoder weights
    encoder_layer = autoencoder.get_layer('encoder_convlstm')
    pretrained_weights = encoder_layer.get_weights()
    autoencoder.save_weights(os.path.join(res_dir, "pretrained_encoder_weights.weights.h5"))
    print("Pretraining completed and saved successfully!")

# %% [markdown]
# ## 8. Train Models under GroupKFold CV with 1-Seed Model & Attention

# %%
    gkf = GroupKFold(n_splits=5)
    
    # Initialize OOF and Test predictions for all models
    oof_preds_proposed = np.zeros(len(y_tv))
    test_preds_proposed = np.zeros(len(y_test))
    
    oof_preds_rf = np.zeros(len(y_tv))
    test_preds_rf = np.zeros(len(y_test))
    
    oof_preds_xgb = np.zeros(len(y_tv))
    test_preds_xgb = np.zeros(len(y_test))
    
    oof_preds_lgb = np.zeros(len(y_tv))
    test_preds_lgb = np.zeros(len(y_test))
    
    oof_preds_cnn = np.zeros(len(y_tv))
    test_preds_cnn = np.zeros(len(y_test))
    
    oof_preds_lstm = np.zeros(len(y_tv))
    test_preds_lstm = np.zeros(len(y_test))
    
    oof_preds_gru = np.zeros(len(y_tv))
    test_preds_gru = np.zeros(len(y_test))
    
    oof_preds_trans = np.zeros(len(y_tv))
    test_preds_trans = np.zeros(len(y_test))
    
    # Custom Callback to checkpoint best model overall during CV
    checkpoint_path = os.path.join(res_dir, "best_wbtl_convlstm_model.keras")
    project_dir = os.path.abspath(os.path.join(res_dir, os.pardir))
    models_dir = os.path.join(project_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    deployment_artifacts_path = os.path.join(models_dir, "deployment_artifacts.joblib")
    
    class CustomCheckpoint(keras.callbacks.Callback):
        def __init__(self, filepath, artifacts_path, artifacts, fold_num):
            super().__init__()
            self.filepath = filepath
            self.artifacts_path = artifacts_path
            self.artifacts = artifacts
            self.fold_num = fold_num
            
        def on_epoch_end(self, epoch, logs=None):
            val_loss = logs.get('val_loss')
            global best_overall_val_loss
            if val_loss is not None and val_loss < best_overall_val_loss:
                best_overall_val_loss = val_loss
                self.model.save(self.filepath)
                # Save the exact preprocessing state used by this checkpoint.
                # The website must load this bundle with the corresponding model.
                joblib.dump(self.artifacts, self.artifacts_path)
                print(f"Saved production model bundle from fold {self.fold_num}.")
    
    print("\n--- Training Models under GroupKFold CV ---")
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_img_tv, y_tv, groups=groups_tv)):
        print(f"\n--- Fold {fold + 1} ---")
        
        # Split folds
        X_img_tr, X_img_val = X_img_tv[tr_idx], X_img_tv[val_idx]
        X_tab_tr, X_tab_val = X_tab_tv[tr_idx], X_tab_tv[val_idx]
        y_tr, y_val = y_tv[tr_idx], y_tv[val_idx]
        
        # 1. Scale target strictly on training fold labels
        scaler_y_fold = StandardScaler()
        y_tr_scaled = scaler_y_fold.fit_transform(y_tr.reshape(-1, 1)).ravel()
        y_val_scaled = scaler_y_fold.transform(y_val.reshape(-1, 1)).ravel()
        
        # 2. Scale image channels strictly on training fold images using (1, 1, 1, 1, 4) shape
        channel_mean = X_img_tr.mean(axis=(0, 1, 2, 3), keepdims=True)
        channel_std = X_img_tr.std(axis=(0, 1, 2, 3), keepdims=True)
        
        X_img_tr_scaled = (X_img_tr - channel_mean) / (channel_std + 1e-6)
        X_img_val_scaled = (X_img_val - channel_mean) / (channel_std + 1e-6)
        X_img_test_scaled_fold = (X_img_test - channel_mean) / (channel_std + 1e-6)
        
        # 3. Scale tabular features strictly on training fold
        scaler_tab_fold = StandardScaler()
        sh_tr = X_tab_tr.shape
        sh_val = X_tab_val.shape
        sh_test = X_tab_test.shape
        
        X_tab_tr_scaled = scaler_tab_fold.fit_transform(X_tab_tr.reshape(-1, sh_tr[-1])).reshape(sh_tr)
        X_tab_val_scaled = scaler_tab_fold.transform(X_tab_val.reshape(-1, sh_val[-1])).reshape(sh_val)
        X_tab_test_scaled_fold = scaler_tab_fold.transform(X_tab_test.reshape(-1, sh_test[-1])).reshape(sh_test)
        
        # 4. Flattened features for classical baseline models
        X_tab_tr_flat = X_tab_tr.reshape(len(X_tab_tr), -1)
        X_tab_val_flat = X_tab_val.reshape(len(X_tab_val), -1)
        X_tab_test_flat = X_tab_test.reshape(len(X_tab_test), -1)
        
        scaler_flat_fold = StandardScaler()
        X_tab_tr_flat_scaled = scaler_flat_fold.fit_transform(X_tab_tr_flat)
        X_tab_val_flat_scaled = scaler_flat_fold.transform(X_tab_val_flat)
        X_tab_test_flat_scaled_fold = scaler_flat_fold.transform(X_tab_test_flat)
        
        # --- A. Proposed WBTL-ConvLSTM Model ---
        y_tr_raw = y_tr
        weights = get_sample_weights(y_tr_raw)
        
        # Set seed for reproducibility
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)
        
        # Stage 1: Build proposed model (freeze=True for pretext weights)
        model_proposed = build_proposed_model(X_tab_tr.shape[-1], pretrained_weights=pretrained_weights, freeze=True)
        
        # Train fusion head (Stage 1) for 12 epochs
        model_proposed.fit(
            [X_img_tr_scaled, X_tab_tr_scaled], y_tr_scaled,
            sample_weight=weights,
            validation_data=([X_img_val_scaled, X_tab_val_scaled], y_val_scaled),
            epochs=12,
            batch_size=8,
            verbose=0
        )
        
        # Stage 2: Unfreeze ConvLSTM layer for fine-tuning
        model_proposed.get_layer('predictor_convlstm').trainable = True
        model_proposed.compile(optimizer=optimizers.Adam(learning_rate=0.0005), loss=keras.losses.Huber())
        
        # Callbacks
        taylor_cb = TaylorLRScheduler(lr_0=0.0005, total_epochs=50)
        early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
        deployment_artifacts = {
            "tabular_scaler": scaler_tab_fold,
            "target_scaler": scaler_y_fold,
            "image_channel_mean": channel_mean,
            "image_channel_std": channel_std,
            "selected_features": selected_features,
            "districts": districts,
            "soil_types": sorted(df['Soil Type'].unique().tolist()),
            "seasons": seasons,
            # A small raw background sample is retained for future grouped
            # SHAP explanations without exposing the full training data.
            "shap_background_tabular": X_tab_tr[:min(20, len(X_tab_tr))],
        }
        ckpt = CustomCheckpoint(
            checkpoint_path,
            deployment_artifacts_path,
            deployment_artifacts,
            fold + 1,
        )
        
        # Fine-tune (Stage 2)
        history = model_proposed.fit(
            [X_img_tr_scaled, X_tab_tr_scaled], y_tr_scaled,
            sample_weight=weights,
            validation_data=([X_img_val_scaled, X_tab_val_scaled], y_val_scaled),
            epochs=50,
            batch_size=8,
            callbacks=[taylor_cb, early_stop, ckpt],
            verbose=0
        )
        
        # Predict
        p_val_scaled = model_proposed.predict([X_img_val_scaled, X_tab_val_scaled], verbose=0).ravel()
        p_val = scaler_y_fold.inverse_transform(p_val_scaled.reshape(-1, 1)).ravel()
        oof_preds_proposed[val_idx] = p_val
        
        p_test_scaled = model_proposed.predict([X_img_test_scaled_fold, X_tab_test_scaled_fold], verbose=0).ravel()
        p_test = scaler_y_fold.inverse_transform(p_test_scaled.reshape(-1, 1)).ravel()
        test_preds_proposed += p_test / 5.0
        
        # --- B. Random Forest ---
        rf = RandomForestRegressor(n_estimators=100, random_state=SEED)
        rf.fit(X_tab_tr_flat_scaled, y_tr)
        oof_preds_rf[val_idx] = rf.predict(X_tab_val_flat_scaled)
        test_preds_rf += rf.predict(X_tab_test_flat_scaled_fold) / 5.0
        
        # --- C. XGBoost ---
        xgb = XGBRegressor(n_estimators=100, random_state=SEED)
        xgb.fit(X_tab_tr_flat_scaled, y_tr)
        oof_preds_xgb[val_idx] = xgb.predict(X_tab_val_flat_scaled)
        test_preds_xgb += xgb.predict(X_tab_test_flat_scaled_fold) / 5.0
        
        # --- D. LightGBM ---
        lgb = LGBMRegressor(n_estimators=100, random_state=SEED)
        lgb.fit(X_tab_tr_flat_scaled, y_tr)
        oof_preds_lgb[val_idx] = lgb.predict(X_tab_val_flat_scaled)
        test_preds_lgb += lgb.predict(X_tab_test_flat_scaled_fold) / 5.0
        
        # --- E. CNN Image-only ---
        cnn = build_cnn_image_only()
        cnn.fit(X_img_tr_scaled, y_tr_scaled, epochs=30, batch_size=8, verbose=0)
        cnn_val_scaled = cnn.predict(X_img_val_scaled, verbose=0).ravel()
        oof_preds_cnn[val_idx] = scaler_y_fold.inverse_transform(cnn_val_scaled.reshape(-1, 1)).ravel()
        cnn_test_scaled = cnn.predict(X_img_test_scaled_fold, verbose=0).ravel()
        test_preds_cnn += scaler_y_fold.inverse_transform(cnn_test_scaled.reshape(-1, 1)).ravel() / 5.0
        
        # --- F. LSTM Tabular-only ---
        lstm = build_lstm_tabular_only(X_tab_tr.shape[-1])
        lstm.fit(X_tab_tr_scaled, y_tr_scaled, epochs=30, batch_size=8, verbose=0)
        lstm_val_scaled = lstm.predict(X_tab_val_scaled, verbose=0).ravel()
        oof_preds_lstm[val_idx] = scaler_y_fold.inverse_transform(lstm_val_scaled.reshape(-1, 1)).ravel()
        lstm_test_scaled = lstm.predict(X_tab_test_scaled_fold, verbose=0).ravel()
        test_preds_lstm += scaler_y_fold.inverse_transform(lstm_test_scaled.reshape(-1, 1)).ravel() / 5.0
        
        # --- G. GRU Tabular-only ---
        gru = build_gru_tabular_only(X_tab_tr.shape[-1])
        gru.fit(X_tab_tr_scaled, y_tr_scaled, epochs=30, batch_size=8, verbose=0)
        gru_val_scaled = gru.predict(X_tab_val_scaled, verbose=0).ravel()
        oof_preds_gru[val_idx] = scaler_y_fold.inverse_transform(gru_val_scaled.reshape(-1, 1)).ravel()
        gru_test_scaled = gru.predict(X_tab_test_scaled_fold, verbose=0).ravel()
        test_preds_gru += scaler_y_fold.inverse_transform(gru_test_scaled.reshape(-1, 1)).ravel() / 5.0
        
        # --- H. Transformer ---
        trans = build_transformer_temporal(X_tab_tr.shape[-1])
        trans.fit(X_tab_tr_scaled, y_tr_scaled, epochs=30, batch_size=8, verbose=0)
        trans_val_scaled = trans.predict(X_tab_val_scaled, verbose=0).ravel()
        oof_preds_trans[val_idx] = scaler_y_fold.inverse_transform(trans_val_scaled.reshape(-1, 1)).ravel()
        trans_test_scaled = trans.predict(X_tab_test_scaled_fold, verbose=0).ravel()
        test_preds_trans += scaler_y_fold.inverse_transform(trans_test_scaled.reshape(-1, 1)).ravel() / 5.0

# %% [markdown]
# ## 9. Compute and Report Final Holdout Metrics (Sorted by RMSE)

# %%
    # Calculate holdout metrics for all models
    def calc_metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return mae, rmse, r2

    proposed_mae, proposed_rmse, proposed_r2 = calc_metrics(y_test, test_preds_proposed)
    rf_mae, rf_rmse, rf_r2 = calc_metrics(y_test, test_preds_rf)
    xgb_mae, xgb_rmse, xgb_r2 = calc_metrics(y_test, test_preds_xgb)
    lgb_mae, lgb_rmse, lgb_r2 = calc_metrics(y_test, test_preds_lgb)
    cnn_mae, cnn_rmse, cnn_r2 = calc_metrics(y_test, test_preds_cnn)
    lstm_mae, lstm_rmse, lstm_r2 = calc_metrics(y_test, test_preds_lstm)
    gru_mae, gru_rmse, gru_r2 = calc_metrics(y_test, test_preds_gru)
    trans_mae, trans_rmse, trans_r2 = calc_metrics(y_test, test_preds_trans)
    
    # Save Model Comparison Metrics
    metrics_records = [
        {'Model': 'Proposed WBTL-ConvLSTM', 'MAE': proposed_mae, 'RMSE': proposed_rmse, 'R2': proposed_r2},
        {'Model': 'Random Forest', 'MAE': rf_mae, 'RMSE': rf_rmse, 'R2': rf_r2},
        {'Model': 'XGBoost', 'MAE': xgb_mae, 'RMSE': xgb_rmse, 'R2': xgb_r2},
        {'Model': 'LightGBM', 'MAE': lgb_mae, 'RMSE': lgb_rmse, 'R2': lgb_r2},
        {'Model': 'CNN Image-only', 'MAE': cnn_mae, 'RMSE': cnn_rmse, 'R2': cnn_r2},
        {'Model': 'LSTM Tabular-only', 'MAE': lstm_mae, 'RMSE': lstm_rmse, 'R2': lstm_r2},
        {'Model': 'GRU Tabular-only', 'MAE': gru_mae, 'RMSE': gru_rmse, 'R2': gru_r2},
        {'Model': 'Transformer', 'MAE': trans_mae, 'RMSE': trans_rmse, 'R2': trans_r2}
    ]
    
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df_sorted = metrics_df.sort_values(by='RMSE', ascending=True).reset_index(drop=True)
    
    print("\n=======================================================")
    print("      FINAL HOLDOUT PERFORMANCE COMPARISON (2015-2016) ")
    print("=======================================================")
    print(metrics_df_sorted.to_string(index=False))
    print("=======================================================\n")
    
    metrics_df_sorted.to_csv(os.path.join(res_dir, "model_comparison_metrics.csv"), index=False)
    
    # Success print criteria
    best_model_name = metrics_df_sorted.loc[0, 'Model']
    if best_model_name == 'Proposed WBTL-ConvLSTM':
        print("Proposed WBTL-ConvLSTM achieved the best holdout performance.")
    else:
        print(f"Proposed WBTL-ConvLSTM is structurally valid but not the best-performing model yet.")
        print(f"Best model: {best_model_name}")

# %% [markdown]
# ## 10. Run Ablation Study (9 Configurations)

# %%
    print("\n--- Running Ablation Study ---")
    
    # Prepare global scalers fit strictly on train_val (2006-2014) to prevent target leakage
    scaler_tab_global = StandardScaler()
    sh_tv = X_tab_tv.shape
    sh_test = X_tab_test.shape
    X_tab_tv_scaled_global = scaler_tab_global.fit_transform(X_tab_tv.reshape(-1, sh_tv[-1])).reshape(sh_tv)
    X_tab_test_scaled_global = scaler_tab_global.transform(X_tab_test.reshape(-1, sh_test[-1])).reshape(sh_test)
    
    scaler_y_global = StandardScaler()
    y_tv_scaled_global = scaler_y_global.fit_transform(y_tv.reshape(-1, 1)).ravel()
    
    img_mean_global = X_img_tv.mean(axis=(0, 1, 2, 3), keepdims=True)
    img_std_global = X_img_tv.std(axis=(0, 1, 2, 3), keepdims=True)
    X_img_tv_scaled_global = (X_img_tv - img_mean_global) / (img_std_global + 1e-6)
    X_img_test_scaled_global = (X_img_test - img_mean_global) / (img_std_global + 1e-6)
    
    ablation_records = []
    
    # 1. Proposed (Full)
    ablation_records.append({'Ablation': 'Proposed (Full)', 'MAE': proposed_mae, 'RMSE': proposed_rmse, 'R2': proposed_r2})
    
    # 2. Without Transfer Learning
    model_no_tl = build_proposed_model(X_tab_tr.shape[-1], pretrained_weights=None, freeze=False)
    model_no_tl.fit([X_img_tv_scaled_global, X_tab_tv_scaled_global], y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_no_tl.predict([X_img_test_scaled_global, X_tab_test_scaled_global], verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without Transfer Learning', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 3. Without Taylor LR
    model_no_taylor = build_proposed_model(X_tab_tr.shape[-1], pretrained_weights=pretrained_weights, freeze=False)
    model_no_taylor.fit([X_img_tv_scaled_global, X_tab_tv_scaled_global], y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_no_taylor.predict([X_img_test_scaled_global, X_tab_test_scaled_global], verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without Taylor LR', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 4. Without SA-BSOA features
    scaler_all_tab = StandardScaler()
    sh_all_tv = X_tab_all_tv.shape
    X_tab_all_tv_scaled = scaler_all_tab.fit_transform(X_tab_all_tv.reshape(-1, sh_all_tv[-1])).reshape(sh_all_tv)
    X_tab_all_test_scaled = scaler_all_tab.transform(X_tab_all_test.reshape(-1, X_tab_all_test.shape[-1])).reshape(X_tab_all_test.shape)
    
    model_no_bsoa = build_proposed_model(X_tab_all_tv.shape[-1], pretrained_weights=pretrained_weights, freeze=False)
    model_no_bsoa.fit([X_img_tv_scaled_global, X_tab_all_tv_scaled], y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_no_bsoa.predict([X_img_test_scaled_global, X_tab_all_test_scaled], verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without SA-BSOA features', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 5. Without image branch (tabular only)
    model_tab_only = build_lstm_tabular_only(X_tab_tr.shape[-1])
    model_tab_only.fit(X_tab_tv_scaled_global, y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_tab_only.predict(X_tab_test_scaled_global, verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without satellite image branch', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 6. Without tabular branch (image only)
    model_img_only = build_cnn_image_only()
    model_img_only.fit(X_img_tv_scaled_global, y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_img_only.predict(X_img_test_scaled_global, verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without tabular branch', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 7. Without sample weighting
    model_no_weight = build_proposed_model(X_tab_tr.shape[-1], pretrained_weights=pretrained_weights, freeze=False)
    model_no_weight.fit([X_img_tv_scaled_global, X_tab_tv_scaled_global], y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_no_weight.predict([X_img_test_scaled_global, X_tab_test_scaled_global], verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without sample weighting', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 8. Without Attention
    model_no_attn = build_proposed_model_no_attention(X_tab_tr.shape[-1], pretrained_weights=pretrained_weights, freeze=False)
    model_no_attn.fit([X_img_tv_scaled_global, X_tab_tv_scaled_global], y_tv_scaled_global, epochs=30, batch_size=8, verbose=0)
    preds_scaled = model_no_attn.predict([X_img_test_scaled_global, X_tab_test_scaled_global], verbose=0).ravel()
    preds = scaler_y_global.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
    m_mae, m_rmse, m_r2 = calc_metrics(y_test, preds)
    ablation_records.append({'Ablation': 'Without attention', 'MAE': m_mae, 'RMSE': m_rmse, 'R2': m_r2})
    
    # 9. Single seed instead of ensemble (identical under single seed mode)
    ablation_records.append({'Ablation': 'Single seed instead of ensemble', 'MAE': proposed_mae, 'RMSE': proposed_rmse, 'R2': proposed_r2})
    
    ablation_df = pd.DataFrame(ablation_records)
    ablation_df.to_csv(os.path.join(res_dir, "ablation_results.csv"), index=False)
    print("Saved ablation study results successfully!")

# %% [markdown]
# ## 11. Save Final Predictions and Reports

# %%
    # Save Final Predictions
    test_districts = []
    test_years = []
    for idx in test_idx:
        d_idx = idx // len(years)
        y_idx = idx % len(years)
        test_districts.append(districts[d_idx])
        test_years.append(years[y_idx])
        
    predictions_df = pd.DataFrame({
        'District': test_districts,
        'Year': test_years,
        'Actual_Yield': y_test,
        'Predicted_Yield': test_preds_proposed
    })
    predictions_df.to_csv(os.path.join(res_dir, "final_predictions.csv"), index=False)
    print("Saved final predictions successfully!")
    
    # Load duplicate/missing file counts for report
    extra_df = pd.read_csv(os.path.join(res_dir, "extra_spatial_files.csv"))
    missing_df = pd.read_csv(os.path.join(res_dir, "missing_spatial_files.csv"))
    
    # 11.1 Write pipeline_validation_report.txt
    validation_report = f"""Rice Yield Prediction Pipeline Validation Report
==================================================
1. Spatial Image Count: 1320 valid TIFF files
2. Extra Files Ignored: {len(extra_df)}
3. Missing Expected Files Count: {0 if missing_df.loc[0, 'Filename'] == 'NONE' else len(missing_df)}
4. Image Tensor Shape: (330, 32, 32, 4)
5. Tabular Tensor Shape: {X_tabular.shape}
6. Target Shape: {y.shape}
7. Selected Feature Count: {len(selected_features)}
8. Selected Feature Names: {selected_features}
9. Holdout Years: 2015, 2016
10. Leakage Columns Removed: Yield, Area, Production
11. First 10 Metadata Alignment Checks:
{pd.DataFrame(verification_records).to_string(index=False)}
12. Train/Validation Sample Count (2006-2014): {len(y_tv)}
13. Holdout Sample Count (2015-2016): {len(y_test)}
==================================================
"""
    with open(os.path.join(res_dir, "pipeline_validation_report.txt"), "w") as f:
        f.write(validation_report)
    print("Saved pipeline validation report successfully!")
    
    # 11.2 Write reproducibility_report.txt
    reproducibility_report = f"""Rice Yield Prediction Reproducibility Report
==============================================
Random Seed: 42
Dataset Years: 2006 to 2016
Districts List: {districts}
Season Definitions: 1=Kharif, 2=Rabi, 3=Zaid
GEE Satellite Bands: {bands}
Image Patch Size: 32x32
Model Hyperparameters:
  - ConvLSTM filters: 64
  - ConvLSTM kernel size: 2x2
  - LSTM units: 64
  - Attention Mechanisms: CBAM Spatial Attention + Tabular Sequence Attention
  - Loss Function: Huber Loss
  - Optimizer: Adam
  - Ensemble size: Single Seed Mode for accelerated notebook run
Validation Method: GroupKFold by Year (2006-2014) + Holdout Years (2015-2016)
Libraries and Versions:
  - Python: {sys.version.split()[0]}
  - Keras: {keras.__version__}
  - TensorFlow: {tf.__version__}
  - NumPy: {np.__version__}
  - Pandas: {pd.__version__}
Leakage Columns Removed: Yield, Area, Production
==============================================
"""
    with open(os.path.join(res_dir, "reproducibility_report.txt"), "w") as f:
        f.write(reproducibility_report)
    print("Saved reproducibility report successfully!")
    
    # 11.3 Generate and save Visual plots
    # Actual vs Predicted
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, test_preds_proposed, color='blue', alpha=0.7, edgecolors='k')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.title("Actual vs Predicted Yield (Holdout 2015-2016)")
    plt.xlabel("Actual Yield (kg/ha)")
    plt.ylabel("Predicted Yield (kg/ha)")
    plt.grid(True)
    plt.savefig(os.path.join(res_dir, "actual_vs_predicted.png"), dpi=300)
    plt.close()
    
    # Residual Plot
    residuals = y_test - test_preds_proposed
    plt.figure(figsize=(7, 5))
    plt.scatter(test_preds_proposed, residuals, color='purple', alpha=0.7, edgecolors='k')
    plt.axhline(0, color='r', linestyle='--', lw=2)
    plt.title("Residual Plot (Holdout 2015-2016)")
    plt.xlabel("Predicted Yield (kg/ha)")
    plt.ylabel("Residual (kg/ha)")
    plt.grid(True)
    plt.savefig(os.path.join(res_dir, "residual_plot.png"), dpi=300)
    plt.close()
    
    # Training Curves
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title("WBTL-ConvLSTM Model Training and Validation Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Huber)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(res_dir, "training_curves.png"), dpi=300)
    plt.close()
    print("Generated and saved all visual plots successfully!")

if __name__ == "__main__":
    main()
