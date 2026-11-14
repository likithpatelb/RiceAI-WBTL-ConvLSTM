"""Train an isolated V2 WBTL-ConvLSTM deployment model.

V1 paper assets are never read from or overwritten.  V2 re-runs SA-BSOA using
all non-leakage agricultural and satellite-statistic candidates, then exports a
model package whose metadata lets the web form build itself dynamically.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "v2"
MODELS = ROOT / "models" / "v2"
SEED = 42
SEASONS = ["Kharif", "Rabi", "Zaid"]
FIELD_CONFIG = {
    "Soil_PH": ("soil_ph", "Soil pH", "", 0, 14, 7.2),
    "Temperature": ("temperature", "Temperature", "°C", -10, 65, 28),
    "Rainfall": ("rainfall", "Field rainfall", "mm", 0, 5000, 650),
    "Humidity": ("humidity", "Humidity", "%", 0, 100, 78),
    "Wind_Speed": ("wind_speed", "Wind speed", "km/h", 0, 250, 10),
    "N": ("nitrogen", "Nitrogen (N)", "kg/ha", 0, 1000, 240),
    "P": ("phosphorus", "Phosphorus (P)", "kg/ha", 0, 1000, 18),
    "K": ("potassium", "Potassium (K)", "kg/ha", 0, 1000, 220),
    "Soil_Moisture": ("soil_moisture", "Soil moisture", "%", 0, 100, 32),
    "Fertilizer": ("fertilizer", "Fertilizer applied", "kg/ha", 0, 1000, 95),
    "Pesticide": ("pesticide", "Pesticide applied", "L/ha", 0, 1000, 2),
}


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def build_model(feature_count: int) -> keras.Model:
    image_input = layers.Input(shape=(3, 32, 32, 4), name="satellite_sequence")
    spatial = layers.ConvLSTM2D(64, (2, 2), padding="same", activation="tanh", name="predictor_convlstm")(image_input)
    average = keras.ops.mean(spatial, axis=-1, keepdims=True)
    maximum = keras.ops.max(spatial, axis=-1, keepdims=True)
    attention = layers.Conv2D(1, (3, 3), padding="same", activation="sigmoid")(layers.Concatenate(axis=-1)([average, maximum]))
    spatial = layers.GlobalAveragePooling2D()(layers.BatchNormalization()(layers.Multiply()([spatial, attention])))

    tabular_input = layers.Input(shape=(3, feature_count), name="tabular_sequence")
    temporal = layers.LSTM(64, return_sequences=True)(tabular_input)
    temporal = layers.MultiHeadAttention(num_heads=4, key_dim=16)(temporal, temporal)
    temporal = layers.Dense(64, activation="relu")(layers.GlobalAveragePooling1D()(temporal))

    fused = layers.Concatenate()([spatial, temporal])
    fused = layers.Dropout(.2)(layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(fused))
    fused = layers.Dropout(.1)(layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(fused))
    output = layers.Dense(1)(layers.Concatenate()([fused, temporal]))
    model = keras.Model([image_input, tabular_input], output, name="wbtl_convlstm_v2")
    model.compile(optimizer=keras.optimizers.Adam(5e-4), loss=keras.losses.Huber())
    return model


def select_features(frame: pd.DataFrame) -> list[str]:
    """Run the same SA-BSOA/Ridge grouped-CV objective used by Module 4."""
    fit = frame[frame["Year"] < 2015].reset_index(drop=True)
    # Agricultural fields remain candidates for SA-BSOA; full spatial rasters
    # are learned by the ConvLSTM branch, and EVI_max is retained as the
    # established satellite summary candidate from V1.
    candidate_columns = list(FIELD_CONFIG) + ["EVI_max", "District", "Season", "Soil Type"]
    encoded = pd.get_dummies(fit[candidate_columns], columns=["District", "Season", "Soil Type"], drop_first=False)
    names = encoded.columns.tolist()
    matrix, target, groups = encoded.astype(float).values, fit["Yield"].values, fit["Year"].values
    folds = GroupKFold(n_splits=5)

    def score(mask: np.ndarray) -> float:
        indices = np.flatnonzero(mask)
        if not len(indices):
            return 999.0
        rmses = []
        for train, validation in folds.split(matrix, target, groups):
            x_scaler, y_scaler = StandardScaler(), StandardScaler()
            x_train = x_scaler.fit_transform(matrix[train][:, indices])
            x_valid = x_scaler.transform(matrix[validation][:, indices])
            y_train = y_scaler.fit_transform(target[train, None]).ravel()
            y_valid = y_scaler.transform(target[validation, None]).ravel()
            model = Ridge(alpha=1.0).fit(x_train, y_train)
            rmses.append(np.sqrt(mean_squared_error(y_valid, model.predict(x_valid))))
        return .9 * float(np.mean(rmses)) + .1 * len(indices) / len(names)

    population, iterations = 20, 25
    candidates = np.random.randint(2, size=(population, len(names)))
    fitness = np.array([score(mask) for mask in candidates])
    best = candidates[np.argmin(fitness)].copy()
    best_score = float(np.min(fitness))
    history = [best_score]
    for step in range(1, iterations + 1):
        alpha = 2 * (1 - step / iterations)
        if np.std(fitness) / (np.mean(fitness) + 1e-6) < .05:
            alpha *= 2
        for candidate in candidates:
            for index in range(len(names)):
                if random.random() < .7:
                    candidate[index] = best[index]
                elif random.random() < alpha * .1:
                    candidate[index] = 1 - candidate[index]
            if not candidate.any():
                candidate[random.randrange(len(names))] = 1
        fitness = np.array([score(mask) for mask in candidates])
        current = candidates[np.argmin(fitness)]
        if float(np.min(fitness)) < best_score:
            best, best_score = current.copy(), float(np.min(fitness))
        history.append(best_score)
    pd.DataFrame({"iteration": range(len(history)), "best_fitness": history}).to_csv(OUTPUT / "sa_bsoa_convergence_v2.csv", index=False)
    return [name for name, chosen in zip(names, best) if chosen]


def image_sequences(frame: pd.DataFrame) -> tuple[np.ndarray, dict[tuple[str, int, str], np.ndarray]]:
    raw = np.load(RESULTS / "image_tensor_row_level.npy")
    metadata = pd.read_csv(RESULTS / "image_tensor_metadata.csv")
    lookup = {}
    for index, row in metadata.iterrows():
        channels = [np.asarray(Image.fromarray(raw[index, :, :, channel]).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) for channel in range(4)]
        lookup[(str(row["District"]).strip(), int(row["Year"]), str(row["Season"]).strip())] = np.stack(channels, axis=-1)
    return raw, lookup


def create_sequences(frame: pd.DataFrame, selected: list[str], lookup: dict[tuple[str, int, str], np.ndarray]):
    encoded = pd.get_dummies(frame, columns=["District", "Season", "Soil Type"], drop_first=False)
    for name in selected:
        if name not in encoded:
            encoded[name] = 0.0
    districts, years = sorted(frame["District"].unique()), sorted(frame["Year"].unique())
    images = np.zeros((len(districts) * len(years), 3, 32, 32, 4), dtype=np.float32)
    tables = np.zeros((len(images), 3, len(selected)), dtype=np.float32)
    target, groups = np.zeros(len(images), dtype=np.float32), np.zeros(len(images), dtype=np.int32)
    for district_index, district in enumerate(districts):
        for year_index, year in enumerate(years):
            index = district_index * len(years) + year_index
            target[index] = frame[(frame["District"] == district) & (frame["Year"] == year)]["Yield"].iloc[0]
            groups[index] = year
            for season_index, season in enumerate(SEASONS):
                row = encoded[(encoded[f"District_{district}"] == 1) & (encoded["Year"] == year) & (encoded[f"Season_{season}"] == 1)]
                images[index, season_index] = lookup[(district, int(year), season)]
                tables[index, season_index] = row[selected].iloc[0].astype(float).values
    return images, tables, target, groups, districts


def field_metadata(selected: list[str]) -> list[dict]:
    fields = []
    for source, (key, label, unit, minimum, maximum, default) in FIELD_CONFIG.items():
        if source in selected:
            fields.append({"key": key, "source_column": source, "label": label, "unit": unit, "minimum": minimum, "maximum": maximum, "default": default})
    return fields


def register_v2() -> None:
    registry_path = ROOT / "models" / "registry.json"
    registry = json.loads(registry_path.read_text())
    registry["models"] = [model for model in registry["models"] if model["version"] != "v2"]
    registry["models"].append({"version": "v2", "label": "Extended agricultural model (V2)", "status": "ready", "metadata_path": "models/v2/metadata.json", "model_path": "results/v2/best_wbtl_convlstm_model_v2.keras", "artifacts_path": "models/v2/deployment_artifacts_v2.joblib"})
    registry_path.write_text(json.dumps(registry, indent=2) + "\n")


def main() -> None:
    set_seed(); OUTPUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(RESULTS / "spatial_integrated_dataset.csv")
    selected = select_features(frame)
    pd.DataFrame({"Selected_Feature": selected}).to_csv(OUTPUT / "selected_features_sa_bsoa_v2.csv", index=False)
    _, lookup = image_sequences(frame)
    images, tables, target, groups, districts = create_sequences(frame, selected, lookup)
    train = np.where(groups < 2015)[0]
    test = np.where(groups >= 2015)[0]
    # The final V2 deployment model is fit only with the same pre-2015 data.
    image_mean = images[train].mean(axis=(0, 1, 2, 3), keepdims=True)
    image_std = images[train].std(axis=(0, 1, 2, 3), keepdims=True)
    image_scaler, target_scaler = StandardScaler(), StandardScaler()
    table_shape = tables.shape
    train_tables = image_scaler.fit_transform(tables[train].reshape(-1, table_shape[-1])).reshape(len(train), 3, table_shape[-1])
    train_images = (images[train] - image_mean) / (image_std + 1e-6)
    train_target = target_scaler.fit_transform(target[train, None]).ravel()
    model = build_model(len(selected))
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)]
    history = model.fit([train_images, train_tables], train_target, validation_split=.2, epochs=40, batch_size=8, callbacks=callbacks, verbose=0)
    model.save(OUTPUT / "best_wbtl_convlstm_model_v2.keras")
    joblib.dump({"tabular_scaler": image_scaler, "target_scaler": target_scaler, "image_channel_mean": image_mean, "image_channel_std": image_std, "selected_features": selected, "districts": districts, "soil_types": sorted(frame["Soil Type"].unique()), "seasons": SEASONS}, MODELS / "deployment_artifacts_v2.joblib")
    metadata = {"version": "v2", "label": "Extended agricultural model (V2)", "description": "SA-BSOA-selected agricultural and satellite features.", "seasons": SEASONS, "satellite_bands": ["NDVI", "EVI", "LST_Day", "Rainfall"], "tabular_features": selected, "input_fields": field_metadata(selected), "required_location_fields": ["district", "soil_type"], "manual_satellite_fields": ["ndvi", "evi", "land_surface_temperature", "satellite_rainfall"], "training_rows": int(len(train)), "holdout_rows": int(len(test))}
    (MODELS / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame(history.history).to_csv(OUTPUT / "training_history_v2.csv", index=False)
    register_v2()
    print(f"V2 complete: {len(selected)} features selected and registered.")


if __name__ == "__main__":
    main()
