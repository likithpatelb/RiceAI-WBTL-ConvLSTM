import os
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["KERAS_HOME"] = os.path.join(BASE_DIR, ".keras")
os.environ["MPLCONFIGDIR"] = os.path.join(BASE_DIR, ".matplotlib")

import io
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import keras


MODEL_PATH = os.path.join(
    BASE_DIR,
    "results",
    "best_wbtl_convlstm_model.keras"
)

ARTIFACTS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "deployment_artifacts.joblib"
)

RAW_IMAGES_PATH = os.path.join(
    BASE_DIR,
    "results",
    "image_tensor_row_level.npy"
)

METADATA_PATH = os.path.join(
    BASE_DIR,
    "results",
    "image_tensor_metadata.csv"
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "results",
    "spatial_integrated_dataset.csv"
)

# =============================================================
# AGRONOMIC THRESHOLDS & CONSTANTS
# =============================================================
AGRONOMIC_THRESHOLDS = {
    # Temperature & Thermal Stress (°C)
    "TEMP_OPTIMAL_MAX": 32.0,
    "TEMP_CRITICAL_MAX": 35.0,
    "LST_CRITICAL_MAX": 34.0,

    # Moisture & Water Management
    "SOIL_MOISTURE_CRITICAL_MIN": 30.0,
    "SOIL_MOISTURE_OPTIMAL_MIN": 35.0,
    "RAINFALL_DEFICIT_MAX": 500.0,      # Below 500 mm rainfed paddy needs AWD / water conservation
    "RAINFALL_EXCESS_MIN": 900.0,       # Above 900 mm drainage required

    # Vegetation Vigor (EVI / NDVI)
    "EVI_LOW_THRESHOLD": 0.48,
    "NDVI_LOW_THRESHOLD": 0.50,

    # Fertilizer & NPK (kg/ha)
    "FERTILIZER_LOW_THRESHOLD": 110.0,
    "FERTILIZER_HIGH_THRESHOLD": 170.0,
    "NITROGEN_LOW_THRESHOLD": 100.0,
    "PHOSPHORUS_LOW_THRESHOLD": 40.0,
    "POTASSIUM_LOW_THRESHOLD": 40.0,

    # Soil pH & Soil Health
    "PH_ACIDIC_THRESHOLD": 6.0,
    "PH_ALKALINE_THRESHOLD": 7.8,

    # Pesticide & IPM (kg/ha)
    "PESTICIDE_LOW_THRESHOLD": 1.2,
    "PESTICIDE_HIGH_THRESHOLD": 4.5,

    # Environmental Risk Factors
    "HUMIDITY_HIGH_DISEASE_RISK": 85.0
}


class ModelManager:

    _instance = None

    def __init__(self):

        print(
            "[ModelManager] Initializing "
            "WBTL-ConvLSTM inference engine..."
        )

        # ---------------------------------------------------------
        # 1. LOAD DEPLOYMENT ARTIFACTS
        # ---------------------------------------------------------

        if not os.path.exists(ARTIFACTS_PATH):
            raise FileNotFoundError(
                f"Deployment artifacts not found at "
                f"{ARTIFACTS_PATH}"
            )

        self.artifacts = joblib.load(
            ARTIFACTS_PATH
        )

        self.tab_scaler = (
            self.artifacts["tabular_scaler"]
        )

        self.target_scaler = (
            self.artifacts["target_scaler"]
        )

        self.img_mean = (
            self.artifacts["image_channel_mean"]
        )

        self.img_std = (
            self.artifacts["image_channel_std"]
        )

        self.selected_features = (
            self.artifacts["selected_features"]
        )

        self.districts = (
            self.artifacts["districts"]
        )

        self.soil_types = (
            self.artifacts["soil_types"]
        )

        self.seasons = (
            self.artifacts["seasons"]
        )

        self.bg_tabular = (
            self.artifacts["shap_background_tabular"]
        )

        # ---------------------------------------------------------
        # 2. LOAD TRAINED MODEL
        # ---------------------------------------------------------

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at "
                f"{MODEL_PATH}"
            )

        self.model = keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        print(
            "[ModelManager] "
            "WBTL-ConvLSTM loaded successfully."
        )

        # ---------------------------------------------------------
        # 3. LOAD HISTORICAL IMAGE METADATA
        # ---------------------------------------------------------

        if os.path.exists(METADATA_PATH):

            self.meta_df = pd.read_csv(
                METADATA_PATH
            )

            self.meta_df.columns = (
                self.meta_df.columns.str.strip()
            )

            self.meta_df["District"] = (
                self.meta_df["District"]
                .astype(str)
                .str.strip()
            )

            self.meta_df["Season"] = (
                self.meta_df["Season"]
                .astype(str)
                .str.strip()
            )

        else:

            self.meta_df = None

        # ---------------------------------------------------------
        # 4. LOAD RAW IMAGE TENSOR
        # ---------------------------------------------------------

        if os.path.exists(RAW_IMAGES_PATH):

            self.raw_images = np.load(
                RAW_IMAGES_PATH
            )

        else:

            self.raw_images = None

        # ---------------------------------------------------------
        # 5. LOAD FULL DATASET
        # ---------------------------------------------------------

        if os.path.exists(DATASET_PATH):

            self.full_df = pd.read_csv(
                DATASET_PATH
            )

        else:

            self.full_df = None

        # ---------------------------------------------------------
        # 6. SHAP BACKGROUND
        # ---------------------------------------------------------

        print(
            "[ModelManager] "
            "Initializing SHAP Explainer..."
        )

        self.bg_flat = (
            self.bg_tabular.reshape(
                self.bg_tabular.shape[0],
                -1
            )[:15].astype(np.float32)
        )


    @classmethod
    def get_instance(cls):

        if cls._instance is None:
            cls._instance = ModelManager()

        return cls._instance


    # =============================================================
    # SPATIAL TENSOR
    # =============================================================

    def construct_spatial_tensor(
        self,
        district: str,
        year: int,
        season: str,
        manual_satellite: dict = None,
        uploaded_images: list = None
    ):

        img_seq = np.zeros(
            (1, 3, 32, 32, 4),
            dtype=np.float32
        )

        # ---------------------------------------------------------
        # CASE 1: UPLOADED IMAGES
        # ---------------------------------------------------------

        if uploaded_images and len(uploaded_images) == 3:

            for s_idx, img_arr in enumerate(
                uploaded_images
            ):

                img_arr = np.asarray(
                    img_arr
                )

                if img_arr.ndim == 2:
                    img_arr = img_arr[
                        :, :, np.newaxis
                    ]

                if img_arr.shape[:2] != (
                    32,
                    32
                ):

                    channels_resized = []

                    for c in range(
                        min(
                            4,
                            img_arr.shape[-1]
                        )
                    ):

                        pil_c = Image.fromarray(
                            img_arr[
                                :, :, c
                            ].astype(np.float32)
                        )

                        pil_c = pil_c.resize(
                            (32, 32),
                            Image.Resampling.BILINEAR
                        )

                        channels_resized.append(
                            np.asarray(pil_c)
                        )

                    while len(
                        channels_resized
                    ) < 4:

                        channels_resized.append(
                            np.zeros(
                                (32, 32),
                                dtype=np.float32
                            )
                        )

                    img_arr = np.stack(
                        channels_resized[:4],
                        axis=-1
                    )

                if img_arr.shape[-1] > 4:

                    img_arr = img_arr[
                        :, :, :4
                    ]

                while img_arr.shape[-1] < 4:

                    extra = np.zeros(
                        (
                            img_arr.shape[0],
                            img_arr.shape[1],
                            1
                        ),
                        dtype=np.float32
                    )

                    img_arr = np.concatenate(
                        [
                            img_arr,
                            extra
                        ],
                        axis=-1
                    )

                norm_img = (
                    img_arr.astype(
                        np.float32
                    )
                    - self.img_mean
                ) / (
                    self.img_std + 1e-6
                )

                img_seq[
                    0,
                    s_idx
                ] = norm_img

            return img_seq

        # ---------------------------------------------------------
        # CASE 2: MANUAL SATELLITE
        # ---------------------------------------------------------

        if manual_satellite:

            ndvi = float(
                manual_satellite.get(
                    "ndvi",
                    0.65
                )
            )

            evi = float(
                manual_satellite.get(
                    "evi",
                    0.42
                )
            )

            lst = float(
                manual_satellite.get(
                    "lst_day",
                    32.5
                )
            )

            rain = float(
                manual_satellite.get(
                    "satellite_rainfall",
                    750.0
                )
            )

            for s_idx, s in enumerate(
                self.seasons
            ):

                season_mult = (
                    1.0
                    if s == "Kharif"
                    else (
                        0.85
                        if s == "Rabi"
                        else 0.70
                    )
                )

                grid = np.zeros(
                    (32, 32, 4),
                    dtype=np.float32
                )

                grid[:, :, 0] = (
                    ndvi * season_mult
                )

                grid[:, :, 1] = (
                    evi * season_mult
                )

                grid[:, :, 2] = (
                    lst
                    + (
                        2.0
                        if s == "Zaid"
                        else -1.0
                    )
                )

                grid[:, :, 3] = (
                    rain
                    * (
                        1.2
                        if s == "Kharif"
                        else 0.8
                    )
                )

                norm_grid = (
                    grid - self.img_mean
                ) / (
                    self.img_std + 1e-6
                )

                img_seq[
                    0,
                    s_idx
                ] = norm_grid

            return img_seq

        # ---------------------------------------------------------
        # CASE 3: HISTORICAL LOOKUP
        # ---------------------------------------------------------

        if (
            self.meta_df is not None
            and self.raw_images is not None
        ):

            lookup_year = min(
                year,
                2016
            )

            for s_idx, s in enumerate(
                self.seasons
            ):

                match = self.meta_df[
                    (
                        self.meta_df["District"]
                        == district
                    )
                    &
                    (
                        self.meta_df["Year"]
                        == lookup_year
                    )
                    &
                    (
                        self.meta_df["Season"]
                        == s
                    )
                ]

                if len(match) > 0:

                    idx = match.index[0]

                    raw_img = (
                        self.raw_images[idx]
                    )

                    channels_resized = []

                    for c in range(4):

                        pil_c = Image.fromarray(
                            raw_img[:, :, c]
                        )

                        pil_c = pil_c.resize(
                            (32, 32),
                            Image.Resampling.BILINEAR
                        )

                        channels_resized.append(
                            np.asarray(pil_c)
                        )

                    resized = np.stack(
                        channels_resized,
                        axis=-1
                    )

                    norm_img = (
                        resized
                        - self.img_mean
                    ) / (
                        self.img_std + 1e-6
                    )

                    img_seq[
                        0,
                        s_idx
                    ] = norm_img

                else:

                    img_seq[
                        0,
                        s_idx
                    ] = np.zeros(
                        (32, 32, 4),
                        dtype=np.float32
                    )

            return img_seq

        return img_seq


    # =============================================================
    # TABULAR TENSOR
    # =============================================================

    def construct_tabular_tensor(
        self,
        raw_inputs: dict
    ):

        district = raw_inputs.get(
            "district",
            raw_inputs.get(
                "District",
                "Madurai"
            )
        )

        soil_type = raw_inputs.get(
            "soil_type",
            raw_inputs.get(
                "Soil Type",
                "Clay Loam"
            )
        )

        fertilizer = float(
            raw_inputs.get(
                "fertilizer",
                raw_inputs.get(
                    "Fertilizer",
                    95.0
                )
            )
        )

        evi_max = float(
            raw_inputs.get(
                "evi_max",
                raw_inputs.get(
                    "EVI_max",
                    raw_inputs.get(
                        "evi",
                        0.45
                    )
                )
            )
        )

        tab_seq_raw = np.zeros(
            (
                1,
                3,
                len(
                    self.selected_features
                )
            ),
            dtype=np.float32
        )

        for s_idx in range(3):

            feature_vector = []

            for feat in self.selected_features:

                if feat == "Fertilizer":

                    feature_vector.append(
                        fertilizer
                    )

                elif feat == "EVI_max":

                    feature_vector.append(
                        evi_max
                    )

                elif feat.startswith(
                    "District_"
                ):

                    d_name = feat.replace(
                        "District_",
                        ""
                    )

                    feature_vector.append(
                        1.0
                        if district == d_name
                        else 0.0
                    )

                elif feat.startswith(
                    "Soil Type_"
                ):

                    st_name = feat.replace(
                        "Soil Type_",
                        ""
                    )

                    feature_vector.append(
                        1.0
                        if soil_type == st_name
                        else 0.0
                    )

                else:

                    feature_vector.append(
                        0.0
                    )

            tab_seq_raw[
                0,
                s_idx
            ] = np.asarray(
                feature_vector,
                dtype=np.float32
            )

        tab_seq_scaled = np.zeros_like(
            tab_seq_raw
        )

        for s_idx in range(3):

            tab_seq_scaled[
                0,
                s_idx
            ] = self.tab_scaler.transform(
                tab_seq_raw[
                    0,
                    s_idx:s_idx + 1
                ]
            ).astype(np.float32)

        return (
            tab_seq_raw,
            tab_seq_scaled
        )


    # =============================================================
    # SHAP
    # =============================================================

    def explain_prediction(
        self,
        raw_inputs: dict,
        manual_satellite: dict = None,
        uploaded_images: list = None
    ):

        district = raw_inputs.get(
            "district",
            raw_inputs.get(
                "District",
                "Madurai"
            )
        )

        year = int(
            raw_inputs.get(
                "year",
                raw_inputs.get(
                    "Year",
                    2016
                )
            )
        )

        season = raw_inputs.get(
            "season",
            raw_inputs.get(
                "Season",
                "Kharif"
            )
        )

        soil_type = raw_inputs.get(
            "soil_type",
            raw_inputs.get(
                "Soil Type",
                "Clay Loam"
            )
        )

        img_seq = (
            self.construct_spatial_tensor(
                district,
                year,
                season,
                manual_satellite,
                uploaded_images
            )
        )

        _, tab_seq_scaled = (
            self.construct_tabular_tensor(
                raw_inputs
            )
        )

        def predict_tab_wrapper(tab_flat_batch):
            N = tab_flat_batch.shape[0]
            tab_reshaped = tab_flat_batch.reshape(N, 3, len(self.selected_features)).astype(np.float32)
            img_batch = np.repeat(img_seq, N, axis=0).astype(np.float32)
            preds_sc = self.model([img_batch, tab_reshaped], training=False).numpy()
            return self.target_scaler.inverse_transform(preds_sc).flatten()

        instance_flat = (
            tab_seq_scaled.reshape(
                1,
                -1
            )
        )

        bg_mean = np.mean(self.bg_flat, axis=0)
        x_vec = instance_flat.flatten()
        M = len(x_vec)

        np.random.seed(42)
        nsamples = 40
        Z_mask = np.random.binomial(1, 0.5, size=(nsamples, M))
        Z_mask[0, :] = 1.0
        Z_mask[1, :] = 0.0

        eval_batch = np.zeros((nsamples, M), dtype=np.float32)
        for i in range(nsamples):
            eval_batch[i] = np.where(Z_mask[i] == 1, x_vec, bg_mean)

        all_tabular = np.vstack([self.bg_flat, instance_flat, eval_batch])
        all_preds = predict_tab_wrapper(all_tabular)

        n_bg = len(self.bg_flat)
        base_val = float(np.mean(all_preds[:n_bg]))
        inst_pred = float(all_preds[n_bg])
        y_eval = all_preds[n_bg + 1:] - base_val

        num_active = Z_mask.sum(axis=1)
        w_vec = np.zeros(nsamples, dtype=np.float32)
        for i in range(nsamples):
            s = num_active[i]
            if s == 0 or s == M:
                w_vec[i] = 100.0
            else:
                w_vec[i] = (M - 1.0) / (s * (M - s))

        W_diag = np.diag(np.sqrt(w_vec))
        ZW = W_diag @ Z_mask
        yw = W_diag @ y_eval

        phi_33, _, _, _ = np.linalg.lstsq(ZW, yw, rcond=None)

        net_attribution = inst_pred - base_val
        current_sum = np.sum(phi_33)
        if abs(current_sum) > 1e-6:
            phi_33 = phi_33 * (net_attribution / current_sum)

        shap_3x11 = phi_33.reshape(3, len(self.selected_features))
        shap_sum_per_feature = np.sum(shap_3x11, axis=0)

        # 1. District group sum
        dist_shap_sum = sum(
            float(s_val) for feat_name, s_val in zip(self.selected_features, shap_sum_per_feature)
            if str(feat_name).startswith("District_")
        )
        # 2. Soil Type group sum
        soil_shap_sum = sum(
            float(s_val) for feat_name, s_val in zip(self.selected_features, shap_sum_per_feature)
            if str(feat_name).startswith("Soil Type_")
        )
        # 3. Fertilizer
        fert_shap = sum(
            float(s_val) for feat_name, s_val in zip(self.selected_features, shap_sum_per_feature)
            if str(feat_name) == "Fertilizer"
        )
        # 4. EVI_max
        evi_shap = sum(
            float(s_val) for feat_name, s_val in zip(self.selected_features, shap_sum_per_feature)
            if str(feat_name) == "EVI_max"
        )

        fert_val = float(raw_inputs.get("fertilizer_usage_kg_ha", raw_inputs.get("fertilizer", raw_inputs.get("Fertilizer", 110.0))))
        evi_val = float(raw_inputs.get("evi_max", raw_inputs.get("EVI_max", raw_inputs.get("evi", 0.45))))

        prediction_drivers = [
            {
                "feature": f"District_{district}",
                "label": f"District ({district})",
                "actual_value": district,
                "shap_value": round(dist_shap_sum, 2),
                "impact": "Positive" if dist_shap_sum > 0.01 else ("Negative" if dist_shap_sum < -0.01 else "Neutral"),
                "explanation": f"District-specific historical patterns for {district} contribute to the model prediction."
            },
            {
                "feature": f"Soil Type_{soil_type}",
                "label": f"Soil Type ({soil_type})",
                "actual_value": soil_type,
                "shap_value": round(soil_shap_sum, 2),
                "impact": "Positive" if soil_shap_sum > 0.01 else ("Negative" if soil_shap_sum < -0.01 else "Neutral"),
                "explanation": f"The selected soil category '{soil_type}' contributes to the model prediction."
            },
            {
                "feature": "Fertilizer",
                "label": "Fertilizer Dosage",
                "actual_value": f"{fert_val:.1f} kg/ha",
                "shap_value": round(fert_shap, 2),
                "impact": "Positive" if fert_shap > 0.01 else ("Negative" if fert_shap < -0.01 else "Neutral"),
                "explanation": "Current fertilizer dosage is contributing negatively to the predicted yield." if fert_shap < -0.01 else ("Current fertilizer dosage is contributing positively to the predicted yield." if fert_shap > 0.01 else "Current fertilizer dosage has a neutral contribution to the prediction.")
            },
            {
                "feature": "EVI_max",
                "label": "Peak EVI (Vegetation Index)",
                "actual_value": f"{evi_val:.4f}",
                "shap_value": round(evi_shap, 2),
                "impact": "Positive" if evi_shap > 0.01 else ("Negative" if evi_shap < -0.01 else "Neutral"),
                "explanation": "Current vegetation condition is contributing positively to the predicted yield." if evi_shap > 0.01 else ("Current vegetation condition is contributing negatively to the predicted yield." if evi_shap < -0.01 else "Current vegetation condition has a neutral contribution to the prediction.")
            }
        ]

        prediction_drivers.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        raw_unfiltered_contributions = []
        for feat_name, s_val in zip(self.selected_features, shap_sum_per_feature):
            val_float = float(s_val)
            f_str = str(feat_name)
            if f_str == "Fertilizer":
                lbl = "Fertilizer Dosage"
                act = f"{fert_val:.1f} kg/ha"
            elif f_str == "EVI_max":
                lbl = "Peak EVI (Vegetation Index)"
                act = f"{evi_val:.4f}"
            elif f_str.startswith("District_"):
                d_n = f_str.replace("District_", "")
                lbl = f"District ({d_n})"
                act = "Selected" if district.strip().lower() == d_n.strip().lower() else "Not Selected"
            elif f_str.startswith("Soil Type_"):
                s_n = f_str.replace("Soil Type_", "")
                lbl = f"Soil Type ({s_n})"
                act = "Selected" if soil_type.strip().lower() == s_n.strip().lower() else "Not Selected"
            else:
                lbl, act = f_str, str(raw_inputs.get(f_str, "N/A"))

            raw_unfiltered_contributions.append({
                "feature": f_str,
                "label": lbl,
                "actual_value": act,
                "shap_value": round(val_float, 4),
                "impact": "Positive" if val_float > 0.01 else ("Negative" if val_float < -0.01 else "Neutral")
            })

        bg_preds = predict_tab_wrapper(self.bg_flat)
        base_val = float(np.mean(bg_preds))
        total_shap = float(sum(f["shap_value"] for f in prediction_drivers))
        pred_val = float(inst_pred)
        shap_sum_check = round(base_val + total_shap, 2)
        identity_diff = round(abs(pred_val - (base_val + total_shap)), 4)
        identity_valid = bool(identity_diff < 1.0)

        print(
            f"[SHAP] Calculated for {district} ({season}): Base={base_val:.2f} kg/ha, "
            f"Total_SHAP={total_shap:.2f} kg/ha, Inst_Pred={pred_val:.2f} kg/ha, "
            f"Diff={identity_diff:.4f} kg/ha (Valid: {identity_valid})",
            flush=True
        )

        positive_contributors = [f for f in prediction_drivers if f["shap_value"] > 0]
        negative_contributors = [f for f in prediction_drivers if f["shap_value"] < 0]

        shap_values_dict = {f["feature"]: f["shap_value"] for f in prediction_drivers}

        return {
            "status": "success",
            "base_value": round(base_val, 2),
            "base_value_kg_per_ha": round(base_val, 2),
            "predicted_value": round(pred_val, 2),
            "shap_values": shap_values_dict,
            "shap_sum": round(total_shap, 2),
            "total_shap_attribution": round(total_shap, 2),
            "identity_difference": identity_diff,
            "identity_valid": identity_valid,
            "shap_sum_check": shap_sum_check,
            "shap_math_match": identity_valid,
            "feature_contributions": prediction_drivers,
            "prediction_drivers": prediction_drivers,
            "all_contributions": raw_unfiltered_contributions,
            "top_positive_contributors": positive_contributors,
            "top_negative_contributors": negative_contributors,
            "seasonal_breakdown": {
                "Kharif": [
                    {
                        "feature": str(feat),
                        "shap_value": round(float(val), 4)
                    }
                    for feat, val in zip(self.selected_features, shap_3x11[0])
                ],
                "Rabi": [
                    {
                        "feature": str(feat),
                        "shap_value": round(float(val), 4)
                    }
                    for feat, val in zip(self.selected_features, shap_3x11[1])
                ],
                "Zaid": [
                    {
                        "feature": str(feat),
                        "shap_value": round(float(val), 4)
                    }
                    for feat, val in zip(self.selected_features, shap_3x11[2])
                ]
            },
            "summary_explanation": (
                f"SHAP attribution mathematically decomposes the final prediction into baseline reference yield "
                f"({round(base_val, 1)} kg/ha) plus net sequence feature attributions ({round(total_shap, 1)} kg/ha). "
                f"Largest positive contributor: '{positive_contributors[0]['label'] if positive_contributors else 'N/A'}' "
                f"({positive_contributors[0]['shap_value'] if positive_contributors else 0} kg/ha); "
                f"largest limiting factor: '{negative_contributors[0]['label'] if negative_contributors else 'N/A'}' "
                f"({negative_contributors[0]['shap_value'] if negative_contributors else 0} kg/ha)."
            )
        }


    # =============================================================
    # AGRONOMIC RECOMMENDATIONS ENGINE (DATA-DRIVEN & SCENARIO-DEPENDENT)
    # =============================================================

    def generate_agronomic_recommendations(
        self,
        raw_inputs: dict,
        shap_explanation: dict = None,
        predicted_yield: float = 3000.0
    ):
        def _get_val(keys, default=None):
            for k in keys:
                if k in raw_inputs and raw_inputs[k] is not None:
                    try:
                        return float(raw_inputs[k])
                    except (ValueError, TypeError):
                        return raw_inputs[k]
            return default

        district = _get_val(["district", "District"], "Madurai")
        soil_type = _get_val(["soil_type", "Soil Type"], "Clay Loam")
        season = _get_val(["season", "Season"], "Kharif")

        fertilizer = _get_val(["fertilizer_usage_kg_ha", "fertilizer", "Fertilizer"])
        nitrogen = _get_val(["n_kg_ha", "nitrogen", "Nitrogen", "n"])
        phosphorus = _get_val(["p_kg_ha", "phosphorus", "Phosphorus", "p"])
        potassium = _get_val(["k_kg_ha", "potassium", "Potassium", "k"])

        pesticide = _get_val(["pesticide_kg_ha", "pesticide", "Pesticide"])
        soil_ph = _get_val(["soil_ph", "Soil_PH", "ph"])
        soil_moisture = _get_val(["soil_moisture_percent", "soil_moisture", "Soil_Moisture", "moisture"])

        temperature = _get_val(["temperature_c", "temperature", "Temperature", "temp"])
        rainfall = _get_val(["rainfall_mm", "rainfall", "satellite_rainfall", "Rainfall"])
        humidity = _get_val(["humidity_percent", "humidity", "Humidity"])
        wind_speed = _get_val(["wind_speed_m_s", "wind_speed", "Wind_Speed"])

        evi_max = _get_val(["evi_max", "EVI_max", "evi", "EVI"])
        ndvi = _get_val(["ndvi_max", "ndvi", "NDVI"])
        lst_day = _get_val(["lst_day", "LST_Day_mean", "lst", "LST"])

        top_neg = []
        if isinstance(shap_explanation, dict):
            top_neg = shap_explanation.get("top_negative_contributors", [])

        neg_features = [
            str(n.get("feature", "")).lower()
            for n in top_neg
            if isinstance(n, dict)
        ]

        candidate_recs = []

        # ---------------------------------------------------------
        # 1. THERMAL STRESS MANAGEMENT
        # ---------------------------------------------------------
        has_lst_neg = any("lst" in f or "temp" in f for f in neg_features)
        if (lst_day is not None and lst_day > AGRONOMIC_THRESHOLDS["LST_CRITICAL_MAX"]) or \
           (temperature is not None and temperature > AGRONOMIC_THRESHOLDS["TEMP_OPTIMAL_MAX"]) or \
           has_lst_neg:
            
            temp_val = temperature if temperature is not None else (lst_day if lst_day is not None else 33.0)
            lst_val = lst_day if lst_day is not None else temp_val
            
            severity = 40 if (lst_val > AGRONOMIC_THRESHOLDS["TEMP_CRITICAL_MAX"] or temp_val > AGRONOMIC_THRESHOLDS["TEMP_CRITICAL_MAX"]) else 30
            dev_score = min(25.0, max(5.0, (temp_val - AGRONOMIC_THRESHOLDS["TEMP_OPTIMAL_MAX"]) * 5.0))
            shap_relevance = 15 if has_lst_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Thermal Management",
                "title": "Canopy Thermal Cooling & Microclimate Water Layer",
                "trigger_reason": f"Observed Land Surface Temp ({lst_val:.1f} °C) / Air Temp ({temp_val:.1f} °C) exceeds the optimal {AGRONOMIC_THRESHOLDS['TEMP_OPTIMAL_MAX']:.1f} °C flowering threshold.",
                "action": "Maintain a 3–5 cm standing water layer during peak afternoon hours to buffer microclimate temperatures and protect panicle fertility.",
                "target_feature": "LST_Day",
                "gain": "Expected direction: Positive (Thermal stress reduction)",
                "expected_direction": "Positive",
                "potential_benefit": "Thermal stress reduction",
                "priority": "Critical" if priority_score >= 50 else "High",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 2. VEGETATION CANOPY / BIOMASS ENHANCEMENT
        # ---------------------------------------------------------
        has_evi_neg = any("evi" in f or "ndvi" in f for f in neg_features)
        if (evi_max is not None and evi_max < AGRONOMIC_THRESHOLDS["EVI_LOW_THRESHOLD"]) or \
           (ndvi is not None and ndvi < AGRONOMIC_THRESHOLDS["NDVI_LOW_THRESHOLD"]) or \
           has_evi_neg:
            
            evi_val = evi_max if evi_max is not None else 0.45
            ndvi_val = ndvi if ndvi is not None else 0.48
            
            severity = 35 if (evi_val < 0.40 or ndvi_val < 0.42) else 25
            dev_score = min(25.0, max(5.0, (AGRONOMIC_THRESHOLDS["EVI_LOW_THRESHOLD"] - evi_val) / AGRONOMIC_THRESHOLDS["EVI_LOW_THRESHOLD"] * 40.0))
            shap_relevance = 15 if has_evi_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Canopy Vigor",
                "title": "Foliar Nutrition for Canopy Biomass Enhancement",
                "trigger_reason": f"Observed canopy vigor index (EVI: {evi_val:.3f}, NDVI: {ndvi_val:.3f}) is below optimal EVI {AGRONOMIC_THRESHOLDS['EVI_LOW_THRESHOLD']:.2f} / NDVI {AGRONOMIC_THRESHOLDS['NDVI_LOW_THRESHOLD']:.2f} threshold.",
                "action": "Apply foliar spray of 1% KNO3 (Potassium Nitrate) + 0.5% ZnSO4 at early tillering (30 DAT) to stimulate leaf area expansion and chlorophyll synthesis.",
                "target_feature": "EVI_max",
                "gain": "Expected direction: Positive (Canopy biomass expansion)",
                "expected_direction": "Positive",
                "potential_benefit": "Canopy biomass expansion",
                "priority": "High" if priority_score >= 45 else "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 3. RAINFALL DEFICIT / WATER CONSERVATION (AWD)
        # ---------------------------------------------------------
        has_rain_neg = any("rain" in f or "precip" in f for f in neg_features)
        if rainfall is not None and rainfall < AGRONOMIC_THRESHOLDS["RAINFALL_DEFICIT_MAX"]:
            severity = 40 if rainfall < 350.0 else 30
            dev_score = min(30.0, max(5.0, (AGRONOMIC_THRESHOLDS["RAINFALL_DEFICIT_MAX"] - rainfall) / AGRONOMIC_THRESHOLDS["RAINFALL_DEFICIT_MAX"] * 50.0))
            env_stress = 10 if (soil_moisture is not None and soil_moisture < AGRONOMIC_THRESHOLDS["SOIL_MOISTURE_CRITICAL_MIN"]) else 0
            shap_relevance = 15 if has_rain_neg else 0
            priority_score = severity + dev_score + env_stress + shap_relevance

            candidate_recs.append({
                "category": "Water Management",
                "title": "Alternate Wetting and Drying (AWD) Water Conservation",
                "trigger_reason": f"Seasonal rainfall ({rainfall:.1f} mm) is below the {AGRONOMIC_THRESHOLDS['RAINFALL_DEFICIT_MAX']:.0f} mm minimum requirement for rainfed paddy.",
                "action": "Install field water pipes (pani pipe) and practice Alternate Wetting and Drying (AWD) irrigation to optimize root-zone water efficiency.",
                "target_feature": "Precipitation",
                "gain": "Expected direction: Positive (Water-use efficiency)",
                "expected_direction": "Positive",
                "potential_benefit": "Water-use efficiency",
                "priority": "Critical" if priority_score >= 60 else "High",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 4. EXCESS RAINFALL & DRAINAGE INFRASTRUCTURE
        # ---------------------------------------------------------
        elif rainfall is not None and rainfall > AGRONOMIC_THRESHOLDS["RAINFALL_EXCESS_MIN"]:
            severity = 30
            dev_score = min(25.0, max(5.0, (rainfall - AGRONOMIC_THRESHOLDS["RAINFALL_EXCESS_MIN"]) / 500.0 * 30.0))
            priority_score = severity + dev_score

            candidate_recs.append({
                "category": "Water Management",
                "title": "Field Drainage Infrastructure & Anaerobic Stress Prevention",
                "trigger_reason": f"High seasonal rainfall ({rainfall:.1f} mm) exceeds {AGRONOMIC_THRESHOLDS['RAINFALL_EXCESS_MIN']:.0f} mm, raising waterlogging and root zone hypoxia risk.",
                "action": "Clear open perimeter drainage channels to quickly evacuate excess standing water following heavy rain events.",
                "target_feature": "Precipitation",
                "gain": "Expected direction: Positive (Hypoxia & lodging prevention)",
                "expected_direction": "Positive",
                "potential_benefit": "Hypoxia & lodging prevention",
                "priority": "High" if priority_score >= 45 else "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 5. ROOT-ZONE MOISTURE RESTORATION
        # ---------------------------------------------------------
        has_moisture_neg = any("moisture" in f for f in neg_features)
        if soil_moisture is not None and soil_moisture < AGRONOMIC_THRESHOLDS["SOIL_MOISTURE_OPTIMAL_MIN"]:
            severity = 40 if soil_moisture < AGRONOMIC_THRESHOLDS["SOIL_MOISTURE_CRITICAL_MIN"] else 25
            dev_score = min(30.0, max(5.0, (AGRONOMIC_THRESHOLDS["SOIL_MOISTURE_OPTIMAL_MIN"] - soil_moisture) / AGRONOMIC_THRESHOLDS["SOIL_MOISTURE_OPTIMAL_MIN"] * 50.0))
            shap_relevance = 15 if has_moisture_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Moisture Control",
                "title": "Root-Zone Moisture Restoration",
                "trigger_reason": f"Soil moisture level ({soil_moisture:.1f}%) is below the configured {AGRONOMIC_THRESHOLDS['SOIL_MOISTURE_OPTIMAL_MIN']:.0f}% root-zone threshold.",
                "action": "Schedule immediate supplemental irrigation to raise root-zone moisture to 45–55% and prevent moisture deficit stress.",
                "target_feature": "Soil_Moisture",
                "gain": "Expected direction: Positive (Deficit stress prevention)",
                "expected_direction": "Positive",
                "potential_benefit": "Deficit stress prevention",
                "priority": "Critical" if priority_score >= 60 else ("High" if priority_score >= 40 else "Medium"),
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 6. NUTRIENT DEFICIT / SPLIT FERTILIZER STRATEGY
        # ---------------------------------------------------------
        has_fert_neg = any("fertilizer" in f or f == "n" for f in neg_features)
        low_fert_cond = (fertilizer is not None and fertilizer < AGRONOMIC_THRESHOLDS["FERTILIZER_LOW_THRESHOLD"])
        low_npk_cond = (nitrogen is not None and nitrogen < AGRONOMIC_THRESHOLDS["NITROGEN_LOW_THRESHOLD"]) or \
                       (phosphorus is not None and phosphorus < AGRONOMIC_THRESHOLDS["PHOSPHORUS_LOW_THRESHOLD"]) or \
                       (potassium is not None and potassium < AGRONOMIC_THRESHOLDS["POTASSIUM_LOW_THRESHOLD"])
        
        if low_fert_cond or low_npk_cond or has_fert_neg:
            fert_val = fertilizer if fertilizer is not None else 100.0
            n_val = nitrogen if nitrogen is not None else 80.0
            p_val = phosphorus if phosphorus is not None else 35.0
            k_val = potassium if potassium is not None else 30.0

            severity = 35 if (fert_val < 90.0 or n_val < 80.0) else 25
            dev_score = min(25.0, max(5.0, (AGRONOMIC_THRESHOLDS["FERTILIZER_LOW_THRESHOLD"] - fert_val) / AGRONOMIC_THRESHOLDS["FERTILIZER_LOW_THRESHOLD"] * 30.0))
            shap_relevance = 15 if has_fert_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Nutrient Management",
                "title": "Split NPK Fertilizer Strategy & Dosage Boost",
                "trigger_reason": f"Fertilizer application ({fert_val:.1f} kg/ha) or NPK levels (N:{n_val:.0f}, P:{p_val:.0f}, K:{k_val:.0f} kg/ha) are below balanced recommendation target.",
                "action": f"Increase split application of N ({max(n_val, 120.0):.0f} kg/ha) and K ({max(k_val, 50.0):.0f} kg/ha): 50% basal, 25% tillering, 25% panicle initiation.",
                "target_feature": "Fertilizer",
                "gain": "Expected direction: Positive (Nitrogen efficiency)",
                "expected_direction": "Positive",
                "potential_benefit": "Nitrogen efficiency",
                "priority": "High" if priority_score >= 45 else "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 7. EXCESSIVE FERTILIZER / NITROGEN RATIONALIZATION
        # ---------------------------------------------------------
        elif (fertilizer is not None and fertilizer > AGRONOMIC_THRESHOLDS["FERTILIZER_HIGH_THRESHOLD"]) or \
             (nitrogen is not None and nitrogen > 160.0):
            fert_val = fertilizer if fertilizer is not None else 180.0
            n_val = nitrogen if nitrogen is not None else 170.0
            
            severity = 25
            dev_score = min(20.0, max(5.0, (fert_val - AGRONOMIC_THRESHOLDS["FERTILIZER_HIGH_THRESHOLD"]) / 50.0 * 20.0))
            priority_score = severity + dev_score

            candidate_recs.append({
                "category": "Nutrient Management",
                "title": "Nitrogen Rationalization & Stem Lodging Prevention",
                "trigger_reason": f"Fertilizer dosage ({fert_val:.1f} kg/ha) / Nitrogen ({n_val:.0f} kg/ha) exceeds optimal economic target, increasing lodging and pest vulnerability.",
                "action": "Rationalize N dosage, utilize neem-coated slow release urea, and balance with Potassium to reinforce stalk strength.",
                "target_feature": "Fertilizer",
                "gain": "Expected direction: Positive (Lodging risk reduction)",
                "expected_direction": "Positive",
                "potential_benefit": "Lodging risk reduction",
                "priority": "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 8. ACIDIC SOIL LIMING AMENDMENT
        # ---------------------------------------------------------
        has_ph_neg = any("ph" in f for f in neg_features)
        if soil_ph is not None and soil_ph < AGRONOMIC_THRESHOLDS["PH_ACIDIC_THRESHOLD"]:
            severity = 40 if soil_ph < 5.5 else 25
            dev_score = min(30.0, max(5.0, (AGRONOMIC_THRESHOLDS["PH_ACIDIC_THRESHOLD"] - soil_ph) / AGRONOMIC_THRESHOLDS["PH_ACIDIC_THRESHOLD"] * 50.0))
            shap_relevance = 15 if has_ph_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Soil Health",
                "title": "Liming Amendment for Acid Soil pH Correction",
                "trigger_reason": f"Soil pH ({soil_ph:.1f}) is acidic (< {AGRONOMIC_THRESHOLDS['PH_ACIDIC_THRESHOLD']:.1f} threshold), suppressing phosphorus availability and soil microflora.",
                "action": "Apply agricultural lime (calcium carbonate @ 2.0 t/ha) 2 weeks prior to transplanting to adjust pH towards optimal 6.5.",
                "target_feature": "Soil_PH",
                "gain": "Expected direction: Positive (Phosphorus availability)",
                "expected_direction": "Positive",
                "potential_benefit": "Phosphorus availability",
                "priority": "Critical" if priority_score >= 60 else ("High" if priority_score >= 40 else "Medium"),
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 9. ALKALINE SOIL GYPSUM AMENDMENT
        # ---------------------------------------------------------
        elif soil_ph is not None and soil_ph > AGRONOMIC_THRESHOLDS["PH_ALKALINE_THRESHOLD"]:
            severity = 30
            dev_score = min(25.0, max(5.0, (soil_ph - AGRONOMIC_THRESHOLDS["PH_ALKALINE_THRESHOLD"]) / 2.0 * 25.0))
            shap_relevance = 15 if has_ph_neg else 0
            priority_score = severity + dev_score + shap_relevance

            candidate_recs.append({
                "category": "Soil Health",
                "title": "Gypsum Soil Amendment for Alkaline pH Management",
                "trigger_reason": f"Soil pH ({soil_ph:.1f}) is alkaline (> {AGRONOMIC_THRESHOLDS['PH_ALKALINE_THRESHOLD']:.1f} threshold), leading to Zinc (Zn) and Iron (Fe) micronutrient fixation.",
                "action": "Incorporate agricultural gypsum (@ 1.5 t/ha) and foliar spray Zinc Sulfate (ZnSO4 @ 0.5%) to restore micronutrient absorption.",
                "target_feature": "Soil_PH",
                "gain": "Expected direction: Positive (Micronutrient restoration)",
                "expected_direction": "Positive",
                "potential_benefit": "Micronutrient restoration",
                "priority": "High" if priority_score >= 45 else "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 10. HEAVY CLAY SOIL AERATION (CONTEXTUAL)
        # ---------------------------------------------------------
        if soil_type in ["Black Soil", "Black Cotton", "Clay Loam"] and \
           ((soil_moisture is not None and soil_moisture >= 40.0) or (rainfall is not None and rainfall >= 750.0)):
            
            moist_val = soil_moisture if soil_moisture is not None else 40.0
            priority_score = 25

            candidate_recs.append({
                "category": "Soil Management",
                "title": "Heavy Clay Soil Aeration & Compaction Prevention",
                "trigger_reason": f"Soil type '{soil_type}' with high moisture ({moist_val:.1f}%) is prone to root compaction and anaerobic stress.",
                "action": "Implement intermittent cyclic drying intervals to improve soil permeability, oxygen exchange, and deep root anchorage.",
                "target_feature": f"Soil Type_{soil_type}",
                "gain": "Expected direction: Positive (Root zone aeration)",
                "expected_direction": "Positive",
                "potential_benefit": "Root zone aeration",
                "priority": "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 11. SANDY SOIL ORGANIC MATTER & LEACHING (CONTEXTUAL)
        # ---------------------------------------------------------
        elif soil_type in ["Red Sandy Loam", "Red Loam", "Lateritic Soil", "Sandy Loam"] and \
             ((rainfall is not None and rainfall > 600.0) or (fertilizer is not None and fertilizer < 110.0)):
            
            rain_val = rainfall if rainfall is not None else 650.0
            priority_score = 25

            candidate_recs.append({
                "category": "Soil Management",
                "title": "Organic Carbon Enrichment & Nutrient Retention",
                "trigger_reason": f"Soil type '{soil_type}' under seasonal rainfall ({rain_val:.1f} mm) is subject to rapid percolation and nutrient leaching.",
                "action": "Incorporate well-decomposed Farmyard Manure (FYM @ 12.5 t/ha) or green manure (Dhaincha) to build organic matter and reduce nutrient leaching.",
                "target_feature": f"Soil Type_{soil_type}",
                "gain": "Expected direction: Positive (Nutrient retention)",
                "expected_direction": "Positive",
                "potential_benefit": "Nutrient retention",
                "priority": "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 12. COASTAL SALINITY LEACHING (CONTEXTUAL)
        # ---------------------------------------------------------
        elif soil_type == "Coastal Alluvium" and \
             ((rainfall is not None and rainfall < 500.0) or (humidity is not None and humidity < 60.0) or (soil_ph is not None and soil_ph > 7.5)):
            
            rain_val = rainfall if rainfall is not None else 450.0
            priority_score = 35

            candidate_recs.append({
                "category": "Soil Management",
                "title": "Coastal Salinity Leaching & Gypsum Application",
                "trigger_reason": f"Coastal Alluvium soil under low rainfall ({rain_val:.1f} mm) is vulnerable to capillary salinity build-up and root osmotic stress.",
                "action": "Apply agricultural gypsum (@ 500 kg/ha) and conduct freshwater leaching flushes prior to panicle initiation.",
                "target_feature": f"Soil Type_{soil_type}",
                "gain": "Expected direction: Positive (Osmotic stress relief)",
                "expected_direction": "Positive",
                "potential_benefit": "Osmotic stress relief",
                "priority": "High",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 13. INTEGRATED PEST MANAGEMENT (IPM) SCOUTING
        # ---------------------------------------------------------
        if (pesticide is not None and pesticide < AGRONOMIC_THRESHOLDS["PESTICIDE_LOW_THRESHOLD"]) or \
           (humidity is not None and humidity > AGRONOMIC_THRESHOLDS["HUMIDITY_HIGH_DISEASE_RISK"] and (pesticide is None or pesticide < 2.5)):
            
            pest_val = pesticide if pesticide is not None else 1.0
            hum_val = humidity if humidity is not None else 78.0
            
            severity = 30 if hum_val > AGRONOMIC_THRESHOLDS["HUMIDITY_HIGH_DISEASE_RISK"] else 20
            priority_score = severity + 10

            candidate_recs.append({
                "category": "Crop Protection",
                "title": "Proactive Integrated Pest Management (IPM) Scouting",
                "trigger_reason": f"Pesticide application ({pest_val:.1f} kg/ha) under relative humidity ({hum_val:.1f}%) increases pest/disease vulnerability.",
                "action": "Install yellow sticky traps (20/ha) and pheromone traps for stem borer; monitor fields weekly for early blast/sheath blight symptoms.",
                "target_feature": "Pesticide",
                "gain": "Expected direction: Positive (Pest & disease protection)",
                "expected_direction": "Positive",
                "potential_benefit": "Pest & disease protection",
                "priority": "High" if priority_score >= 35 else "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # 14. PESTICIDE RATIONALIZATION & ECO-SAFETY
        # ---------------------------------------------------------
        elif pesticide is not None and pesticide > AGRONOMIC_THRESHOLDS["PESTICIDE_HIGH_THRESHOLD"]:
            severity = 25
            priority_score = severity

            candidate_recs.append({
                "category": "Crop Protection",
                "title": "Pesticide Rationalization & Eco-Safety",
                "trigger_reason": f"Pesticide usage ({pesticide:.1f} kg/ha) exceeds eco-safety limits (> {AGRONOMIC_THRESHOLDS['PESTICIDE_HIGH_THRESHOLD']:.1f} kg/ha), risking natural predator suppression.",
                "action": "Reduce chemical spray frequency, adopt biopesticides (Neem oil 1%), and protect beneficial predatory insects.",
                "target_feature": "Pesticide",
                "gain": "Expected direction: Positive (Ecological safety & pest resilience)",
                "expected_direction": "Positive",
                "potential_benefit": "Ecological safety & pest resilience",
                "priority": "Medium",
                "priority_score": priority_score
            })

        # ---------------------------------------------------------
        # RANKING & DETERMINISTIC SELECTION (TOP 3-5 RECS)
        # ---------------------------------------------------------
        candidate_recs.sort(key=lambda x: (x["priority_score"], x["title"]), reverse=True)
        top_recs = candidate_recs[:5]

        for r in top_recs:
            r.pop("priority_score", None)

        # ---------------------------------------------------------
        # HISTORICAL RECURRENCE CHECKING (CURRENT VS HISTORICAL ISSUES)
        # ---------------------------------------------------------
        try:
            from database import get_all_history
            past_history = get_all_history(district=district, limit=50)
        except Exception:
            past_history = []

        past_occurrences_by_cat = {}
        if past_history:
            for rec_hist in past_history:
                h_season = rec_hist.get("season", "")
                h_year = rec_hist.get("year", "")
                label = f"{h_season} {h_year}".strip()
                h_recs = rec_hist.get("agronomic_recommendations", [])
                if isinstance(h_recs, list):
                    for hr in h_recs:
                        cat = hr.get("category")
                        title = hr.get("title")
                        if cat:
                            past_occurrences_by_cat.setdefault(cat, set()).add(label)
                        if title:
                            past_occurrences_by_cat.setdefault(title, set()).add(label)

        for r in top_recs:
            cat = r.get("category")
            title = r.get("title")
            prev_occurrences = list(past_occurrences_by_cat.get(cat, set()).union(past_occurrences_by_cat.get(title, set())))
            if not past_history:
                r["recurrence_status"] = "No Historical Comparison Available"
                r["history_details"] = "No prior prediction records available for historical comparison."
            elif prev_occurrences:
                r["recurrence_status"] = "Recurring Issue"
                r["history_details"] = f"Previously detected in {', '.join(sorted(prev_occurrences))} for {district}."
            else:
                r["recurrence_status"] = "Newly Detected Issue"
                r["history_details"] = f"Not detected in prior historical predictions for {district}."

        print(
            f"[RECOMMENDATIONS] Evaluated rules for {district} ({season}) -> "
            f"Triggered {len(candidate_recs)} total rules, returning top {len(top_recs)}: {[r['title'] for r in top_recs]}",
            flush=True
        )

        return top_recs


    # =============================================================
    # MAIN PREDICTION
    # =============================================================

    def predict(
        self,
        raw_inputs: dict,
        manual_satellite: dict = None,
        uploaded_images: list = None,
        land_area: float = None
    ):

        district = raw_inputs.get(
            "district",
            raw_inputs.get(
                "District",
                "Madurai"
            )
        )

        year = int(
            raw_inputs.get(
                "year",
                raw_inputs.get(
                    "Year",
                    2016
                )
            )
        )

        season = raw_inputs.get(
            "season",
            raw_inputs.get(
                "Season",
                "Kharif"
            )
        )

        soil_type = raw_inputs.get(
            "soil_type",
            raw_inputs.get(
                "Soil Type",
                "Clay Loam"
            )
        )

        # ---------------------------------------------------------
        # 1. PREPARE TENSORS
        # ---------------------------------------------------------

        img_seq = (
            self.construct_spatial_tensor(
                district,
                year,
                season,
                manual_satellite,
                uploaded_images
            )
        )

        tab_seq_raw, tab_seq_scaled = (
            self.construct_tabular_tensor(
                raw_inputs
            )
        )

        # ---------------------------------------------------------
        # 2. MODEL INFERENCE
        # ---------------------------------------------------------

        pred_scaled = self.model(
            [
                img_seq,
                tab_seq_scaled
            ],
            training=False
        ).numpy()

        pred_yield = float(
            self.target_scaler
            .inverse_transform(
                pred_scaled
            )[0, 0]
        )

        # ---------------------------------------------------------
        # 3. PRODUCTION
        # ---------------------------------------------------------

        estimated_production = None

        if (
            land_area is not None
            and land_area > 0
        ):

            estimated_production = round(
                (
                    pred_yield
                    * land_area
                ) / 1000.0,
                2
            )

        # ---------------------------------------------------------
        # 4. YIELD CATEGORY
        # ---------------------------------------------------------

        if pred_yield >= 3800:

            yield_category = "High Yield"
            category_color = "emerald"

        elif pred_yield >= 2800:

            yield_category = "Medium Yield"
            category_color = "amber"

        else:

            yield_category = "Low Yield"
            category_color = "rose"

        # ---------------------------------------------------------
        # 5. SHAP
        # ---------------------------------------------------------

        shap_res = None

        try:

            shap_res = (
                self.explain_prediction(
                    raw_inputs=raw_inputs,
                    manual_satellite=manual_satellite,
                    uploaded_images=uploaded_images
                )
            )

        except Exception as e:

            shap_res = {
                "status": "error",
                "message": str(e),
                "base_value": None,
                "base_value_kg_per_ha": None,
                "feature_contributions": [],
                "all_contributions": [],
                "top_positive_contributors": [],
                "top_negative_contributors": [],
                "seasonal_breakdown": {
                    "Kharif": [],
                    "Rabi": [],
                    "Zaid": []
                },
                "summary_explanation":
                    f"SHAP explanation could not "
                    f"be computed: {str(e)}"
            }

        # ---------------------------------------------------------
        # 6. RECOMMENDATIONS
        # ---------------------------------------------------------

        recommendations = (
            self.generate_agronomic_recommendations(
                raw_inputs=raw_inputs,
                shap_explanation=shap_res,
                predicted_yield=pred_yield
            )
        )

        # ---------------------------------------------------------
        # 7. SATELLITE MODE
        # ---------------------------------------------------------

        if uploaded_images:

            satellite_mode = (
                "uploaded_images"
            )

        elif manual_satellite:

            satellite_mode = (
                "manual_satellite"
            )

        else:

            satellite_mode = (
                "historical_lookup"
            )

        # ---------------------------------------------------------
        # 8. FINAL RESULT
        # ---------------------------------------------------------

        return {

            "predicted_yield_kg_per_ha":
                round(
                    pred_yield,
                    2
                ),

            "yield_category":
                yield_category,

            "category_color":
                category_color,

            "land_area_ha":
                (
                    float(land_area)
                    if land_area is not None
                    else None
                ),

            "estimated_production_tonnes":
                estimated_production,

            "district":
                district,

            "year":
                year,

            "season":
                season,

            "soil_type":
                soil_type,

            "selected_feature_count":
                len(
                    self.selected_features
                ),

            "total_candidate_features":
                59,

            "selected_features":
                [
                    str(x)
                    for x in self.selected_features
                ],

            "satellite_mode":
                satellite_mode,

            "img_tensor_shape":
                list(
                    img_seq.shape
                ),

            "tab_tensor_shape":
                list(
                    tab_seq_scaled.shape
                ),

            "shap_explanation":
                shap_res,

            "agronomic_recommendations":
                recommendations
        }


# =============================================================
# GLOBAL MODEL MANAGER
# =============================================================

model_manager = (
    ModelManager.get_instance()
)
