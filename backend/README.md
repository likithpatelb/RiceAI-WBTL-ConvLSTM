# PaddyScope backend

Run with the project TensorFlow environment:

```bash
../tf_env/bin/python -m pip install -r requirements.txt
../tf_env/bin/python -m uvicorn app.main:app --reload --port 8000
```

The API works in clearly labelled guidance mode until `models/deployment_artifacts.joblib` is exported from the final training run. Module 5 now exports that bundle automatically whenever it saves a new best WBTL-ConvLSTM checkpoint. The bundle contains the tabular and target scalers plus the satellite-channel mean and standard deviation used by that exact model checkpoint.

## Versioned models

V1 is the untouched paper model. The API reads `models/registry.json`, then
loads each version's model, preprocessing artifacts, and metadata separately.
The web form is generated from the selected version's `input_fields` metadata.

To train the separate extended agricultural V2 model (without overwriting V1):

```bash
../tf_env/bin/python ../notebooks/train_wbtl_convlstm_v2.py
```

The V2 trainer writes only to `results/v2/` and `models/v2/`. After successful
training it registers V2 in `models/registry.json`; restart the backend and V2
will appear in the website's Model version selector.
