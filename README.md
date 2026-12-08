# Mango Ripeness Predictor — Streamlit

This project serves the supplied Keras model and its fitted preprocessing artifacts in a Streamlit app.

## Files

- `app.py` — Streamlit interface and inference code
- `mango_model.keras` — trained neural network
- `mango_scaler.pkl` — fitted StandardScaler
- `mango_encoder.pkl` — fitted LabelEncoder
- `requirements.txt` — Python dependencies
- `.python-version` — requests Python 3.11 for deployment

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload all files in this folder to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository and branch.
5. Set the main file path to `app.py`.
6. Deploy.

Keep the three model artifact files in the same folder as `app.py`.

## Important: verify image preprocessing

The saved scaler expects 8,100 features, consistent with a flattened 90 × 90 image.
This starter app therefore converts uploads to grayscale, resizes to 90 × 90, flattens
the pixels, and calls the saved scaler before inference.

The ZIP supplied for this deployment contained only the model, scaler, and label
encoder — not the training notebook, source code, or dataset. So the exact training
preprocessing could not be confirmed. Before presenting predictions as reliable,
check your original training code for:
- whether images were grayscale or RGB;
- the resize dimensions and interpolation method;
- whether pixel values were divided by 255 or otherwise normalized;
- whether the scaler was fitted before or after any normalization.

The app is a deployment starter, not proof that the preprocessing assumption matches
the training pipeline. Validate it with sample images from the original test set.
