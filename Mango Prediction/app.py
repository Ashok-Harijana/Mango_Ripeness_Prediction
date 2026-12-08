import streamlit as st
import numpy as np
import joblib
import joblib
print("Joblib version:", joblib.__version__)
from PIL import Image
from tensorflow import keras
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Mango Ripeness Predictor",
    page_icon="🥭",
    layout="centered",
)

@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(BASE_DIR / "mango_model.keras", compile=False)
    scaler = joblib.load(BASE_DIR / "mango_scaler.pkl")
    encoder = joblib.load(BASE_DIR / "mango_encoder.pkl")
    return model, scaler, encoder

st.title("🥭 Mango Ripeness Predictor")
st.write("Upload a mango image to classify it as **Ripe**, **Unripe**, or **Rotten**.")

with st.expander("Important preprocessing note"):
    st.write(
        "This app currently converts the uploaded image to grayscale, resizes it "
        "to 90 × 90 pixels, flattens it to 8,100 features, and applies the saved "
        "StandardScaler. This matches the scaler's 8,100-feature input shape. "
        "Confirm that the same grayscale conversion, resize method, and pixel "
        "normalization were used when training the model. If training used a "
        "different preprocessing pipeline, update this section before relying "
        "on predictions."
    )

uploaded_file = st.file_uploader(
    "Choose a mango image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded mango image", use_container_width=True)

        if st.button("Predict mango condition", type="primary"):
            with st.spinner("Analyzing image..."):
                model, scaler, encoder = load_artifacts()

                # Assumption based on the saved scaler expecting 8,100 features:
                # 90 x 90 grayscale pixels, flattened into one feature vector.
                processed = image.convert("L").resize((90, 90))
                features = np.asarray(processed, dtype=np.float32).reshape(1, -1)

                # Apply the same fitted scaler used during model training.
                features_scaled = scaler.transform(features)
                probabilities = model.predict(features_scaled, verbose=0)[0]

                predicted_index = int(np.argmax(probabilities))
                predicted_label = encoder.inverse_transform(
                    np.array([predicted_index])
                )[0]

            st.subheader(f"Prediction: {predicted_label}")
            st.write("Model confidence scores:")
            for label, score in zip(encoder.classes_, probabilities):
                st.write(f"**{label}:** {score * 100:.2f}%")
                st.progress(float(np.clip(score, 0.0, 1.0)))

            st.caption(
                "This is an educational model output, not a food-safety assessment. "
                "Check the fruit directly before consuming it."
            )

    except Exception as error:
        st.error(f"Could not process this image: {error}")
        st.info(
            "Check that the model, scaler, and encoder files are present and that "
            "the app's image preprocessing matches the training pipeline."
        )
else:
    st.info("Upload a clear mango image to get started.")
