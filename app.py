import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = "scratch_cnn.keras"
PREPROCESS_PATH = "preprocessing.npz"
IMG_SIZE = (32, 32)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CLASS_EMOJI = ["✈️", "🚗", "🐦", "🐱", "🦌", "🐶", "🐸", "🐴", "🚢", "🚚"]

st.set_page_config(page_title="CIFAR-10 CNN Classifier", page_icon="🖼️", layout="centered")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; max-width: 880px;}
    .result-card {
        border-radius: 16px; padding: 1.4rem 1.6rem; text-align: center;
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%); color: white;
    }
    .result-card .emoji {font-size: 3.2rem; line-height: 1.1;}
    .result-card .label {font-size: 2rem; font-weight: 700; text-transform: capitalize;}
    .result-card .conf {font-size: 1.1rem; opacity: 0.92;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_preprocessing():
    data = np.load(PREPROCESS_PATH)
    # Saved arrays may have shape (1, 1, 1, 3); flatten to (1, 1, 3) so that
    # an image of shape (32, 32, 3) stays 3-D after standardization.
    mean = data["mean"].astype(np.float32).reshape(1, 1, -1)
    std = data["std"].astype(np.float32).reshape(1, 1, -1)
    return mean, std


def preprocess(image: Image.Image, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Same preprocessing used in training: resize -> scale -> standardize."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMG_SIZE, Image.LANCZOS)
    x = np.asarray(image, dtype=np.float32)

    # Mean on a 0-1 scale means training images were divided by 255.
    if float(np.max(mean)) <= 1.5:
        x = x / 255.0

    x = (x - mean) / (std + 1e-7)
    return np.expand_dims(x, axis=0)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write(
        "A convolutional neural network trained from scratch on the "
        "**CIFAR-10** dataset (60,000 images, 10 classes)."
    )
    st.subheader("Classes")
    st.write("  \n".join(f"{e} {n}" for e, n in zip(CLASS_EMOJI, CLASS_NAMES)))
    st.info(
        "The model was trained on tiny 32×32 images. It works best on simple, "
        "centered pictures of these 10 object types."
    )

# ---------- Main ----------
st.title("🖼️ CIFAR-10 Image Classifier")
st.write("Upload an image and the CNN will predict which of the 10 classes it belongs to.")

try:
    model = load_model()
    mean, std = load_preprocessing()
except Exception as e:
    st.error(f"Could not load the model or preprocessing file: {e}")
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "webp"])

if uploaded is None:
    st.caption("Supported formats: PNG, JPG, JPEG, WEBP")
else:
    image = Image.open(uploaded)

    with st.spinner("Classifying..."):
        x = preprocess(image, mean, std)
        probs = model.predict(x, verbose=0)[0]

    # In case the model outputs logits instead of probabilities
    if not np.isclose(probs.sum(), 1.0, atol=1e-3) or probs.min() < 0:
        probs = tf.nn.softmax(probs).numpy()

    top = int(np.argmax(probs))
    conf = float(probs[top]) * 100

    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        st.image(image, caption="Uploaded image", width=300)
    with col2:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="emoji">{CLASS_EMOJI[top]}</div>
                <div class="label">{CLASS_NAMES[top]}</div>
                <div class="conf">Confidence: {conf:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.caption("Model input (resized to 32×32):")
        st.image(image.convert("RGB").resize(IMG_SIZE, Image.LANCZOS), width=96)

    if conf < 50:
        st.warning("Low confidence: this image may look different from the CIFAR-10 training data.")

    st.subheader("Confidence per class")
    df = pd.DataFrame(
        {"Class": [f"{e} {n}" for e, n in zip(CLASS_EMOJI, CLASS_NAMES)],
         "Confidence (%)": probs * 100}
    ).sort_values("Confidence (%)", ascending=False)
    st.bar_chart(df, x="Class", y="Confidence (%)", horizontal=True, sort=False)
