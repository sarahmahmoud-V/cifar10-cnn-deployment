import numpy as np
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

st.set_page_config(page_title="CIFAR-10 CNN Classifier", page_icon="🖼️", layout="centered")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_preprocessing():
    data = np.load(PREPROCESS_PATH)
    return data["mean"].astype(np.float32), data["std"].astype(np.float32)


def preprocess(image: Image.Image, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Same preprocessing used in training: resize -> standardize with train mean/std."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMG_SIZE, Image.LANCZOS)
    x = np.asarray(image, dtype=np.float32)

    # If the saved mean is on a 0-1 scale, the training data was divided by 255.
    # If it is on a 0-255 scale, the data was used as-is.
    if float(np.max(mean)) <= 1.5:
        x = x / 255.0

    x = (x - mean) / (std + 1e-7)
    return np.expand_dims(x, axis=0)


st.title("🖼️ CIFAR-10 Image Classifier")
st.write(
    "ارفع صورة وهيقولك الـ CNN شايفها تابعة لأنهي Class من الـ 10 Classes: "
    + ", ".join(CLASS_NAMES)
    + "."
)

try:
    model = load_model()
    mean, std = load_preprocessing()
except Exception as e:
    st.error(f"حصلت مشكلة في تحميل الملفات (المودل أو preprocessing): {e}")
    st.stop()

uploaded = st.file_uploader("اختار صورة", type=["png", "jpg", "jpeg", "webp"])

if uploaded is not None:
    image = Image.open(uploaded)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("الصورة الأصلية")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("بعد التصغير 32×32")
        st.image(image.convert("RGB").resize(IMG_SIZE, Image.LANCZOS),
                 width=160)

    x = preprocess(image, mean, std)
    probs = model.predict(x, verbose=0)[0]

    # In case the model outputs logits instead of probabilities
    if not np.isclose(probs.sum(), 1.0, atol=1e-3) or probs.min() < 0:
        probs = tf.nn.softmax(probs).numpy()

    top = int(np.argmax(probs))
    st.success(f"التوقع: **{CLASS_NAMES[top]}**  —  Confidence: **{probs[top] * 100:.2f}%**")

    st.subheader("Confidence لكل Class")
    order = np.argsort(probs)[::-1]
    for i in order:
        st.write(f"{CLASS_NAMES[i]}: {probs[i] * 100:.2f}%")
        st.progress(float(probs[i]))

st.caption(
    "ملحوظة: المودل متدرب على صور CIFAR-10 الصغيرة (32×32)، "
    "فممكن النتائج تكون أقل دقة مع الصور الفوتوغرافية العادية."
)
