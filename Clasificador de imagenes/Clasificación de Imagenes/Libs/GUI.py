"""
Fashion-MNIST Streamlit Demo (beautiful UI)
Path suggestion: /Users/tranvantien/anaconda_projects/Chapter3_NN/FashionMNIST_Streamlit_App.py

Requires your local NN stack (Model.py, Dense.py, Activation.py, Optimization.py, Loss.py, Accuracy.py)
plus your saved weights file: MNIST_fashion.parms
"""

import os
import io
import time
import typing as t

import numpy as np
import cv2
import streamlit as st

# === Your local modules ===
# Assumes they are importable in PYTHONPATH or cwd
import MNIST_data as dataset  # type: ignore
import Activation as activation  # type: ignore
import Dense as layer  # type: ignore
import Optimizer as optimization  # type: ignore
import Model as NNModel  # type: ignore
import Loss as loss_function  # unused here but kept for completeness
import Accuracy as accuracy  # type: ignore

# ----------------------------
# Configuration
# ----------------------------
BASE_DIR = "/Users/tranvantien/anaconda_projects/Chapter3_NN"
MODEL_FILE = os.path.join(BASE_DIR, "MNIST_fashion.parms")

# Keep original label list to match your training mapping
LABELS: t.List[str] = [
    "Pull",                 # 0
    "Jean",                 # 1
    "Pull with long arm",   # 2
    "Dress",                # 3
    "Men Jacket",           # 4
    "High heels",           # 5
    "Women shirts",         # 6
    "Men shoe",             # 7
    "Women handbag",        # 8
    "Boots",                # 9
]

# ----------------------------
# Streamlit page setup
# ----------------------------
st.set_page_config(
    page_title="Fashion-MNIST Classifier",
    page_icon="👗",
    layout="centered",
)

# Simple CSS polish
st.markdown(
    """
    <style>
    .small-note { color: #6c757d; font-size: 0.9rem; }
    .prob-row { font-variant-numeric: tabular-nums; }
    .center { text-align: center; }
    .foot { color:#6c757d; font-size:0.85rem; margin-top: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("👗 Fashion‑MNIST Classifier — ANN")
st.write(
    "Upload an image of a Fashion‑MNIST style item (28×28, grayscale or RGB). "
    "The app pre-processes it and runs your local trained model."
)

with st.sidebar:
    st.header("⚙️ Options")
    resize_mode = st.selectbox(
        "Resize mode",
        ("INTER_AREA", "INTER_LINEAR", "INTER_CUBIC"),
        help="Interpolation when scaling your image to 28×28.",
    )
    do_center_crop = st.checkbox("Center crop to square before resize", value=True)
    invert_colors = st.checkbox("Invert colors (white digit on black)", value=False)
    show_topk = st.slider("Top‑K predictions", min_value=1, max_value=10, value=3)
    st.divider()
    st.caption("Model file: " + os.path.basename(MODEL_FILE))

# ----------------------------
# Utilities
# ----------------------------
_cv2_interp_map = {
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
}

def _softmax(x: np.ndarray) -> np.ndarray:
    # x: (N, C)
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=1, keepdims=True)


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise ValueError("Unsupported image shape: %r" % (img.shape,))


def _center_crop_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h == w:
        return img
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return img[y0:y0 + side, x0:x0 + side]


def preprocess_for_model(img: np.ndarray,
                         resize_mode: str = "INTER_AREA",
                         do_center_crop: bool = True,
                         invert_colors: bool = False) -> np.ndarray:
    """Return a batch array shape (1, 784) scaled to [-1, 1]."""
    img = _ensure_gray(img)
    if do_center_crop:
        img = _center_crop_to_square(img)
    img = cv2.resize(img, (28, 28), interpolation=_cv2_interp_map[resize_mode])
    if invert_colors:
        img = 255 - img
    # Expand to (1,H,W) then use your dataset utils
    X = np.expand_dims(img, 0)
    try:
        X = dataset.scale(X, -1, 1)
    except Exception:
        # Fallback scaling if your helper is unavailable
        X = X.astype(np.float32)
        X = (X / 127.5) - 1.0
    X = dataset.flatten(X)
    return X


@st.cache_resource(show_spinner=False)
def load_model(model_file: str = MODEL_FILE) -> NNModel.Model:
    model = NNModel.Model()
    # Architecture must match the one used during training
    # You can tweak hidden size here if your weights differ
    model.add(layer.Layer_Dense_Regularization(28 * 28, 128))
    model.add(activation.Activation_ReLU())
    model.add(layer.Layer_Dense_Regularization(128, 128))
    model.add(activation.Activation_ReLU())
    model.add(layer.Layer_Dense_Regularization(128, 10))
    model.add(activation.Activation_Linear())
    model.set(
        loss=activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
        optimizer=optimization.Optimizer_Adam(learning_rate=0.01, decay=1e-4),
        accuracy=accuracy.Accuracy_Categorical(),
    )
    model.finalize()
    if not os.path.exists(model_file):
        raise FileNotFoundError(
            f"Weights file not found: {model_file}. Please update MODEL_FILE."
        )
    model.load_parameters(model_file)
    return model


# ----------------------------
# Inference Helpers
# ----------------------------

def predict(model: NNModel.Model, X: np.ndarray) -> t.Tuple[int, np.ndarray]:
    """Returns (pred_idx, prob_vec)."""
    logits = model.forward(X)  # shape (1,10)
    # Ensure probabilities
    probs = _softmax(logits)
    pred_idx = int(np.argmax(probs, axis=1)[0])
    return pred_idx, probs[0]


def render_topk(probs: np.ndarray, k: int = 3):
    k = min(k, len(probs))
    top_idx = np.argsort(-probs)[:k]
    st.subheader("Top‑K Predictions")
    for rank, idx in enumerate(top_idx, start=1):
        st.markdown(
            f"<div class='prob-row'>#{rank}: <b>{LABELS[idx]}</b> — "
            f"{probs[idx]*100:.2f}%</div>",
            unsafe_allow_html=True,
        )


# ----------------------------
# Demo sample (optional)
# ----------------------------
with st.expander("Try a built‑in sample image"):
    colA, colB = st.columns([1, 2], vertical_alignment="center")
    with colA:
        sample_path = os.path.join(BASE_DIR, "Fashion_Mnist_Images", "test", "0", "0001.png")
        st.caption("Sample path:")
        st.code(sample_path, language="text")
        use_sample = st.button("Use sample")
    with colB:
        if os.path.exists(sample_path):
            st.image(sample_path, caption="Sample preview", width=160)
        else:
            st.info("Sample file not found on disk. You can still upload your own image.")

# ----------------------------
# Upload section
# ----------------------------
uploaded = st.file_uploader("Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"]) or ("__SAMPLE__" if 'use_sample' in locals() and use_sample else None)

if uploaded is not None:
    # Load model once
    with st.spinner("Loading model…"):
        model = load_model(MODEL_FILE)

    # Read bytes
    if uploaded == "__SAMPLE__":
        with open(sample_path, "rb") as f:
            raw_bytes = f.read()
        display_bytes = raw_bytes
    else:
        raw_bytes = uploaded.getvalue()
        display_bytes = raw_bytes

    # Decode via OpenCV
    file_arr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(file_arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        st.error("Could not decode the image. Please try another file.")
        st.stop()

    # Show original
    st.image(io.BytesIO(display_bytes), caption="Uploaded image", width=180)

    # Preprocess
    X = preprocess_for_model(img, resize_mode, do_center_crop, invert_colors)

    # Predict
    t0 = time.time()
    pred_idx, prob_vec = predict(model, X)
    dt = (time.time() - t0) * 1000

    st.success(f"Prediction: **{LABELS[pred_idx]}**")
    st.caption(f"Latency: {dt:.2f} ms")

    # Show Top‑K
    render_topk(prob_vec, show_topk)

    # Also show processed 28×28 image for transparency
    proc_img = X.reshape(28, 28)
    proc_img_vis = ((proc_img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    st.image(proc_img_vis, caption="Model input (28×28)", width=180, clamp=True)

else:
    st.info("Upload an image or try the built‑in sample above.")

st.markdown("<div class='foot'>Tip: ensure your labels order matches the mapping used during training.</div>", unsafe_allow_html=True)
