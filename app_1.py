# app.py
# Streamlit app for Aerial Image Classifier (bird vs drone)
# Robust loading, clear diagnostics for channel mismatches, and safe preprocessing.

import streamlit as st
from pathlib import Path
from PIL import Image
import numpy as np
import traceback
import math
import os

st.set_page_config(page_title="Aerial Image Classifier", layout="wide")

# ---------- Project paths ----------
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_DIR = PROJECT_ROOT / "sample_images"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# Defaults
DEFAULT_IMG_SIZE = (128, 128)
CLASS_NAMES = ["bird", "drone"]

# ---------- Utilities ----------
def list_models():
    files = []
    files += sorted(MODELS_DIR.glob("*.h5"))
    files += sorted(MODELS_DIR.glob("*.keras"))
    files += sorted(MODELS_DIR.glob("*.tf"))
    return files


def save_uploaded_file(uploaded_file):
    target = PROJECT_ROOT / uploaded_file.name
    with open(target, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return target


# convert PIL image to numpy array matched to target channels
def pil_to_array(pil_img: Image.Image, target_h: int, target_w: int, target_c: int):
    # convert mode
    if target_c == 3:
        pil_img = pil_img.convert("RGB")
    elif target_c == 1:
        pil_img = pil_img.convert("L")
    else:
        pil_img = pil_img.convert("RGB")

    pil_img = pil_img.resize((target_w, target_h), Image.BILINEAR)
    arr = np.asarray(pil_img).astype("float32") / 255.0

    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)

    cur_c = arr.shape[-1]
    if cur_c != target_c:
        # 1 -> 3 replicate
        if cur_c == 1 and target_c == 3:
            arr = np.concatenate([arr, arr, arr], axis=-1)
        elif cur_c == 3 and target_c == 1:
            arr = np.mean(arr, axis=-1, keepdims=True)
        else:
            # general safe repeat or trim
            if cur_c < target_c:
                reps = int(math.ceil(target_c / cur_c))
                arr = np.tile(arr, (1, 1, reps))
                arr = arr[..., :target_c]
            else:
                arr = arr[..., :target_c]

    return arr


# ---------- TensorFlow lazy import helpers ----------
@st.cache_resource
def try_import_tf():
    try:
        import tensorflow as tf
        return tf, None
    except Exception as e:
        return None, f"TensorFlow import error: {type(e).__name__}: {e}\n{traceback.format_exc()}"


@st.cache_resource
def load_keras_model_cached(path: str):
    tf, imp_err = try_import_tf()
    if imp_err:
        return None, None, imp_err

    try:
        model = tf.keras.models.load_model(path, compile=False)
        try:
            in_shape = model.input_shape
        except Exception:
            in_shape = None
        meta = {"input_shape": in_shape}
        return model, meta, None
    except Exception as e:
        tb = traceback.format_exc()
        # Friendly hint for the common channel mismatch
        if "expected axis -1 of input shape to have value 3" in tb or "axis -1" in str(e):
            hint = (
                "Channel mismatch detected. The saved model appears to expect a different number of input channels "
                "(e.g. grayscale 1 vs RGB 3).\n\n"
                "Solutions:\n"
                " 1) Re-save the model from your training environment with an RGB input shape (H, W, 3) and place it in models/.\n"
                " 2) If you cannot retrain, convert the model in Colab by adapting the first conv kernel (I can provide a script).\n"
                "\nInclude the full traceback below when asking for help."
            )
            return None, None, f"{type(e).__name__}: {e}\n\n{hint}\n\nTraceback:\n{tb}"
        return None, None, f"{type(e).__name__}: {e}\n\nTraceback:\n{tb}"


def predict_with_model(model, pil_img: Image.Image):
    # Default target
    tgt_h, tgt_w, tgt_c = DEFAULT_IMG_SIZE[0], DEFAULT_IMG_SIZE[1], 3
    try:
        in_shape = model.input_shape
        if in_shape and len(in_shape) >= 4:
            if in_shape[1] is not None:
                tgt_h = int(in_shape[1])
            if in_shape[2] is not None:
                tgt_w = int(in_shape[2])
            if in_shape[-1] is not None:
                tgt_c = int(in_shape[-1])
    except Exception:
        pass

    arr = pil_to_array(pil_img, tgt_h, tgt_w, tgt_c)
    batch = np.expand_dims(arr, axis=0)

    preds = model.predict(batch)
    preds = np.array(preds).squeeze()

    if preds.ndim == 0:
        prob = float(preds)
        label = CLASS_NAMES[1] if prob > 0.5 else CLASS_NAMES[0]
        return label, prob
    else:
        idx = int(np.argmax(preds))
        prob = float(preds[idx])
        label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"class_{idx}"
        return label, prob


# ---------- Streamlit UI ----------
st.title("Aerial Image Classifier — Bird vs Drone")
col_model, col_predict = st.columns([1, 2])

with col_model:
    st.header("Model")
    st.write("Place your .h5/.keras files into the `models/` folder or upload one below.")

    available = list_models()
    model_choice = None
    if available:
        names = [p.name for p in available]
        sel = st.selectbox("Select model (models/)", names, index=0)
        model_choice = MODELS_DIR / sel
    else:
        st.info("No .h5/.keras files found in models/. Place one there or upload below.")

    uploaded = st.file_uploader("Upload model (.h5 or .keras)", type=["h5", "keras"])
    load_button = st.button("Load model")

    if "model_loaded" not in st.session_state:
        st.session_state.update({
            "model_loaded": False,
            "loaded_model_path": None,
            "loaded_model_err": None,
            "model_input_shape": None
        })

    if load_button:
        path_to_load = None
        if uploaded is not None:
            try:
                path_to_load = save_uploaded_file(uploaded)
                st.success(f"Saved uploaded model to: {path_to_load.name}")
            except Exception as e:
                st.error("Could not save uploaded model file:")
                st.text(f"{type(e).__name__}: {e}")
                path_to_load = None
        elif model_choice is not None:
            path_to_load = model_choice

        if path_to_load is None:
            st.warning("No model selected or uploaded.")
        else:
            st.info(f"Loading model from: {path_to_load}")
            model_obj, meta, err = load_keras_model_cached(str(path_to_load))
            if model_obj is None:
                st.session_state["model_loaded"] = False
                st.session_state["loaded_model_err"] = err
                st.session_state["loaded_model_path"] = None
                st.error("Model load failed. See details below.")
                st.text(err[:8000])
            else:
                st.session_state["model_loaded"] = True
                st.session_state["loaded_model_path"] = str(path_to_load)
                st.session_state["loaded_model_err"] = None
                st.session_state["model_input_shape"] = meta.get("input_shape")
                st.success("Model loaded and cached successfully.")
                try:
                    st.write("Detected model input_shape:", model_obj.input_shape)
                except Exception:
                    pass

    if st.session_state.get("model_loaded", False):
        st.success(f"Loaded model: {Path(st.session_state['loaded_model_path']).name}")
        if st.session_state.get("model_input_shape", None):
            st.write("Detected model input_shape:", st.session_state["model_input_shape"])
    elif st.session_state.get("loaded_model_err", None):
        st.error("Last model load error (truncated):")
        st.text(st.session_state.get("loaded_model_err")[:8000])
    else:
        st.info("No model loaded (click 'Load model' after selecting/uploading).")

with col_predict:
    st.header("Predict")
    uploaded_img = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"]) 
    sample_btn = st.button("Use sample image (first in sample_images/)")

    pil_img = None
    if sample_btn:
        sample_files = sorted([p for p in SAMPLE_DIR.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        if sample_files:
            pil_img = Image.open(sample_files[0])
            st.info(f"Loaded sample: {sample_files[0].name}")
        else:
            st.warning("No images in sample_images/. Add a JPG/PNG to test.")
    elif uploaded_img is not None:
        try:
            pil_img = Image.open(uploaded_img)
        except Exception as e:
            st.error("Could not open uploaded image.")
            st.text(f"{type(e).__name__}: {e}")
            pil_img = None

    if pil_img is None:
        st.info("Upload an image or use a sample image to test predictions.")
    else:
        st.image(pil_img, caption="Input image", use_container_width=True)

        if not st.session_state.get("model_loaded", False):
            st.warning("No model loaded — load one in the left panel first.")
        else:
            tf_mod, meta, err = load_keras_model_cached(st.session_state["loaded_model_path"])
            if tf_mod is None:
                st.error("Cached model could not be loaded; try re-loading the model.")
                st.text(err[:8000])
            else:
                try:
                    label, prob = predict_with_model(tf_mod, pil_img)
                    st.markdown("### Prediction")
                    st.write(f"**Label:** `{label}`")
                    st.write(f"**Confidence:** {prob:.4f}")
                    st.progress(min(max(int(prob * 100), 0), 100))
                    if prob > 0.9:
                        st.success("High confidence prediction.")
                    elif prob > 0.6:
                        st.info("Moderate confidence.")
                    elif prob > 0.4:
                        st.warning("Low confidence — model unsure.")
                    else:
                        st.info("Low prediction confidence.")
                except Exception as e:
                    st.error(f"Prediction error: {type(e).__name__}: {e}")
                    st.text(traceback.format_exc()[:8000])

st.markdown("---")
st.write("Tips:")
st.write("- Save your model from training with `input_shape=(H, W, 3)` so Streamlit can load it without a channel mismatch.")
st.write("- If you get a channel mismatch, re-save from training or ask for the conversion script to adapt kernels.")
st.write("- Put example images into `sample_images/` so the sample button works.")

