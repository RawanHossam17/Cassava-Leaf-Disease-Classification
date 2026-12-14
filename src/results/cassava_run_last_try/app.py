"""
Cassava Leaf Disease Classifier - web UI (Gradio)

Run:
    pip install -r requirements.txt
    MODEL_PATH=path/to/your_model.h5 IMG_SIZE=224 python app.py

Settings (environment variables):
    MODEL_PATH   .h5 / .keras / SavedModel dir (Keras), .pt / .pth (PyTorch full model or TorchScript), .onnx
    IMG_SIZE     input size the model was trained with (default 224)
    PREPROCESS   rescale  -> pixels / 255            (default)
                 mobilenet-> pixels / 127.5 - 1 (Keras MobileNetV2 preprocess_input)
                 imagenet -> pixels / 255, then ImageNet mean/std
                 none     -> raw 0-255 pixels (use when the model normalises internally)
    CLASS_ORDER  comma-separated class keys if your label order differs from Kaggle's
                 default: CBB,CBSD,CGM,CMD,Healthy
"""
import hashlib
import os

import numpy as np
import gradio as gr
from PIL import Image

MODEL_PATH = os.getenv("MODEL_PATH", "model.h5")
IMG_SIZE = int(os.getenv("IMG_SIZE", "256"))
PREPROCESS = os.getenv("PREPROCESS", "rescale").lower()
CLASS_ORDER = [c.strip() for c in os.getenv("CLASS_ORDER", "CBB,CBSD,CGM,CMD,Healthy").split(",")]

# ----------------------------------------------------------------------------
# Disease information (label index order follows the Kaggle competition)
# ----------------------------------------------------------------------------
DISEASES = {
    "CBB": {
        "name": "Cassava Bacterial Blight",
        "severity": "High",
        "color": "#B3261E",
        "about": "A bacterial infection that causes angular, water-soaked leaf spots, wilting and dieback of shoots.",
        "actions": [
            "Remove and burn infected plants; do not leave debris in the field.",
            "Plant cuttings only from healthy, disease-free stems.",
            "Disinfect tools between plants and rotate with non-host crops.",
        ],
    },
    "CBSD": {
        "name": "Cassava Brown Streak Disease",
        "severity": "High",
        "color": "#B3261E",
        "about": "A viral disease that causes yellow patches along leaf veins and brown streaks on stems. It can ruin the roots even when leaves look mild.",
        "actions": [
            "Uproot infected plants and report the outbreak to a local extension officer.",
            "Use certified, virus-free planting material and tolerant varieties.",
            "Control whiteflies, which spread the virus.",
        ],
    },
    "CGM": {
        "name": "Cassava Green Mottle",
        "severity": "Moderate",
        "color": "#B7791F",
        "about": "A viral disease that leaves a green and yellow mottled pattern on leaves, often with stunting and leaf distortion.",
        "actions": [
            "Remove infected plants early to limit spread.",
            "Use clean cuttings and keep fields free of weeds that host mites and insects.",
            "Monitor neighbouring plants for the same pattern over the next weeks.",
        ],
    },
    "CMD": {
        "name": "Cassava Mosaic Disease",
        "severity": "High",
        "color": "#B3261E",
        "about": "A whitefly-borne virus that causes pale yellow-green mosaic patterns, leaf curling and reduced leaf size. It is the most common cassava disease.",
        "actions": [
            "Rogue (uproot) infected plants and replace with resistant varieties.",
            "Plant only mosaic-free cuttings.",
            "Manage whitefly populations and avoid planting near infected fields.",
        ],
    },
    "Healthy": {
        "name": "Healthy leaf",
        "severity": "None",
        "color": "#2E7D4F",
        "about": "No visible signs of the four common cassava diseases in this image.",
        "actions": [
            "Keep scouting regularly, especially after rain or when whiteflies are active.",
            "Keep using clean planting material and good field hygiene.",
        ],
    },
}
CLASS_KEYS = [c for c in CLASS_ORDER if c in DISEASES]
CLASS_NAMES = [DISEASES[k]["name"] for k in CLASS_KEYS]


# ----------------------------------------------------------------------------
# Model loading (auto-detects framework from file type)
# ----------------------------------------------------------------------------
def load_model(path):
    """Return a function mapping a preprocessed HxWx3 float32 array to a 1-D score vector."""
    if not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()

    if ext in (".h5", ".keras") or os.path.isdir(path):
        import tensorflow as tf

        try:
            model = tf.keras.models.load_model(path, compile=False)
        except Exception as exc:
            # Model saved with a newer Keras than the one installed: older Dense
            # layers reject the extra "quantization_config" field. Drop it and retry.
            if "quantization_config" not in str(exc):
                raise
            Dense = tf.keras.layers.Dense
            orig = Dense.from_config.__func__
            Dense.from_config = classmethod(
                lambda cls, cfg: orig(cls, {k: v for k, v in cfg.items() if k != "quantization_config"})
            )
            model = tf.keras.models.load_model(path, compile=False)
        return lambda x: model.predict(x[None], verbose=0)[0]

    if ext in (".pt", ".pth"):
        import torch

        try:
            model = torch.jit.load(path, map_location="cpu")
        except Exception:
            model = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(model, dict):
            raise RuntimeError(
                "This file only contains weights (a state_dict). Build your model class in "
                "load_model() first, then call model.load_state_dict(...)."
            )
        model.eval()

        def run_torch(x):
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)[None])).float()
            with torch.no_grad():
                return model(t)[0].numpy()

        return run_torch

    if ext == ".onnx":
        import onnxruntime as ort

        sess = ort.InferenceSession(path)
        inp = sess.get_inputs()[0]
        channels_first = len(inp.shape) == 4 and inp.shape[1] == 3

        def run_onnx(x):
            arr = x.transpose(2, 0, 1)[None] if channels_first else x[None]
            return sess.run(None, {inp.name: arr.astype(np.float32)})[0][0]

        return run_onnx

    raise RuntimeError(f"Unsupported model file type: {ext}")


try:
    PREDICT = load_model(MODEL_PATH)
    LOAD_ERROR = None
except Exception as exc:  # keep the UI alive so the error is visible
    PREDICT, LOAD_ERROR = None, str(exc)


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    x = np.asarray(img, dtype=np.float32)
    if PREPROCESS == "mobilenet":  # Keras mobilenet_v2.preprocess_input: scale to [-1, 1]
        x = x / 127.5 - 1.0
    if PREPROCESS in ("rescale", "imagenet"):
        x /= 255.0
    if PREPROCESS == "imagenet":
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return x


def to_probs(scores) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.min() < 0 or abs(s.sum() - 1.0) > 1e-3:  # logits -> softmax
        e = np.exp(s - s.max())
        s = e / e.sum()
    return s


def demo_probs(img: Image.Image) -> np.ndarray:
    """Placeholder scores so the interface can be tried without a model. NOT a real prediction."""
    seed = int(hashlib.md5(img.tobytes()).hexdigest()[:8], 16)
    e = np.exp(np.random.default_rng(seed).normal(size=len(CLASS_KEYS)) * 1.5)
    return e / e.sum()


def result_card(key, conf):
    d = DISEASES[key]
    actions = "".join(f"<li>{a}</li>" for a in d["actions"])
    return f"""
<div class="cl-card" style="border-left-color:{d['color']}">
  <div class="cl-head">
    <div class="cl-name">{d['name']}</div>
    <div class="cl-badge" style="background:{d['color']}">{conf:.0%} confident</div>
  </div>
  <p class="cl-about">{d['about']}</p>
  <div class="cl-sub">Severity: <b>{d['severity']}</b></div>
  <div class="cl-sub">What to do next</div>
  <ul>{actions}</ul>
</div>"""


def status_note(message):
    return f'<div class="cl-note">{message}</div>'


def classify(image):
    if image is None:
        return None, status_note("Upload a photo of a cassava leaf to get a diagnosis.")
    img = Image.fromarray(image) if isinstance(image, np.ndarray) else image

    if PREDICT is None:
        probs = demo_probs(img)
        prefix = (
            f"Model could not be loaded: {LOAD_ERROR}. " if LOAD_ERROR
            else f"No model found at <code>{MODEL_PATH}</code>. "
        )
        note = status_note(prefix + "These results are placeholders for previewing the layout, not a diagnosis.")
    else:
        try:
            probs = to_probs(PREDICT(preprocess(img)))
        except Exception as exc:
            return None, status_note(f"Prediction failed: {exc}")
        if len(probs) != len(CLASS_KEYS):
            return None, status_note(
                f"The model returned {len(probs)} scores but {len(CLASS_KEYS)} classes are configured. Check CLASS_ORDER."
            )
        note = ""

    scores = {name: float(p) for name, p in zip(CLASS_NAMES, probs)}
    top = int(np.argmax(probs))
    return scores, note + result_card(CLASS_KEYS[top], float(probs[top]))


# ----------------------------------------------------------------------------
# Interface
# ----------------------------------------------------------------------------
CSS = """
.gradio-container { max-width: 1040px !important; }
.cl-title { font-size: 1.9rem; font-weight: 700; color: #1F4D3A; margin: 0.4rem 0 0.2rem; }
.cl-lede { color: #4B5B52; margin: 0 0 1rem; max-width: 62ch; }
.cl-card { border: 1px solid #D7E0D9; border-left: 6px solid #2E7D4F; border-radius: 10px; padding: 16px 18px; background: var(--background-fill-primary); }
.cl-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
.cl-name { font-size: 1.25rem; font-weight: 700; }
.cl-badge { color: #fff; font-size: 0.85rem; padding: 3px 10px; border-radius: 999px; }
.cl-about { margin: 10px 0; line-height: 1.5; }
.cl-sub { margin-top: 8px; font-size: 0.9rem; opacity: 0.85; }
.cl-card ul { margin: 6px 0 0 18px; line-height: 1.55; }
.cl-note { background: #FFF4D6; color: #5A4300; border: 1px solid #E8D18A; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; font-size: 0.92rem; }
.cl-foot { color: #6B7A71; font-size: 0.85rem; margin-top: 10px; }
"""

theme = gr.themes.Soft(
    primary_hue="green",
    neutral_hue="stone",
    font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "sans-serif"],
)

with gr.Blocks(theme=theme, css=CSS, title="Cassava Leaf Doctor") as demo:
    gr.HTML(
        '<div class="cl-title">Cassava Leaf Doctor</div>'
        '<p class="cl-lede">Take or upload a close-up photo of a single cassava leaf. '
        "The model checks it for bacterial blight, brown streak, green mottle, mosaic disease, or a healthy leaf.</p>"
    )
    with gr.Row():
        with gr.Column(scale=1):
            image = gr.Image(label="Leaf photo", type="pil", sources=["upload", "webcam", "clipboard"], height=360)
            with gr.Row():
                clear = gr.ClearButton(value="Clear")
                run = gr.Button("Diagnose leaf", variant="primary")
        with gr.Column(scale=1):
            card = gr.HTML(status_note("Upload a photo of a cassava leaf to get a diagnosis."))
            label = gr.Label(label="Probability for each class", num_top_classes=len(CLASS_KEYS))

    gr.HTML(
        '<div class="cl-foot">For best results, photograph one leaf in daylight, filling most of the frame. '
        "This tool supports scouting decisions and does not replace advice from an agricultural extension officer.</div>"
    )

    run.click(classify, inputs=image, outputs=[label, card])
    image.upload(classify, inputs=image, outputs=[label, card])
    clear.add([image, label])

if __name__ == "__main__":
    demo.launch()