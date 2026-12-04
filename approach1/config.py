"""Shared paths and hyper-parameters for the ACCIDENT pipeline."""
import os
from pathlib import Path

try:  # python.org builds on macOS ship without a CA bundle -> weight downloads fail
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ACCIDENT"
WORK = ROOT / "work"
FRAMES = WORK / "frames"          # frames/<clip_id>/000123.jpg + meta.npz
KEYFRAMES = WORK / "keyframes"    # full-res frame at the GT accident time (for YOLO training)
FEATS = WORK / "features"         # features/<clip_id>.npy  (T, C, gh, gw) fp16
MODELS = WORK / "models"
RESULTS = WORK / "results"
INDEX = WORK / "index.csv"
WEIGHTS = ROOT / "weights"

CLASSES = ["single", "t-bone", "rear-end", "sideswipe", "head-on"]
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}

# ---- frame sampling -------------------------------------------------------
SAMPLE_FPS = 4.0                  # frames per second kept from each clip
FRAME_H, FRAME_W = 180, 320       # stored frame size (16:9)
KEYFRAME_MAX_W = 1280             # full-res accident frame is downscaled to this width

# ---- CNN features ---------------------------------------------------------
FEAT_GRID = (3, 5)                # backbone feature map avg-pooled to this grid
# backbone -> (feature folder, channels)
BACKBONES = {
    "resnet18": (FEATS, 512),
    "dinov2": (WORK / "features_dinov2", 768),
}
FEAT_DIM = 512

# ---- YOLO -----------------------------------------------------------------
YOLO_WEIGHTS = "yolov8s.pt"
# COCO ids: person, bicycle, car, motorcycle, bus, truck
YOLO_CLASSES = [0, 1, 2, 3, 5, 7]

for d in (WORK, FRAMES, KEYFRAMES, MODELS, RESULTS, WEIGHTS, *(f for f, _ in BACKBONES.values())):
    d.mkdir(parents=True, exist_ok=True)
