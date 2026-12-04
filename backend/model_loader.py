"""Loads trusted artifacts once and reports their status honestly."""
import os
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("AZRAA_MODELS_DIR", ROOT / "models"))
FILES = {"decision_tree": "decision_tree.pkl", "random_forest": "random_forest.pkl",
         "cnn": "cnn_model.keras", "label_encoder": "label_encoder.pkl"}
NAMES = {"decision_tree": "Tuned Decision Tree", "random_forest": "Random Forest",
         "cnn": "Convolutional Neural Network"}


class Registry:
    def __init__(self):
        self.obj, self.errors, self.classes = {}, {}, []

    def load(self):
        for key, fn in FILES.items():
            p = MODELS_DIR / fn
            if not p.exists():
                self.errors[key] = f"Missing file: {fn}"
                continue
            try:
                if fn.endswith(".keras"):
                    import tensorflow as tf
                    self.obj[key] = tf.keras.models.load_model(p, compile=False)
                else:
                    self.obj[key] = joblib.load(p)
                    n = getattr(self.obj[key], "n_features_in_", None)
                    if key in ("decision_tree", "random_forest") and n not in (None, 372):
                        self.errors[key] = f"{fn} expects {n} features; the pipeline produces 372"
                        self.obj.pop(key)
            except Exception as e:  # incompatible versions, corrupt file
                self.errors[key] = f"{fn} failed to load: {type(e).__name__}: {e}"
        le = self.obj.get("label_encoder")
        if le is not None:
            self.classes = [str(c) for c in le.classes_]
            cnn = self.obj.get("cnn")
            if cnn is not None and cnn.output_shape[-1] != len(self.classes):
                self.errors["cnn"] = (f"CNN outputs {cnn.output_shape[-1]} classes, "
                                      f"encoder has {len(self.classes)}")
                self.obj.pop("cnn")
        return self

    def available(self, key):
        return key in self.obj and "label_encoder" in self.obj

    def status(self):
        out = {}
        for k, name in NAMES.items():
            ok = self.available(k)
            err = None if ok else (self.errors.get(k) or self.errors.get("label_encoder"))
            out[k] = {"name": name, "available": ok, "error": err}
        return out


registry = Registry()
