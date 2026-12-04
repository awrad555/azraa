import time
import numpy as np
from model_loader import registry, NAMES
from preprocessing import classical_features, cnn_tensor, load_rgb

LOW_SCORE = 0.60  # heuristic display threshold, not a validated OOD detector


def pretty(label: str) -> dict:
    plant, _, disease = label.partition("___")
    plant = plant.replace("_", " ").strip()
    disease = disease.replace("_", " ").strip()
    return {"raw": label, "plant": plant, "condition": disease or "unspecified",
            "healthy": "healthy" in disease.lower()}


def run(key: str, data: bytes) -> dict:
    if not registry.available(key):
        raise RuntimeError(registry.status()[key]["error"] or "Model unavailable")
    le = registry.obj["label_encoder"]
    t0 = time.perf_counter()
    if key == "cnn":
        probs = registry.obj["cnn"].predict(cnn_tensor(data), verbose=0)[0]
        labels = le.inverse_transform(np.arange(len(probs)))
    else:
        est = registry.obj[key]
        probs = est.predict_proba(classical_features(load_rgb(data)))[0]
        cls = np.asarray(est.classes_)  # preserve estimator column order
        labels = le.inverse_transform(cls.astype(int)) if cls.dtype.kind in "iu" else cls
    ms = (time.perf_counter() - t0) * 1000
    order = np.argsort(probs)[::-1][:3]
    top = [{**pretty(str(labels[i])), "score": float(probs[i])} for i in order]
    return {"model": key, "model_name": NAMES[key], "prediction": top[0], "top3": top,
            "score": top[0]["score"], "inference_ms": round(ms, 1),
            "low_score": top[0]["score"] < LOW_SCORE}
