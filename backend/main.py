import csv, io, os, sys
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool
import numpy, sklearn

sys.path.insert(0, str(Path(__file__).parent))
from model_loader import registry, ROOT, NAMES
import inference

MAX_BYTES = int(os.environ.get("AZRAA_MAX_UPLOAD_MB", 8)) * 1024 * 1024
app = FastAPI(title="Azra'a API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("AZRAA_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])
registry.load()


async def read_image(f: UploadFile) -> bytes:
    data = await f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image exceeds {MAX_BYTES // 1048576} MB.")
    try:
        im = Image.open(io.BytesIO(data)); fmt = im.format; im.verify()
    except Exception:
        raise HTTPException(415, "File is not a readable image.")
    if fmt not in ("JPEG", "PNG"):
        raise HTTPException(415, "Only JPEG and PNG images are supported.")
    return data  # held in memory only, never written to disk


@app.get("/api/health")
def health():
    st = registry.status()
    return {"ok": True, "inference_ready": any(v["available"] for v in st.values()), "models": st,
            "versions": {"scikit-learn": sklearn.__version__, "numpy": numpy.__version__}}


@app.get("/api/models")
def models():
    return registry.status()


@app.get("/api/classes")
def classes():
    return {"count": len(registry.classes), "available": bool(registry.classes),
            "classes": [inference.pretty(c) for c in registry.classes]}


@app.get("/api/dataset")
def dataset():
    # Only figures stated in the project brief; the rest needs the notebook export.
    return {"original_images": 54305, "num_classes": 38,
            "split": {"train": 0.70, "val": 0.15, "test": 0.15},
            "cleaned_images": 54284,
            "note": "Cleaned count and per-class counts require the notebook export."}


def read_csv(name):
    p = ROOT / "data" / "metrics" / name
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@app.get("/api/metrics")
def metrics():
    comp = read_csv("model_training_comparison.csv")
    rec = {"test_accuracy": {"Random Forest": 80.97, "CNN": 73.89, "Decision Tree": 52.72},
           "random_forest_macro": {"precision": 83.04, "recall": 72.50, "f1": 74.61}}
    return {"source": "Computed results (exported file)" if comp else "Recorded experiment results",
            "comparison": comp, "cnn_history": read_csv("cnn_training_history.csv"),
            "dt_tuning": read_csv("decision_tree_tuning_results.csv"),
            "recorded": None if comp else rec}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str = Form("random_forest")):
    if model not in NAMES:
        raise HTTPException(400, "Unknown model.")
    data = await read_image(file)
    try:
        return await run_in_threadpool(inference.run, model, data)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(500, f"Inference failed ({type(e).__name__}). Check that package versions match the notebook.")


@app.post("/api/compare")
async def compare(file: UploadFile = File(...)):
    data = await read_image(file)
    out, errs = [], {}
    for k in NAMES:
        try:
            out.append(await run_in_threadpool(inference.run, k, data))
        except RuntimeError as e:
            errs[k] = str(e)
        except Exception as e:
            errs[k] = f"Inference failed ({type(e).__name__})"
    if not out:
        raise HTTPException(503, "No models available: " + "; ".join(errs.values()))
    agree = len(out) > 1 and len({r["prediction"]["raw"] for r in out}) == 1
    return {"results": out, "unavailable": errs, "all_agree": agree}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="ui")
