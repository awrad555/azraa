# ازرع — Plant Health Intelligence (CS435)

**Main app: Streamlit** (`app.py`, palette from `.streamlit/config.toml` and the CSS inside `app.py`).
It imports `backend/` directly, so there is no separate server. The FastAPI + HTML version still works as an alternative.

    pip install -r backend/requirements.txt
    streamlit run app.py          # http://localhost:8501

Palette: #DAD7CD · #A3B18A · #588157 · #3A5A40 · #344E41 (Earthy Forest Hues). #B86B4B is used only for uncertainty notices.
Team names: `data/credits.json` = `{"team": ["Name", ...]}`.


Backend: FastAPI + scikit-learn + TensorFlow. Frontend: dependency-free HTML/CSS/JS served by FastAPI
(chosen over React/Vite so it runs in Colab without a Node build step).

## Add your artifacts
Copy `decision_tree.pkl`, `random_forest.pkl`, `cnn_model.keras`, `label_encoder.pkl` into `models/`
and the three CSVs into `data/metrics/`. Optional: `frontend/credits.json` = `{"team": ["Name", ...]}`.
Without them the app starts and shows exactly what is missing; it never invents predictions.

## Run locally
    pip install -r backend/requirements.txt
    cd backend && python -m uvicorn main:app --port 8000   # open http://localhost:8000
Use the same scikit-learn / TensorFlow versions as the notebook (`pip freeze` there).

## Run in Colab
Upload this folder (zipped) and your handover archive, then run `notebooks/launch_colab.ipynb`.

## Tests
    pip install pytest httpx && python -m pytest tests

## Train the models (Colab, GPU)
If you do not have your original `Part2_Handover` files, run `notebooks/train_colab.ipynb`
(or `python training/train_models.py --data <PlantVillage/raw/color>`). It removes exact duplicate files,
splits 70/15/15 (stratified, seed 42), tunes the Decision Tree by grid search, trains the Random Forest and the CNN,
and writes `models/*.pkl|keras` and `data/metrics/*.csv` in the formats the app reads.
Hyperparameters (grid, 300 trees, CNN layout) are my defaults, not copied from your notebook, so the numbers
will differ from your recorded results. If you still have your own trained files, use those instead.

## Verification
Executed in a real headless Chromium, with a temporary synthetic forest and CSVs (deleted before packaging):
all 7 pages at 1440, 1280, 1024, 768, 430 and 375 px with no horizontal overflow and no page errors;
upload, preview, single-model and compare flows; disabled state for missing models; chart rendering.
Also executed: 372-feature test on three image sizes, label-mapping test, API validation and error paths.

NOT executed (needs your trained files): real predictions, CNN inference, comparison with notebook outputs.
Unverified assumptions to check against the notebook: grayscale via `skimage.rgb2gray`; histograms divided
by their sum; no feature scaling before the trees; CNN loaded with `compile=False`.
The "Recommended" tag on Random Forest follows the recorded test accuracy (80.97%); re-check it against your final_results.
Charts auto-detect accuracy/F1/precision/recall/loss columns in your CSVs, so column names with those words work.
Fonts load from Google Fonts; offline, the page falls back to Georgia and system sans-serif.

Training pipeline smoke-tested on a tiny synthetic dataset (wiring only; its accuracy is meaningless): all three models trained, saved, loaded by the backend and returned predictions via /api/compare. Full-dataset training has NOT been run.
