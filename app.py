"""ازرع — Plant Health Intelligence (Streamlit). Uses backend/ modules directly, so inference is identical to the API."""
import html, io, json, math, os, re, sys
from pathlib import Path
from string import Template
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
from model_loader import NAMES, registry  # noqa: E402
import inference  # noqa: E402

METRICS = Path(os.environ.get("AZRAA_METRICS_DIR", ROOT / "data" / "metrics"))
MAX_MB = 8
SAND, SAGE, FERN, PINE, DEEP = "#DAD7CD", "#A3B18A", "#588157", "#3A5A40", "#344E41"   # supplied palette
PAPER, MUTED, TRACK, WARN = "#ECEAE2", "#46594D", "#C3C8B4", "#B86B4B"                 # derived tints; WARN = uncertainty only
PAL = [DEEP, FERN, SAGE, WARN, "#C9A66B", "#8C6A4F", "#6F7F62"]   # palette first, then earthy tints so 7 series stay distinguishable
esc = html.escape
st.set_page_config(page_title="ازرع — Plant Health Intelligence", layout="wide")

CSS = Template("""
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@700&family=IBM+Plex+Mono&family=Instrument+Serif&family=Manrope:wght@400;500;700&display=swap');
.stApp,.stApp p,.stApp label,.stApp li{font-family:Manrope,system-ui,sans-serif}
.stApp{background:$SAND}
header[data-testid="stHeader"]{background:$SAND;border-bottom:1px solid $SAGE}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stMainMenu"],[data-testid="stToolbarActions"],.stAppDeployButton{display:none!important}
.block-container{max-width:1180px;padding:5rem 1.5rem 4rem}
h1,h2,h3{font-family:'Instrument Serif',Georgia,serif!important;font-weight:400!important;color:$PINE!important;letter-spacing:0!important}
h1{font-size:clamp(2.6rem,6vw,4.8rem)!important;line-height:1.02!important;margin:.3rem 0 1rem!important}
h2{font-size:clamp(1.9rem,3.5vw,2.7rem)!important}
.brand{display:flex;align-items:center;gap:.7rem;margin:.5rem 0 2rem}.brand b{font:700 1.9rem/1 Amiri,serif;color:$PINE}.brand span{color:$MUTED;font-size:.85rem}
.stApp .eyebrow,.stApp .mono{font-family:'IBM Plex Mono',monospace;font-size:.78rem;color:$MUTED}
.stApp .lede{color:$MUTED;font-size:1.1rem;max-width:34rem;line-height:1.65}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));border-top:1px solid $DEEP;margin-top:3rem}
.stat{padding:1.1rem 1rem 0 0;color:$DEEP}.stat b{display:block;font:400 3.2rem/1 'Instrument Serif',serif;color:$PINE}
.leaf{background:$DEEP;border-radius:2px;aspect-ratio:4/5;overflow:hidden}.leaf svg{width:100%;height:100%;display:block}
.bar{height:6px;background:$TRACK;margin:.25rem 0 .9rem}.bar i{display:block;height:100%;background:$PINE}
.note{border-left:3px solid $WARN;background:#E7D8CC;padding:.6rem 1rem;margin:1rem 0;color:$DEEP}
.info{border-left:3px solid $FERN;background:$PAPER;padding:.6rem 1rem;margin:1rem 0;color:$DEEP}
.rule{border:0;border-top:1px solid $SAGE;margin:2.5rem 0 1rem}
.tw{overflow-x:auto}table.t{width:100%;border-collapse:collapse;font-size:.95rem;color:$DEEP;border:0}.t th,.t td{border-left:0!important;border-right:0!important;border-top:0!important}
.t th{font:500 .78rem 'IBM Plex Mono',monospace;color:$MUTED;text-align:left;padding:.6rem;border-bottom:1px solid $DEEP}
.t td{padding:.65rem .6rem;border-bottom:1px solid $SAGE}.ok{color:$PINE;font-weight:500}.no{color:#9A4F32;font-weight:500}
.lib{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));border-top:1px solid $DEEP}
.lib article{padding:1rem 1rem 1.1rem 0;border-bottom:1px solid $SAGE;color:$DEEP}.lib h3{font-size:1.4rem!important;margin:0 0 .2rem!important}
.stButton>button,.stDownloadButton>button,[data-testid="stPageLink"] a{background:$PINE!important;border:0!important;border-radius:2px!important;padding:.6rem 1.4rem!important;transition:background .2s}
.stButton>button p,.stDownloadButton>button p,[data-testid="stPageLink"] a p{color:#F4F2EB!important;font-weight:500}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stPageLink"] a:hover{background:$FERN!important}
.stButton>button:disabled{opacity:.7}
.st-key-cta2 [data-testid="stPageLink"] a{background:transparent!important;border:1px solid $PINE!important}.st-key-cta2 [data-testid="stPageLink"] a p{color:$PINE!important}
[data-testid="stFileUploaderDropzone"]{background:$PAPER;border:1px dashed $FERN;border-radius:2px}
[data-testid="stFileUploaderDropzone"] button{background:transparent!important;color:$PINE!important;border:1px solid $PINE!important}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] *,.stApp [data-testid="stImageCaption"],.stApp [data-testid="stFileUploaderFile"] *,.stApp [data-testid="stFileChip"] *,.stApp [data-testid="stFileUploaderDropzoneInstructions"] *,.stApp [data-testid="stWidgetLabel"] *{color:$MUTED!important;opacity:1!important}
.stApp [data-testid="stFileChip"] *{color:$DEEP!important}
:focus-visible{outline:2px solid $PINE!important;outline-offset:2px}
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
""").substitute(SAND=SAND, SAGE=SAGE, FERN=FERN, PINE=PINE, DEEP=DEEP, PAPER=PAPER, MUTED=MUTED, TRACK=TRACK, WARN=WARN)
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained models…")
def get_registry():
    rf = ROOT / "models" / "random_forest.pkl"
    if not rf.exists():
        with rf.open("wb") as out:
            for part in ("rf_part_aa", "rf_part_ab"):
                with (ROOT / "models" / part).open("rb") as src:
                    import shutil
                    shutil.copyfileobj(src, out)
    loaded = registry.load()
    print("MODEL STATUS:", loaded.status(), flush=True)
    print("MODEL ERRORS:", loaded.errors, flush=True)
    return loaded
reg = get_registry()

def md(s): st.markdown(s, unsafe_allow_html=True)
def pct(x): return f"{x * 100:.1f}%"
def notice(m): md(f'<div class="note"><b>Not available yet.</b> {esc(m)}</div>')
def table(head, rows): md('<div class="tw"><table class="t"><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")
def title(t): md(f'<h1 style="font-size:clamp(2.2rem,5vw,3.6rem)!important">{esc(t)}</h1>')

def vein():
    p = ""
    for t in range(1, 8):
        y0 = 450 - t * 52; y1 = y0 - 38; w = .8 * 112 * math.sin(math.pi * (480 - y1) / 450)
        p += f'<path d="M200 {y0}Q{200 - w * .6:.0f} {y1 + 8} {200 - w:.0f} {y1}M200 {y0}Q{200 + w * .6:.0f} {y1 + 8} {200 + w:.0f} {y1}"/>'
    return (f'<svg viewBox="0 0 400 500" fill="none" stroke="{SAGE}" stroke-width="1.2" role="img" aria-label="Line drawing of a leaf with branching veins">'
            f'<path d="M200 480C60 380 40 180 200 30c160 150 140 350 0 450Z" stroke-width="1.8"/><path d="M200 480V60"/>{p}</svg>')

def check_image(b):
    if len(b) > MAX_MB * 1048576: return f"Image is larger than {MAX_MB} MB."
    try:
        im = Image.open(io.BytesIO(b)); fmt = im.format; im.verify()
    except Exception: return "This file is not a readable image."
    return None if fmt in ("JPEG", "PNG") else "Only JPEG and PNG images are supported."

# ---------------- pages ----------------
def home():
    a, b = st.columns([6, 5], gap="large")
    with a:
        md('<p class="eyebrow" style="margin-top:2.5rem">PLANT SCIENCE / 01</p><h1>A closer look at plant health.</h1>'
           '<p class="lede">Understand plant conditions through image-based classification, backed by machine learning and botanical research.</p>')
        c1, c2, _ = st.columns([2, 2, 1])
        with c1: st.page_link(P["analysis"], label="Analyze a plant")
        with c2:
            with st.container(key="cta2"): st.page_link(P["research"], label="Explore the research")
    with b:
        md(f'<div class="leaf">{vein()}</div><p class="mono" style="margin-top:.6rem">Illustration. Dataset photographs appear once samples are added.</p>')
    md('<div class="stats"><div class="stat"><b>54,305</b>original dataset images<br><span class="mono">before duplicate removal</span></div>'
       '<div class="stat"><b>38</b>classification categories</div><div class="stat"><b>03</b>machine learning models</div></div>')
    md('<hr class="rule"><h2>From leaf to prediction</h2>')
    table(["", "Step", "Detail"], [["01", "<b>Upload a leaf image</b>", "JPEG or PNG, one leaf, well lit."],
          ["02", "<b>Select a classification model</b>", "Random Forest, CNN, tuned Decision Tree, or all three."],
          ["03", "<b>Explore the prediction</b>", "Top three classes, scores and inference time."]])
    st.page_link(P["models"], label="See how the models compare")

def label(k):
    return "Compare all models" if k == "compare" else NAMES[k] + (" — recommended (highest recorded test accuracy)" if k == "random_forest" else "")
DESC = {"random_forest": "Ensemble of decision trees on HOG and colour-histogram features.",
        "cnn": "Learns features directly from 128×128 pixels.",
        "decision_tree": "Single interpretable tree, hyperparameter-tuned.",
        "compare": "Runs every available model on the same image."}

def result_html(x):
    p = x["prediction"]
    h = f'<h3 style="margin-top:1.5rem">{esc(x["model_name"])}</h3><p><b>{esc(p["plant"])}</b> — {esc(p["condition"])} <span class="mono">score {pct(x["score"])} · {x["inference_ms"]} ms</span></p>'
    for t in x["top3"]:
        h += f'<div>{esc(t["plant"])} — {esc(t["condition"])} <span class="mono">{pct(t["score"])}</span></div><div class="bar"><i style="width:{t["score"] * 100:.1f}%"></i></div>'
    if x["low_score"]: h += '<div class="note">Low prediction score. This image may differ from the training data; treat the result with caution.</div>'
    return h

def report(r):
    L = ["Azra'a analysis summary", "", *[f'{x["model_name"]}: {x["prediction"]["plant"]} / {x["prediction"]["condition"]} | score {pct(x["score"])} | {x["inference_ms"]} ms\n  Top 3: ' + "; ".join(f'{t["plant"]} / {t["condition"]} {pct(t["score"])}' for t in x["top3"]) for x in r["res"]],
         "", "Scores are model output probabilities, not validated confidence. Experimental; not a definitive agricultural diagnosis."]
    return "\n".join(L)

def analysis():
    title("Plant analysis"); md('<p class="lede">Use a clear, well-lit image of a single leaf.</p>')
    status = reg.status(); avail = [k for k in ("random_forest", "cnn", "decision_tree") if status[k]["available"]]
    left, right = st.columns([7, 5], gap="large"); data = None
    with left:
        up = st.file_uploader(f"Leaf image — JPEG or PNG, up to {MAX_MB} MB", type=["jpg", "jpeg", "png"])
        if up is not None:
            data = up.getvalue(); err = check_image(data)
            if err: st.error(err); data = None
            else: st.image(data, width=380, caption="Selected leaf image")
    with right:
        md("<h3>Model</h3>")
        opts = avail + (["compare"] if len(avail) > 1 else []); sel = None
        if opts: sel = st.radio("Classification model", opts, index=opts.index("random_forest") if "random_forest" in opts else 0, format_func=label, captions=[DESC[o] for o in opts])
        else: notice("No trained models are loaded. Place the model files in models/ and restart. No predictions are generated without them.")
        for k, v in status.items():
            if not v["available"]: st.caption(f'{v["name"]} unavailable: {v["error"]}')
        go = st.button("Analyze image", disabled=not (data and sel))
    if go:
        try:
            with st.spinner("Running three models on the same image…" if sel == "compare" else "Running inference…"):
                keys = avail if sel == "compare" else [sel]
                st.session_state["result"] = {"fid": hash(data), "mode": sel, "res": [inference.run(k, data) for k in keys]}
        except Exception as e:
            st.session_state.pop("result", None); st.error(f"Analysis failed ({type(e).__name__}): {e}")
    r = st.session_state.get("result")
    if r and data and r["fid"] == hash(data):
        md('<hr class="rule"><h2>Results</h2><div class="info">The score is the model’s output probability, not a scientifically validated confidence.</div>')
        c1, c2 = st.columns([3, 9], gap="large"); c1.image(data, width=200, caption="Analysed image")
        with c2:
            res = r["res"]
            if r["mode"] == "compare":
                def ag(x): return "—" if len(res) < 2 else ("Matches another model" if sum(y["prediction"]["raw"] == x["prediction"]["raw"] for y in res) > 1 else '<span class="no">Differs from the others</span>')
                table(["Model", "Predicted class", "Score", "Time", "Agreement"], [[esc(x["model_name"]), esc(x["prediction"]["plant"] + " — " + x["prediction"]["condition"]), pct(x["score"]), f'{x["inference_ms"]} ms', ag(x)] for x in res])
                same = len({x["prediction"]["raw"] for x in res}) == 1
                md(f'<p class="{"ok" if same else "no"}">{"All models predict the same class." if same else "The models disagree on the predicted class."}</p>')
            for x in res: md(result_html(x))
        st.download_button("Download analysis summary", report(r), "azraa-analysis.txt")
        st.page_link(P["models"], label="View model comparison")
        md('<p class="mono">Experimental output; not a definitive agricultural diagnosis. The image is processed in memory and not stored.</p>')

def read_csv(n):
    p = METRICS / n
    return pd.read_csv(p) if p.exists() else None

def style(ch):
    return ch.configure(background=SAND).configure_view(stroke=None).configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=TRACK, domainColor=SAGE).configure_legend(labelColor=DEEP)

def grouped(df):
    name = next((c for c in df.columns if df[c].dtype == object), df.columns[0]); df = df.rename(columns={name: "Model"})
    ms = [c for c in df.columns if c != "Model" and re.search("acc|f1|prec|recall", c, re.I) and not re.search("gap|time", c, re.I) and pd.api.types.is_numeric_dtype(df[c])]
    if not ms: return
    d = df[["Model"] + ms].copy(); d[ms] = d[ms] * (100 if d[ms].max().max() <= 1 else 1)
    long = d.melt("Model", var_name="Metric", value_name="Value")
    md("<h2>Metrics by model</h2><p class='mono'>Exported values on a 0–100 scale. Hover bars for exact values.</p>")
    st.altair_chart(style(alt.Chart(long).mark_bar().encode(x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Metric:N",
        y=alt.Y("Value:Q", title="Percent", scale=alt.Scale(domain=[0, 100])), color=alt.Color("Metric:N", scale=alt.Scale(range=PAL), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".2f")]).properties(height=340)), theme=None, use_container_width=True)

def curves(h, rx, ttl):
    ep = next((c for c in h.columns if re.search("epoch", c, re.I)), None); h = h.copy()
    if ep is None: h["epoch"] = range(1, len(h) + 1); ep = "epoch"
    cols = [c for c in h.columns if c != ep and re.search(rx, c, re.I) and pd.api.types.is_numeric_dtype(h[c])]
    if not cols: return
    md(f"<h3>{esc(ttl)}</h3>"); long = h.melt(ep, cols, var_name="Series", value_name="Value")
    st.altair_chart(style(alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(x=alt.X(f"{ep}:Q", title="Epoch"), y=alt.Y("Value:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(range=PAL), legend=alt.Legend(orient="bottom", title=None)), tooltip=[alt.Tooltip(f"{ep}:Q"), "Series", alt.Tooltip("Value:Q", format=".4f")]).properties(height=280)), theme=None, use_container_width=True)

def models_page():
    title("Model comparison")

    md("<h2>Final test-set evaluation</h2>")
    md('<div class="info">Source: <b>Recorded independent test-set results from the project report.</b></div>')

    test_results = pd.DataFrame({
        "Model": ["Random Forest", "CNN", "Tuned Decision Tree"],
        "Test Accuracy": [80.97, 73.89, 52.72],
        "Macro Precision": [83.04, 76.87, 45.25],
        "Macro Recall": [72.50, 71.56, 47.84],
        "Macro F1": [74.61, 68.86, 45.45]
    })

    grouped(test_results)

    md("<h2>Detailed test results (%)</h2>")
    st.dataframe(test_results, hide_index=True, use_container_width=True)

    md("<h2>Training and validation results</h2>")

    comp, hist, tune = (read_csv(n) for n in ("model_training_comparison.csv", "cnn_training_history.csv", "decision_tree_tuning_results.csv"))
    if comp is not None:
        md('<div class="info">Source: <b>Computed results (exported file)</b>.</div>'); grouped(comp)
        md("<h2>Detailed results</h2>"); st.dataframe(comp.round(4), hide_index=True)
        if hist is not None: md("<h2>CNN learning curves</h2>"); curves(hist, "acc", "Accuracy by epoch"); curves(hist, "loss", "Loss by epoch")
        if tune is not None: md("<h2>Decision Tree tuning</h2>"); st.dataframe(tune.round(4), hide_index=True)
    else:
        md('<div class="info">Source: <b>Recorded experiment results</b> (independent test set).</div>')
        for n, v in {"Random Forest": 80.97, "CNN": 73.89, "Decision Tree": 52.72}.items(): md(f'<div>{n} <span class="mono">{v:.2f}%</span></div><div class="bar"><i style="width:{v}%"></i></div>')
        md('<p class="mono">Random Forest macro precision 83.04% · recall 72.50% · F1 74.61%</p>')
        notice("Validation metrics, training time, confusion matrices and learning curves appear once the exported CSVs are placed in data/metrics/.")

def dataset():
    import pandas as pd

    title("Dataset explorer")

    folder = ROOT / "data" / "dataset"

    train = pd.read_csv(folder / "train_data.csv")
    val = pd.read_csv(folder / "validation_data.csv")
    test = pd.read_csv(folder / "test_data.csv")

    df = pd.concat([train, val, test], ignore_index=True)
    total = len(df)

    md(f'<div class="stats"><div class="stat"><b>54,305</b>original images</div><div class="stat"><b>{total:,}</b>after duplicate removal</div><div class="stat"><b>{df["class_name"].nunique()}</b>classes</div></div>')

    md(f'<p class="mono">{54305-total} duplicate images removed.</p>')

    md("<h2>Dataset split</h2>")

    table(["Split", "Images", "Percentage"], [
        ["Training", f"{len(train):,}", "70%"],
        ["Validation", f"{len(val):,}", "15%"],
        ["Testing", f"{len(test):,}", "15%"]
    ])

    md("<h2>Image distribution by class</h2>")

    counts = df["class_name"].value_counts()
    st.bar_chart(counts)

    md("<h2>Class distribution details</h2>")

    distribution = pd.DataFrame({
        "Training": train["class_name"].value_counts(),
        "Validation": val["class_name"].value_counts(),
        "Testing": test["class_name"].value_counts()
    }).fillna(0).astype(int)

    distribution["Total"] = distribution.sum(axis=1)

    st.dataframe(distribution, use_container_width=True)

    if reg.classes:
        cl = [inference.pretty(c) for c in reg.classes]
        by = {}
        for x in cl:
            by.setdefault(x["plant"], [0, 0])[0 if x["healthy"] else 1] += 1

        md(f'<h2>Classes by plant</h2><p class="mono">{len(cl)} classes from the label encoder · {sum(x["healthy"] for x in cl)} healthy · {sum(not x["healthy"] for x in cl)} diseased</p>')

        table(["Plant", "Healthy", "Diseased"], [[esc(p), v[0], v[1]] for p, v in by.items()])


def library():
    title("Disease library")
    if not reg.classes: return notice("Class names are read from label_encoder.pkl, which is not loaded.")
    cl = [inference.pretty(c) for c in reg.classes]
    c1, c2 = st.columns([3, 1]); q = c1.text_input("Search plant or condition").lower(); f = c2.selectbox("Filter", ["All", "Healthy", "Diseased"])
    L = [x for x in cl if q in (x["plant"] + " " + x["condition"]).lower() and (f == "All" or (f == "Healthy") == x["healthy"])]
    md(f'<p class="mono">{len(L)} of {len(cl)} categories</p><div class="lib">' + "".join(
        f'<article><h3>{esc(x["plant"])}</h3><div>{esc(x["condition"])}</div><span class="mono">{"healthy" if x["healthy"] else "disease class"} · {sum(y["plant"] == x["plant"] for y in cl) - 1} related categories</span></article>' for x in L) + "</div>")

def research():
    title("Research and methodology")
    a, b = st.columns(2, gap="large")
    with a: md("<h2>Pipeline</h2><p class='mono'>Image → Preprocessing → HOG + colour features or CNN → Classification → Prediction</p>")
    with b: md("<h3>Classical models</h3><p>The image is converted to RGB, resized to 64×64 (bilinear) and scaled to 0–1. A 324-value HOG descriptor (9 orientations, 16×16 cells, 2×2 blocks, L2-Hys) is joined with 16-bin histograms for each colour channel, giving 372 features for the Decision Tree and Random Forest.</p>"
               "<h3>Deep learning</h3><p>The CNN receives the 128×128 RGB image scaled to 0–1 and learns its own features, with no hand-built descriptors.</p>"
               "<h3>Evaluation</h3><p>Data are split 70/15/15 into training, validation and independent test sets. Models are judged on test accuracy and macro precision, recall and F1, never training accuracy alone.</p>"
               "<h3>Limitations</h3><p>PlantVillage images are lab-style photographs on plain backgrounds. Field images may behave differently, and the system has no validated out-of-distribution detection.</p>")

def about():
    title("About the project")
    md('<p class="lede">Plant Disease Classification Using Machine Learning and Deep Learning — CS435, Machine Learning. An academic research project using the PlantVillage dataset.</p>')
    p = ROOT / "data" / "credits.json"
    if p.exists(): md("<h3>Team</h3>" + "".join(f"<div>{esc(n)}</div>" for n in json.loads(p.read_text(encoding="utf-8"))["team"]))
    else: md('<div class="info">Team names are read from <code>data/credits.json</code> (<code>{"team": ["Name"]}</code>). They were not available from the notebook, so none are shown.</div>')

P = {}
for key, fn, ttl in [("home", home, "Home"), ("analysis", analysis, "Plant Analysis"), ("models", models_page, "Model Comparison"), ("dataset", dataset, "Dataset Explorer"),
                     ("library", library, "Disease Library"), ("research", research, "Research"), ("about", about, "About")]:
    P[key] = st.Page(fn, title=ttl, url_path=None if key == "home" else key, default=key == "home")
md(f'<div class="brand"><svg width="28" height="28" viewBox="0 0 26 26" fill="none" stroke="{PINE}" stroke-width="1.4" aria-hidden="true"><path d="M4 22C4 11 11 4 22 4c0 11-7 18-18 18Z"/><path d="M4 22 16 10M11 15h5M9 18h3"/></svg><b>ازرع</b><span>Plant Health Intelligence</span></div>')
st.navigation(list(P.values()), position="top").run()
md('<hr class="rule"><p class="mono">ازرع — CS435 Machine Learning academic project. Predictions are experimental and not definitive agricultural diagnoses.</p>')
