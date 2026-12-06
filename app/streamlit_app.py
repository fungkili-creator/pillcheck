"""PillCheck -- single-page web app (plan Section 6.3).

Run:  streamlit run app/streamlit_app.py

Upload (or take) a photo of a counting tray, optionally pick the expected medication, and the
app shows the annotated image, total count, count per medication, a tray-level verification
message and a per-pill table. If the trained weights are not found it runs in DEMO MODE
(OpenCV detector + colour-based stand-in classifier) so the interface can be developed and
tested before the models are ready.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pillcheck.config import load_config  # noqa: E402
from pillcheck.pipeline import build_pipeline  # noqa: E402
from pillcheck.results import PillStatus, TrayStatus  # noqa: E402

st.set_page_config(page_title="PillCheck", page_icon="💊", layout="wide")

STATUS_UI = {
    TrayStatus.MATCH: st.success,
    TrayStatus.MISMATCH: st.error,
    TrayStatus.UNCERTAIN: st.warning,
    TrayStatus.NO_PILLS: st.info,
}
PILL_LABEL = {PillStatus.MATCH: "✅ match", PillStatus.MISMATCH: "❌ mismatch", PillStatus.UNCERTAIN: "⚠️ uncertain"}
NONE_OPTION = "None -- check pills are consistent with each other"


@st.cache_resource(show_spinner="Loading models...")
def get_pipeline(force_demo: bool):
    cfg = load_config()
    pipe, is_demo = build_pipeline(cfg, demo=True if force_demo else None)
    return pipe, is_demo, cfg


def thumb_data_uri(crop_bgr: np.ndarray, size: int = 72) -> str:
    h, w = crop_bgr.shape[:2]
    s = size / max(h, w, 1)
    small = cv2.resize(crop_bgr, (max(1, int(w * s)), max(1, int(h * s))))
    ok, buf = cv2.imencode(".png", small)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def read_upload(file) -> np.ndarray | None:
    data = np.frombuffer(file.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    force_demo = st.toggle("Demo mode", value=False,
                           help="Use the stand-in detector/classifier instead of the trained models.")
    pipe, is_demo, cfg = get_pipeline(force_demo)

    keys = pipe.class_keys
    labels = {k: pipe.lookup.label(k) for k in keys}
    choice = st.selectbox("Expected medication", [NONE_OPTION] + sorted(keys, key=lambda k: labels[k]),
                          format_func=lambda k: k if k == NONE_OPTION else labels[k])
    expected = None if choice == NONE_OPTION else choice

    with st.expander("Advanced thresholds"):
        det_conf = st.slider("Detection confidence", 0.05, 0.95, float(cfg["detection"]["conf_threshold"]), 0.05,
                             help="Boxes below this are not counted.")
        cls_conf = st.slider("Identification confidence", 0.30, 0.99, float(pipe.conf_threshold),
                             0.01, help="Pills below this are labelled 'Uncertain'.")
        if getattr(pipe.classifier, "prototypes", None) is not None:
            use_nov = st.checkbox("Unknown-pill check (embedding distance)", value=pipe.novelty_threshold is not None,
                                  help="Also label a pill 'Uncertain' when it looks unlike every trained medication.")
            nov = st.slider("Max distance to a known medication", 0.05, 0.80,
                            float(pipe.novelty_threshold or cfg["classification"].get("novelty_threshold") or 0.3), 0.01,
                            disabled=not use_nov)
            pipe.novelty_threshold = nov if use_nov else None
    pipe.conf_threshold = cls_conf

    pipe.colour_correction = st.toggle(
        "Colour correction", value=bool(cfg.get("app", {}).get("colour_correction", False)),
        help="Gray-world white balance before identifying pills. Helps when a coloured background or lamp tints "
             "white tablets; can slightly hurt trays that are full of one strongly coloured pill.")
    save_cam = st.toggle("Save camera photos", value=False,
                         help="Keep each photo taken in the 'Take photo' tab in test_trays/live/ (file name = time + "
                              "expected medication), so camera tests can be re-checked and re-run later.")

    st.divider()
    st.markdown("**Photo tips**\n\n- Single layer, pills not touching\n- Plain tray, even light, no glare\n"
                "- Camera straight above the tray\n- Imprint side up where possible")

# ------------------------------------------------------------------ main
st.title("💊 PillCheck")
st.caption("Automated pill counting and same-drug verification on a counting tray")
st.warning(cfg["app"]["disclaimer"], icon="⚕️")
if is_demo:
    st.info("**DEMO MODE** -- trained model weights were not found (or demo mode is on). Pills are found with a "
            "simple OpenCV method and grouped by colour into fictional demo classes. Results are NOT real "
            "identifications.", icon="🧪")

def _use_source(name: str):
    """Remember which input the user touched last, so a new camera photo is not hidden by an old upload."""
    st.session_state["photo_source"] = name


src_tab, cam_tab = st.tabs(["Upload photo", "Take photo"])
with src_tab:
    up = st.file_uploader("Tray photo", type=["jpg", "jpeg", "png", "bmp", "webp"], label_visibility="collapsed",
                          key="upload_input", on_change=_use_source, args=("upload",))
with cam_tab:
    cam = st.camera_input("Tray photo", label_visibility="collapsed",
                          key="camera_input", on_change=_use_source, args=("camera",))
last = st.session_state.get("photo_source")
if last == "camera" and cam is not None:
    file, source = cam, "camera photo"
elif last == "upload" and up is not None:
    file, source = up, "uploaded photo"
else:  # nothing touched yet in this session, or the last-used input was cleared
    file, source = (cam, "camera photo") if cam is not None else (up, "uploaded photo")
if file is not None and up is not None and cam is not None:
    st.caption(f"Checking the **{source}** (the most recent one). Clear the other tab's photo to avoid confusion.")

if file is None:
    st.markdown("Upload a photo of the counting tray to start.")
    st.stop()

image = read_upload(file)
if image is None:
    st.error("Could not read that image file.")
    st.stop()
st.caption(f"Photo: {image.shape[1]} x {image.shape[0]} px ({source})")

if save_cam and source == "camera photo":
    import hashlib
    from datetime import datetime

    digest = hashlib.md5(file.getvalue()).hexdigest()
    saved = st.session_state.setdefault("saved_photos", set())
    if digest not in saved:  # Streamlit re-runs the script on every click; save each photo once
        live_dir = ROOT / "test_trays" / "live"
        live_dir.mkdir(parents=True, exist_ok=True)
        tag = (expected or "no-expected").replace("/", "-")
        dest = live_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}.jpg"
        dest.write_bytes(file.getvalue())
        saved.add(digest)
        st.caption(f"Saved camera photo -> {dest.relative_to(ROOT)}")

with st.spinner("Detecting, counting and identifying pills..."):
    out = pipe.run(image, expected_class=expected, det_conf=det_conf)
res = out.result

STATUS_UI[res.status](f"**{res.message}**")
if res.note:
    st.caption(res.note)

left, right = st.columns([3, 2], gap="large")
with left:
    st.image(cv2.cvtColor(out.annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True,
             caption="Green = matches, red = mismatch, orange = uncertain. Numbers match the table below.")
with right:
    n_mis = sum(p.status == PillStatus.MISMATCH for p in res.pills)
    n_unc = sum(p.status == PillStatus.UNCERTAIN for p in res.pills)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total pills", res.count)
    c2.metric("Mismatched", n_mis)
    c3.metric("Uncertain", n_unc)
    if expected:
        st.markdown(f"**Expected:** {labels[expected]}")
        e = pipe.lookup.describe(expected)
        if e.get("manufacturer") or e.get("product_code"):
            st.caption(" · ".join(x for x in (e.get("manufacturer"), e.get("product_code")) if x))
    elif res.reference_class:
        st.markdown(f"**Most common prediction:** {pipe.lookup.label(res.reference_class)}")
    st.markdown("**Count by medication**")
    counts = pd.DataFrame([{"Medication": k, "Pills": v} for k, v in res.counts_by_name().items()])
    if len(counts):
        st.dataframe(counts, hide_index=True, use_container_width=True)

if res.pills:
    st.subheader("Per-pill results")
    rows = []
    for p, crop in zip(res.pills, out.crops):
        alt = ", ".join(f"{pipe.lookup.label(k)} {v:.0%}" for k, v in p.classification.top_k[1:3])
        rows.append({
            "#": p.index,
            "Pill": thumb_data_uri(crop),
            "Status": "✅ match (same as tray)" if p.tray_matched else PILL_LABEL[p.status],
            "Predicted medication": p.display_name if p.status != PillStatus.UNCERTAIN else
            f"Uncertain (best guess: {pipe.lookup.label(p.classification.class_key)})",
            "Active ingredient": p.active_ingredient,
            "Strength": p.strength,
            "Manufacturer": p.manufacturer,
            "DIN / NDC": p.product_code,
            "Confidence": float(p.classification.confidence),
            "Unfamiliarity": round(float(p.classification.novelty), 2),
            "Size check": {True: "✓ fits", False: "✗ size does not fit", None: "—"}[p.size_ok],
            "Next most likely": alt,
        })
    table = pd.DataFrame(rows)
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "Pill": st.column_config.ImageColumn("Pill", width="small"),
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "Unfamiliarity": st.column_config.NumberColumn(
                "Unfamiliarity", help="Distance from the nearest trained medication (0 = typical). High values "
                                      "suggest a pill the model was not trained on."),
        },
    )

    ok, png = cv2.imencode(".png", out.annotated_bgr)
    d1, d2 = st.columns(2)
    d1.download_button("Download annotated image", png.tobytes(), "pillcheck_result.png", "image/png")
    csv_buf = io.StringIO()
    table.drop(columns=["Pill"]).assign(tray_result=res.message).to_csv(csv_buf, index=False)
    if any(p.size_ok is False for p in res.pills):
        st.caption("'size does not fit': the pill looks like the named medication, but its size in the photo is "
                   "outside the range measured for that medication at the training camera height, so it is "
                   "marked Uncertain. Only valid with the same camera height as the training photos.")
    if any(p.tray_matched for p in res.pills):
        st.caption("'same as tray': the pill was not confident on its own, but it closely resembles the confidently "
                   "identified pills of the expected medication on this tray.")
    d2.download_button("Download results (CSV)", csv_buf.getvalue(), "pillcheck_result.csv", "text/csv")
