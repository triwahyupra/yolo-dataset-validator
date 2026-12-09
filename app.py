import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import streamlit as st

from validator import (
    calculate_class_distribution,
    imbalance_ratio,
    load_dataset,
    report_markdown,
    run_all_checks,
)
from visualize import draw_annotations

DEMO = Path(__file__).parent / "sample_data" / "demo_dataset"

st.set_page_config(page_title="YOLO Dataset Validator", layout="wide")
st.title("YOLO Dataset Validator")
st.write("Automated quality checks for YOLO object detection datasets, run before training.")


@st.cache_data(show_spinner="Validating dataset...")
def run_validation(path, num_classes, verify, iou, min_area):
    ds = load_dataset(path, num_classes or None)
    return run_all_checks(ds, verify, iou, min_area)


def extract_zip(uploaded) -> str:
    key = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.get("zip_key") != key:
        folder = tempfile.mkdtemp(prefix="yolo_zip_")
        with zipfile.ZipFile(uploaded) as zf:
            zf.extractall(folder)
        st.session_state["zip_key"] = key
        st.session_state["zip_dir"] = folder
    return st.session_state["zip_dir"]


# ---- sidebar: choose a dataset and options ---------------------------------
with st.sidebar:
    st.header("Dataset")
    source = st.radio("Source", ["Demo dataset", "Local folder", "Upload ZIP"])
    path = ""
    if source == "Demo dataset":
        path = str(DEMO)
        st.caption("A small synthetic reef dataset with planted errors.")
    elif source == "Local folder":
        path = st.text_input("Dataset folder", placeholder=r"C:\datasets\coral")
        st.caption("Use this when running the app on your own computer.")
    else:
        uploaded = st.file_uploader("Dataset ZIP", type="zip")
        if uploaded:
            try:
                path = extract_zip(uploaded)
            except zipfile.BadZipFile:
                st.error("That file is not a valid ZIP archive.")

    st.header("Options")
    num_classes = st.number_input(
        "Number of classes (only if no data.yaml)", min_value=0, value=0, step=1)
    verify = st.checkbox("Verify images can be opened (slower)")
    iou = st.slider("Duplicate IoU threshold", 0.5, 1.0, 0.95, 0.01)
    min_area_pct = st.number_input(
        "Tiny box threshold (% of image area)", min_value=0.0, value=0.01, format="%.4f")
    if st.button("Re-run validation"):
        st.cache_data.clear()

if not path:
    st.info("Choose a dataset in the sidebar to begin.")
    st.stop()

try:
    result = run_validation(path, int(num_classes), verify, iou, min_area_pct / 100)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

ds = result.dataset
s = result.summary()
issues_by_image = defaultdict(list)
for issue in result.issues:
    issues_by_image[(issue.split, issue.stem)].append(issue)

tab_report, tab_issues, tab_dist, tab_preview = st.tabs(
    ["Health report", "Issues", "Class distribution", "Bounding-box preview"])

# ---- health report ---------------------------------------------------------
with tab_report:
    status = result.status()
    banner = {"Healthy": st.success, "Minor issues": st.warning}.get(status, st.error)
    banner(f"Dataset status: {status}")

    c = st.columns(5)
    c[0].metric("Images", s["images"])
    c[1].metric("Label files", s["label_files"])
    c[2].metric("Boxes", s["boxes"])
    c[3].metric("Images without errors", f"{s['clean_pct']}%")
    c[4].metric("Errors / warnings", f"{s['errors']} / {s['warnings']}")

    st.subheader("Results by check")
    st.dataframe(result.by_check_df(), hide_index=True, width="stretch")
    for note in result.skipped:
        st.caption(f"Skipped: {note}")

    st.download_button(
        "Download health report (Markdown)",
        data=report_markdown(result),
        file_name="dataset_health_report.md",
        mime="text/markdown",
    )

# ---- issues ----------------------------------------------------------------
with tab_issues:
    df = result.issues_df()
    if df.empty:
        st.success("No issues found.")
    else:
        f1, f2, f3 = st.columns(3)
        sev = f1.multiselect("Severity", ["error", "warning"], default=["error", "warning"])
        chk = f2.multiselect("Check", sorted(df["check"].unique()), default=sorted(df["check"].unique()))
        spl = f3.multiselect("Split", sorted(df["split"].unique()), default=sorted(df["split"].unique()))
        view = df[df["severity"].isin(sev) & df["check"].isin(chk) & df["split"].isin(spl)]
        st.caption(f"Showing {len(view)} of {len(df)} issues")
        st.dataframe(view, hide_index=True, width="stretch")
        st.download_button("Download issues as CSV", view.to_csv(index=False).encode("utf-8"),
                           "dataset_issues.csv", "text/csv")

# ---- class distribution ----------------------------------------------------
with tab_dist:
    choice = st.selectbox("Split", ["All"] + [sp.name for sp in ds.splits])
    dist = calculate_class_distribution(ds, None if choice == "All" else choice)
    if dist.empty:
        st.info("No annotations found.")
    else:
        st.dataframe(dist, hide_index=True, width="stretch")
        st.bar_chart(dist.set_index("class_name")["boxes"])
        ratio = imbalance_ratio(dist)
        if ratio:
            st.caption(f"Imbalance ratio (largest / smallest class): {ratio}x")
        empty = dist[(dist["boxes"] == 0) & (dist["class_name"] != "(invalid id)")]
        if not empty.empty:
            st.warning("Classes with no annotations: " + ", ".join(empty["class_name"]))

# ---- preview ---------------------------------------------------------------
with tab_preview:
    st.write(
        "Boxes can pass every check and still be wrong, for example a box that "
        "is the right shape but sits next to the object. Look at the pictures. "
        "**Green** = no issue found. **Red dashed** = flagged."
    )
    entries = [(sp, stem, path_) for sp in ds.splits for stem, path_ in sp.images.items()]
    only_issues = st.checkbox("Only images with issues")
    if only_issues:
        entries = [e for e in entries if (e[0].name, e[1]) in issues_by_image]
    if not entries:
        st.info("No images to show.")
    else:
        labels = [f"{sp.name}/{p.name}" for sp, _, p in entries]
        pick = st.selectbox("Image", range(len(entries)), format_func=lambda i: labels[i])
        sp, stem, img_path = entries[pick]
        lf = sp.labels.get(stem)
        here = issues_by_image.get((sp.name, stem), [])
        flagged = {i.line for i in here if i.line is not None}

        left, right = st.columns([3, 2])
        with left:
            shown = draw_annotations(img_path, lf.boxes if lf else [], ds.names, flagged)
            if shown is None:
                st.error("This image could not be opened.")
            else:
                st.image(shown, width="stretch")
        with right:
            st.markdown("**Label file**")
            if lf:
                st.code(lf.path.read_text(encoding="utf-8", errors="replace") or "(empty)",
                        language=None)
            else:
                st.warning("No label file.")
            st.markdown("**Issues**")
            if here:
                for i in here:
                    where = f"line {i.line}: " if i.line else ""
                    (st.error if i.severity == "error" else st.warning)(f"{i.check}. {where}{i.message}")
            else:
                st.success("No issues found for this image.")
