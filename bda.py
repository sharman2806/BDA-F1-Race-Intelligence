import os
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# GRIDLINE | F1 Race Winner Prediction - BDA Dashboard
# Uses CSV exports from the PySpark / Spark MLlib notebook.
# ============================================================

st.set_page_config(
    page_title="GRIDLINE | F1 Race Intelligence",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(
    os.getenv("F1_BDA_OUTPUT_DIR", str(BASE_DIR / "output_bda_postqual"))
)

FILES = {
    "predictions": "F1_BDA_PostQual_Predictions_R16_R23.csv",
    "winners": "F1_BDA_PostQual_Winners_R16_R23.csv",
    "validation_metrics": "F1_BDA_PostQual_Validation_Metrics.csv",
    "validation_winners": "F1_BDA_PostQual_Validation_Winner_Comparison.csv",
    "validation_drivers": "F1_BDA_PostQual_Validation_Driver_Comparison.csv",
    "actual_evaluation": "F1_BDA_PostQual_Actual_Evaluation.csv",
    "actual_comparison": "F1_BDA_PostQual_Actual_vs_Predicted.csv",
    "actual_winners": "F1_BDA_PostQual_Actual_Race_Winners.csv",
}

# ----------------------------- Styling -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080b12;
    --panel: #111722;
    --panel2: #151e2b;
    --line: #263244;
    --muted: #8c9aab;
    --text: #edf2f8;
    --red: #ef3340;
    --gold: #e5b95c;
    --green: #43c59e;
}
.stApp {
    background: radial-gradient(ellipse at 15% 0%, #182333 0%, #080b12 48%);
    color: var(--text);
    font-family: 'Manrope', sans-serif;
}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #0d131d; border-right: 1px solid var(--line);}
[data-testid="stSidebar"] * {font-family: 'Manrope', sans-serif;}
h1,h2,h3 {font-family: 'Manrope', sans-serif !important; letter-spacing: -0.04em;}
h1 {font-weight: 800 !important; font-size: 2.35rem !important;}
h2 {font-weight: 800 !important;}
h3 {font-weight: 700 !important;}
p, label, .stCaption {color: var(--muted);}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #151e2b, #101722);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 18px;
}
div[data-testid="stMetricLabel"] {color: #9eacbd;}
div[data-testid="stMetricValue"] {color: #f4f7fb; font-family: 'DM Mono', monospace;}
.stSelectbox > div > div, .stTextInput > div > div {
    background: #111722; border-color: var(--line); color: var(--text);
}
.stButton > button, .stDownloadButton > button {
    background: var(--red); color: white; border: 0; border-radius: 8px;
    font-weight: 700; padding: 0.55rem 1rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #ff4b56; color: white; border: 0;
}
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
}
hr {border-color: var(--line);}
.gridline-brand {
    font-family: 'DM Mono', monospace; color: var(--red); font-size: .78rem;
    letter-spacing: .22em; font-weight: 500;
}
.gridline-sub {color: var(--muted); font-size: .9rem; margin-top: -.5rem;}
.section-tag {
    color: var(--gold); font-family: 'DM Mono', monospace; font-size: .72rem;
    letter-spacing: .16em; margin-bottom: .35rem;
}
.winner-card {
    background: linear-gradient(115deg, #202b3a, #121a26);
    border: 1px solid #35445a; border-left: 4px solid var(--gold);
    padding: 20px 22px; border-radius: 12px; margin: 8px 0 18px;
}
.winner-label {color: var(--gold); font: 500 .72rem 'DM Mono', monospace; letter-spacing: .15em;}
.winner-name {color: #fff; font-size: 1.8rem; font-weight: 800; margin-top: 4px;}
.small-note {color: var(--muted); font-size: .8rem;}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Data loading -----------------------------
st.sidebar.markdown('<div class="gridline-brand">GRIDLINE / BDA</div>', unsafe_allow_html=True)
st.sidebar.title("Dashboard")
data_dir_text = st.sidebar.text_input("CSV output folder", str(DEFAULT_DATA_DIR))
data_dir = Path(data_dir_text)
st.sidebar.caption("Use your output_bda_postqual folder or upload CSV exports.")

upload_labels = {
    "predictions": "Predictions CSV (required)",
    "winners": "Predicted winners CSV",
    "validation_metrics": "Validation metrics CSV",
    "validation_winners": "Validation winner comparison CSV",
    "validation_drivers": "Validation driver comparison CSV",
    "actual_evaluation": "Actual evaluation CSV",
    "actual_comparison": "Actual vs predicted driver CSV",
    "actual_winners": "Actual race winners CSV",
}
uploaded = {}
with st.sidebar.expander("Upload CSV files", expanded=not (data_dir / FILES["predictions"]).exists()):
    for key, label in upload_labels.items():
        uploaded[key] = st.file_uploader(label, type=["csv"], key=f"upload_{key}")

@st.cache_data(show_spinner=False)
def read_csv_path(path_string, modified):
    return pd.read_csv(path_string)

def load_data(key):
    path = data_dir / FILES[key]
    try:
        if path.exists():
            return read_csv_path(str(path), path.stat().st_mtime), f"Folder: {path.name}"
        if uploaded.get(key) is not None:
            return pd.read_csv(uploaded[key]), f"Uploaded: {uploaded[key].name}"
    except Exception as exc:
        st.sidebar.error(f"{FILES[key]}: {exc}")
    return None, "Not found"

data, sources = {}, {}
for key in FILES:
    data[key], sources[key] = load_data(key)

def numeric(df, columns):
    if df is None:
        return
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

def first_existing(df, names):
    if df is None:
        return None
    return next((name for name in names if name in df.columns), None)

def ensure_prediction_fields(df):
    df = df.copy()
    aliases = {
        "round": ["round", "Round"],
        "predicted_position": ["predicted_position", "prediction", "prediction_position"],
        "predicted_rank": ["predicted_rank", "predicted_position_rank", "rank"],
        "driver_name": ["driver_name", "driver", "full_name"],
        "race_name": ["race_name", "grand_prix", "gp_name", "name"],
        "qualifying_position": ["qualifying_position", "grid", "grid_position", "qualifying_grid"],
    }
    for target, candidates in aliases.items():
        if target not in df.columns:
            source = first_existing(df, candidates)
            if source:
                df[target] = df[source]
    if "driver_name" not in df.columns and "driverId" in df.columns:
        df["driver_name"] = df["driverId"].astype(str)
    numeric(df, ["round", "predicted_position", "predicted_rank", "qualifying_position"])
    if "predicted_rank" not in df.columns and "predicted_position" in df.columns and "round" in df.columns:
        df["predicted_rank"] = df.groupby("round")["predicted_position"].rank(method="first")
    if "race_name" not in df.columns and "round" in df.columns:
        df["race_name"] = "Round " + df["round"].fillna(0).astype(int).astype(str)
    return df

pred = data["predictions"]
if pred is None or pred.empty:
    st.markdown('<div class="gridline-brand">F1 RACE INTELLIGENCE</div>', unsafe_allow_html=True)
    st.title("GRIDLINE")
    st.warning(
        "Prediction CSV not found. Add "
        "`F1_BDA_PostQual_Predictions_R16_R23.csv` to the output folder "
        "or upload it from the sidebar."
    )
    st.stop()

pred = ensure_prediction_fields(pred)
required = ["round", "predicted_rank"]
missing = [c for c in required if c not in pred.columns]
if missing:
    st.error(f"Predictions CSV is missing required columns: {', '.join(missing)}")
    st.write("Available columns:", list(pred.columns))
    st.stop()
if "driver_name" not in pred.columns:
    pred["driver_name"] = "Driver " + pred.index.astype(str)

# Prepare supporting files.
for key in ["winners", "validation_winners", "validation_drivers",
            "actual_evaluation", "actual_comparison", "actual_winners"]:
    if data[key] is not None:
        numeric(data[key], ["round", "predicted_rank", "predicted_position",
                            "actual_position", "actual_rank", "absolute_error"])

# ----------------------------- Header and navigation -----------------------------
st.markdown('<div class="gridline-brand">F1 RACE INTELLIGENCE / 2026</div>', unsafe_allow_html=True)
st.title("Race Winner Prediction")
st.markdown('<div class="gridline-sub">BIG DATA ANALYTICS  /  POST-QUALIFYING RANDOM FOREST  /  SPARK MLLIB</div>', unsafe_allow_html=True)
st.divider()

page = st.sidebar.radio(
    "SECTIONS",
    ["Race Prediction Board", "Model Evaluation", "Actual vs Predicted"],
    label_visibility="visible",
)
st.sidebar.divider()
st.sidebar.markdown("**DATA STATUS**")
for key in ["predictions", "validation_metrics", "actual_comparison", "actual_evaluation"]:
    status = "Loaded" if data[key] is not None else "Missing"
    st.sidebar.caption(f"{key.replace('_', ' ').title()}: {status}")
with st.sidebar.expander("File details"):
    for key, filename in FILES.items():
        st.caption(f"{filename}: {sources[key]}")

# ----------------------------- Helpers for evaluation -----------------------------
def find_metric_value(df, candidates):
    if df is None or df.empty:
        return None, None
    row = df.iloc[0]
    col = first_existing(df, candidates)
    if col is None:
        return None, None
    value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
    return (float(value), col) if pd.notna(value) else (None, col)

def show_metric(df, label, candidates, percent=False):
    value, source_col = find_metric_value(df, candidates)
    if value is None:
        st.metric(label, "N/A")
    else:
        # Accuracy exports are stored as percentages in the notebook.
        display = f"{value:.2f}%" if percent else f"{value:.3f}"
        st.metric(label, display)

def display_table(df, columns=None):
    if df is None or df.empty:
        st.info("No matching records are available in the supplied CSV exports.")
        return
    view = df[columns].copy() if columns else df.copy()
    st.dataframe(view, use_container_width=True, hide_index=True)

# ============================================================
# 1. RACE PREDICTION BOARD
# ============================================================
if page == "Race Prediction Board":
    st.markdown('<div class="section-tag">01 / RACE FORECAST</div>', unsafe_allow_html=True)
    st.header("Race Prediction Board")

    rounds = sorted(int(x) for x in pred["round"].dropna().unique())
    if not rounds:
        st.error("No valid round values found in the predictions CSV.")
        st.stop()

    c1, c2 = st.columns([1, 2])
    with c1:
        selected_round = st.selectbox("Select Round", rounds)
    race_rows = pred[pred["round"] == selected_round].copy().sort_values("predicted_rank")
    gp_names = race_rows["race_name"].dropna().astype(str).unique() if "race_name" in race_rows else []
    gp_name = gp_names[0] if len(gp_names) else f"Round {selected_round}"
    with c2:
        st.markdown(f"### {gp_name}")
        st.caption(f"2026 SEASON  /  ROUND {selected_round:02d}  /  POST-QUALIFYING PREDICTION")

    winner = race_rows.iloc[0]
    winner_name = str(winner.get("driver_name", "Unknown"))
    st.markdown(
        f'<div class="winner-card"><div class="winner-label">PREDICTED RACE WINNER</div>'
        f'<div class="winner-name">{winner_name}</div>'
        f'<div class="small-note">Model-ranked P1 · Predicted finishing estimate: '
        f'{winner.get("predicted_position", "N/A")}</div></div>',
        unsafe_allow_html=True,
    )

    q_count = int(race_rows["qualifying_position"].notna().sum()) if "qualifying_position" in race_rows else 0
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Winner", winner_name)
    m2.metric("Drivers in Grid", len(race_rows))
    m3.metric("Qualifying Records", f"{q_count}/{len(race_rows)}")

    st.subheader("Predicted finishing order")
    show_cols = [c for c in ["predicted_rank", "driver_name", "qualifying_position",
                              "predicted_position", "team", "constructor_name"] if c in race_rows.columns]
    view = race_rows[show_cols].rename(columns={
        "predicted_rank": "Predicted Rank",
        "driver_name": "Driver",
        "qualifying_position": "Qualifying Position",
        "predicted_position": "Predicted Position",
        "team": "Team",
        "constructor_name": "Team",
    })
    display_table(view)

    if "predicted_position" in race_rows.columns:
        st.subheader("Predicted position estimates")
        chart = race_rows[["driver_name", "predicted_position"]].dropna().sort_values("predicted_position")
        if not chart.empty:
            fig = px.bar(chart, x="driver_name", y="predicted_position",
                         labels={"driver_name": "Driver", "predicted_position": "Predicted position"},
                         template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#edf2f8", margin=dict(l=10,r=10,t=20,b=10))
            fig.update_traces(marker_color="#ef3340")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Predicted winners across forecast rounds")
    winner_rows = data["winners"]
    if winner_rows is not None and not winner_rows.empty:
        display_table(winner_rows.sort_values("round") if "round" in winner_rows else winner_rows)
    else:
        derived = pred.sort_values("predicted_rank").groupby("round", as_index=False).first()
        display_table(derived[[c for c in ["round", "race_name", "driver_name", "predicted_position"] if c in derived]])
    st.download_button(
        "Download this race's prediction CSV",
        race_rows.to_csv(index=False).encode("utf-8"),
        file_name=f"F1_Round_{selected_round}_Predictions.csv",
        mime="text/csv",
    )
    st.caption("Predicted ranks are model estimates, not confirmed race results.")

# ============================================================
# 3. MODEL EVALUATION
# ============================================================
elif page == "Model Evaluation":
    st.markdown('<div class="section-tag">02 / VALIDATION</div>', unsafe_allow_html=True)
    st.header("Model Evaluation")
    st.caption("Chronological holdout validation results exported by the BDA notebook.")

    metrics = data["validation_metrics"]
    if metrics is None or metrics.empty:
        st.warning("Validation metrics CSV is missing. Upload F1_BDA_PostQual_Validation_Metrics.csv.")
    else:
        row = metrics.iloc[0]
        a, b, c, d, e = st.columns(5)
        metric_specs = [
            (a, "Winner Accuracy", ["winner_accuracy_percent", "winner_accuracy", "Winner Accuracy"], True),
            (b, "Top-10 Accuracy", ["top10_accuracy_percent", "top_10_accuracy_percent", "top10_accuracy"], True),
            (c, "MAE", ["MAE", "mae"], False),
            (d, "RMSE", ["RMSE", "rmse"], False),
            (e, "R²", ["R2", "r2", "r_squared"], False),
        ]
        for col, label, aliases, is_pct in metric_specs:
            value, _ = find_metric_value(metrics, aliases)
            col.metric(label, "N/A" if value is None else (f"{value:.2f}%" if is_pct else f"{value:.4f}"))

        st.subheader("Validation summary")
        display_table(metrics)

    st.subheader("Race-wise winner validation")
    validation_winners = data["validation_winners"]
    if validation_winners is not None and not validation_winners.empty:
        display_table(validation_winners)
        # If recognizable winner columns exist, calculate correctness for the visual.
        actual_col = first_existing(validation_winners, ["actual_winner", "actual_driver_name", "actual_winner_name"])
        predicted_col = first_existing(validation_winners, ["predicted_winner", "predicted_driver_name", "predicted_winner_name"])
        if actual_col and predicted_col:
            chart_df = validation_winners.copy()
            chart_df["Winner Prediction"] = chart_df[actual_col].astype(str).str.casefold() == chart_df[predicted_col].astype(str).str.casefold()
            chart_df["Result"] = chart_df["Winner Prediction"].map({True: "Correct", False: "Incorrect"})
            st.caption(f"Race records in validation comparison: {len(chart_df)}")
            counts = chart_df["Result"].value_counts().rename_axis("Result").reset_index(name="Races")
            fig = px.bar(counts, x="Result", y="Races", color="Result",
                         color_discrete_map={"Correct": "#43c59e", "Incorrect": "#ef3340"},
                         template="plotly_dark")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#edf2f8", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Validation winner comparison CSV is not available.")

    st.subheader("Driver-level validation comparison")
    validation_drivers = data["validation_drivers"]
    if validation_drivers is not None and not validation_drivers.empty:
        display_table(validation_drivers)
    else:
        st.info("Validation driver comparison CSV is not available.")

    st.caption("These are validation scores from the notebook's chronological holdout. They are separate from future-round actual-result evaluation.")

# ============================================================
# 4. ACTUAL VS PREDICTED
# ============================================================
else:
    st.markdown('<div class="section-tag">03 / RESULT COMPARISON</div>', unsafe_allow_html=True)
    st.header("Actual vs Predicted")
    st.caption("Comparison is shown only when actual race results have been exported and matched.")

    actual_eval = data["actual_evaluation"]
    if actual_eval is not None and not actual_eval.empty:
        st.subheader("Evaluation on available actual race results")
        a, b, c, d, e = st.columns(5)
        specs = [
            (a, "Winner Accuracy", ["winner_accuracy_percent", "winner_accuracy"], True),
            (b, "Top-10 Accuracy", ["top10_accuracy_percent", "top_10_accuracy_percent"], True),
            (c, "MAE", ["MAE", "mae"], False),
            (d, "RMSE", ["RMSE", "rmse"], False),
            (e, "R²", ["R2", "r2", "r_squared"], False),
        ]
        for col, label, aliases, pct in specs:
            value, _ = find_metric_value(actual_eval, aliases)
            col.metric(label, "N/A" if value is None else (f"{value:.2f}%" if pct else f"{value:.4f}"))
        display_table(actual_eval)
    else:
        st.info("Actual evaluation file is not available. Run the notebook's optional actual-results evaluation after adding the actual results CSV.")

    actual_winners = data["actual_winners"]
    if actual_winners is not None and not actual_winners.empty:
        st.subheader("Race-wise winner comparison")
        display_table(actual_winners)

    actual_driver = data["actual_comparison"]
    if actual_driver is not None and not actual_driver.empty:
        st.subheader("Driver-wise finishing position comparison")
        round_col = first_existing(actual_driver, ["round"])
        if round_col:
            available = sorted(int(x) for x in actual_driver[round_col].dropna().unique())
            chosen = st.selectbox("Filter by Round", ["All rounds"] + available)
            if chosen != "All rounds":
                actual_driver = actual_driver[actual_driver[round_col] == chosen]

        show = [c for c in [
            "round", "race_name", "predicted_rank", "predicted_driver_name",
            "actual_driver_name", "qualifying_position", "predicted_position",
            "actual_position", "absolute_error", "status"
        ] if c in actual_driver.columns]
        display_table(actual_driver[show] if show else actual_driver)

        actual_pos = first_existing(actual_driver, ["actual_position"])
        pred_pos = first_existing(actual_driver, ["predicted_position"])
        if actual_pos and pred_pos:
            plot_df = actual_driver[[actual_pos, pred_pos]].copy()
            plot_df[actual_pos] = pd.to_numeric(plot_df[actual_pos], errors="coerce")
            plot_df[pred_pos] = pd.to_numeric(plot_df[pred_pos], errors="coerce")
            plot_df = plot_df.dropna()
            if not plot_df.empty:
                st.subheader("Actual position vs predicted position")
                fig = px.scatter(plot_df, x=actual_pos, y=pred_pos,
                                 labels={actual_pos: "Actual finishing position",
                                         pred_pos: "Predicted finishing position"},
                                 template="plotly_dark")
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="#edf2f8")
                fig.update_traces(marker_color="#ef3340", marker_size=9)
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Actual vs predicted driver CSV is missing. Upload F1_BDA_PostQual_Actual_vs_Predicted.csv after exporting it from the notebook.")

st.divider()
st.markdown(
    '<div class="small-note">GRIDLINE · F1 BDA · Spark MLlib Random Forest Regression · '
    'Predictions are estimates and should not be treated as official race results.</div>',
    unsafe_allow_html=True,
)
