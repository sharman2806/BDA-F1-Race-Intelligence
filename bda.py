import os
import html
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# APEX GP | F1 Race Winner Prediction - BDA Dashboard
# Keep this file beside the output_bda_postqual folder.
# ============================================================

st.set_page_config(
    page_title="APEX GP | Race Intelligence",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("F1_BDA_OUTPUT_DIR", str(BASE_DIR / "output_bda_postqual")))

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

# ----------------------------- Visual theme -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --bg:#07131b; --panel:#0d202b; --panel2:#112b38; --line:#1d3b49;
  --text:#eaf6f8; --muted:#8eabb7; --cyan:#45d6e8; --lime:#c7f36b;
  --orange:#ff9d5c; --good:#65e6b2; --bad:#ff6b79;
}
.stApp {
  background:
    radial-gradient(ellipse at 88% 0%, rgba(69,214,232,.12), transparent 32%),
    linear-gradient(180deg,#081721 0%,#061018 100%);
  color:var(--text); font-family:Inter,sans-serif;
}
.block-container {max-width:1500px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"] {background:#091923;border-right:1px solid #1b3744}
[data-testid="stSidebar"] * {font-family:Inter,sans-serif}
h1,h2,h3 {font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.035em!important;text-transform:uppercase}
h1 {font-size:3.25rem!important;font-weight:900!important;line-height:1!important}
h2 {font-size:2.1rem!important;font-weight:800!important}
h3 {font-size:1.45rem!important;font-weight:700!important}
p,label,.stCaption {color:var(--muted)}
[data-testid="stMetric"] {
  background:linear-gradient(145deg,#12303d,#0c202b);
  border:1px solid #24505e;border-radius:13px;padding:16px 18px;min-height:105px;
}
[data-testid="stMetricLabel"] {color:#9bb8c2!important;font-size:.75rem!important;text-transform:uppercase;letter-spacing:.1em;font-weight:700}
[data-testid="stMetricValue"] {color:#f3fcff!important;font-family:'IBM Plex Mono',monospace;font-size:1.65rem!important}
[data-testid="stMetricDelta"] {font-family:'IBM Plex Mono',monospace}
.stSelectbox>div>div {background:#0e2632;border:1px solid #28505e;color:#f2fbfd;border-radius:9px}
.stButton>button,.stDownloadButton>button {
  background:#45d6e8;color:#06202a;border:1px solid #45d6e8;border-radius:8px;
  font-weight:800;letter-spacing:.03em;padding:.62rem 1.1rem;
}
.stButton>button:hover,.stDownloadButton>button:hover {background:#c7f36b;color:#07131b;border-color:#c7f36b}
[data-testid="stDataFrame"] {border:1px solid #214451;border-radius:12px;overflow:hidden}
hr {border-color:#1d3b49!important;margin:1.4rem 0}
.apex-mark {font:600 .72rem 'IBM Plex Mono',monospace;color:var(--cyan);letter-spacing:.24em}
.apex-sub {font:500 .68rem 'IBM Plex Mono',monospace;color:#7595a2;letter-spacing:.16em;margin-top:.3rem}
.hero {
  position:relative;overflow:hidden;padding:28px 32px;margin:0 0 24px;
  border:1px solid #28515e;border-radius:17px;
  background:linear-gradient(110deg,rgba(69,214,232,.13),rgba(13,32,43,.97) 48%,rgba(20,47,57,.92));
}
.hero:after {
  content:'APEX';position:absolute;right:2%;top:-30px;
  font:900 150px 'Barlow Condensed',sans-serif;color:rgba(220,250,255,.035);
  letter-spacing:.02em;pointer-events:none;
}
.hero-kicker {font:600 .68rem 'IBM Plex Mono',monospace;color:var(--lime);letter-spacing:.22em}
.hero-title {font:900 2.8rem 'Barlow Condensed',sans-serif;color:#f3fcff;margin:.35rem 0 .15rem;letter-spacing:.03em}
.hero-desc {font-size:.88rem;color:#a6c1ca;max-width:760px}
.section-tag {font:600 .68rem 'IBM Plex Mono',monospace;color:var(--cyan);letter-spacing:.2em;margin:1rem 0 .35rem}
.winner-panel {
  background:linear-gradient(105deg,#123b48,#0d202b 72%);
  border:1px solid #2b6875;border-left:5px solid var(--lime);
  padding:22px 25px;border-radius:13px;margin:12px 0 18px;
}
.winner-label {font:600 .68rem 'IBM Plex Mono',monospace;color:var(--lime);letter-spacing:.2em}
.winner-name {font:800 2.25rem 'Barlow Condensed',sans-serif;color:#fff;text-transform:uppercase;margin-top:4px}
.muted-note {color:#91adb8;font-size:.78rem}
.podium-card {background:linear-gradient(145deg,#12303d,#0c202b);border:1px solid #24505e;border-radius:14px;padding:18px 18px 16px;min-height:160px;margin:8px 0 14px}
.podium-card.p1 {border-top:4px solid var(--lime)}
.podium-card.p2 {border-top:4px solid #a8c4cf}
.podium-card.p3 {border-top:4px solid #d18b61}
.podium-position {font:600 .68rem 'IBM Plex Mono',monospace;color:var(--cyan);letter-spacing:.18em}
.podium-driver {font:800 1.65rem 'Barlow Condensed',sans-serif;color:#f3fcff;text-transform:uppercase;margin:9px 0 4px}
.podium-detail {font-size:.78rem;color:#9bb8c2;line-height:1.7}
.leader-row {display:grid;grid-template-columns:54px minmax(130px,1.6fr) minmax(100px,1fr) 100px;gap:12px;align-items:center;background:#0d202b;border:1px solid #1e414e;border-radius:9px;padding:11px 14px;margin:7px 0}
.leader-rank {font:800 1.25rem 'Barlow Condensed',sans-serif;color:var(--lime)}
.leader-name {font-weight:700;color:#f3fcff}
.leader-meta {font-size:.74rem;color:#91adb8}
.leader-value {font:500 .82rem 'IBM Plex Mono',monospace;color:#dff8fb;text-align:right}
.status-chip {display:inline-block;padding:5px 9px;border:1px solid #34707c;border-radius:5px;color:#8eeaf2;background:#0c2b36;font:500 .65rem 'IBM Plex Mono',monospace;letter-spacing:.08em}
.side-label {font:600 .68rem 'IBM Plex Mono',monospace;color:var(--lime);letter-spacing:.17em}
.driver-row {background:#0d202b;border:1px solid #1e414e;border-radius:9px;padding:10px 13px;margin:6px 0}
div[data-testid="stAlert"] {border-radius:10px}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Data loading -----------------------------
@st.cache_data(show_spinner=False)
def read_csv_file(path_string, modified_time):
    return pd.read_csv(path_string)

def load_csv(key):
    path = DATA_DIR / FILES[key]
    if not path.exists():
        return None
    try:
        return read_csv_file(str(path), path.stat().st_mtime)
    except Exception as exc:
        st.sidebar.error(f"Could not read {path.name}: {exc}")
        return None

data = {key: load_csv(key) for key in FILES}

def first_existing(df, names):
    if df is None or df.empty:
        return None
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None

def numeric(df, columns):
    if df is not None:
        for name in columns:
            if name in df.columns:
                df[name] = pd.to_numeric(df[name], errors="coerce")

def fmt(value, digits=2):
    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"

def display_table(df, height=None):
    if df is None or df.empty:
        st.info("No records are available in this CSV export.")
    else:
        # Avoid passing height=None: some Streamlit Cloud versions reject it.
        st.dataframe(df, use_container_width=True, hide_index=True)

def metric_value(df, aliases):
    column = first_existing(df, aliases)
    if df is None or df.empty or column is None:
        return None
    value = pd.to_numeric(pd.Series([df.iloc[0][column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else None

def dark_chart(fig, height=390):
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0b202b",
        font=dict(color="#eaf6f8", family="Inter"),
        margin=dict(l=12,r=16,t=34,b=12),
        xaxis=dict(gridcolor="#1c3b48"), yaxis=dict(gridcolor="#1c3b48"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    return fig

def normalize_predictions(df):
    df = df.copy()
    aliases = {
        "round": ["round", "Round"],
        "predicted_rank": ["predicted_rank", "predicted_position_rank", "rank"],
        "predicted_position": ["predicted_position", "prediction", "prediction_position"],
        "driver_name": ["driver_name", "driver", "full_name"],
        "race_name": ["race_name", "grand_prix", "gp_name", "name"],
        "qualifying_position": ["qualifying_position", "grid", "grid_position"],
    }
    for target, candidates in aliases.items():
        if target not in df.columns:
            source = first_existing(df, candidates)
            if source:
                df[target] = df[source]
    if "driver_name" not in df.columns and "driverId" in df.columns:
        df["driver_name"] = df["driverId"].astype(str)
    numeric(df, ["round","predicted_rank","predicted_position","qualifying_position"])
    if "predicted_rank" not in df.columns and {"round","predicted_position"}.issubset(df.columns):
        df["predicted_rank"] = df.groupby("round")["predicted_position"].rank(method="first")
    if "race_name" not in df.columns and "round" in df.columns:
        df["race_name"] = "Round " + df["round"].fillna(0).astype(int).astype(str)
    return df

pred = data["predictions"]
if pred is None or pred.empty:
    st.sidebar.markdown('<div class="apex-mark">APEX GP / BDA</div>', unsafe_allow_html=True)
    st.markdown('<div class="apex-mark">APEX GP · RACE INTELLIGENCE</div>', unsafe_allow_html=True)
    st.title("Race forecast unavailable")
    st.error(f"Could not find {FILES['predictions']} inside `{DATA_DIR}`.")
    st.info("Place the output_bda_postqual folder beside bda.py in your GitHub repository, then redeploy.")
    st.stop()

pred = normalize_predictions(pred)
if not {"round","predicted_rank"}.issubset(pred.columns):
    st.error("Predictions CSV must contain round and predicted_rank (or compatible columns).")
    st.write("Columns found:", list(pred.columns))
    st.stop()
if "driver_name" not in pred.columns:
    pred["driver_name"] = "Driver " + pred.index.astype(str)

for key in FILES:
    numeric(data[key], ["round","predicted_rank","predicted_position","actual_position","actual_rank","absolute_error"])

# ----------------------------- Sidebar / Header -----------------------------
st.sidebar.markdown('<div class="apex-mark">APEX GP / BDA</div>', unsafe_allow_html=True)
st.sidebar.title("Race Control")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Race Prediction Board","Model Evaluation","Actual vs Predicted"],
)
st.sidebar.divider()
st.sidebar.markdown('<div class="side-label">DATA CONNECTION</div>', unsafe_allow_html=True)
st.sidebar.caption("CSV exports are read from the repository folder.")
st.sidebar.caption(f"Directory: {DATA_DIR.name}")
st.sidebar.markdown(
    f'<span class="status-chip">PREDICTIONS {"CONNECTED" if data["predictions"] is not None else "MISSING"}</span>',
    unsafe_allow_html=True
)
st.sidebar.caption("Post-Qualifying · Spark MLlib Random Forest")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">FORMULA 1 · 2026 SEASON · BDA PROJECT</div>
  <div class="hero-title">APEX GP / RACE INTELLIGENCE</div>
  <div class="hero-desc">Post-qualifying race forecasts, validation performance and predicted-versus-actual results.</div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 01 / RACE PREDICTION BOARD
# ============================================================
if page == "Race Prediction Board":
    st.markdown('<div class="section-tag">01 / GRID FORECAST</div>', unsafe_allow_html=True)
    st.header("Race Prediction Board")

    rounds = sorted(int(x) for x in pred["round"].dropna().unique())
    if not rounds:
        st.error("No valid rounds found in the predictions file.")
        st.stop()

    selected_round = st.selectbox("SELECT GRAND PRIX", rounds, format_func=lambda x: f"ROUND {x:02d}")
    race = pred[pred["round"] == selected_round].copy().sort_values("predicted_rank")
    race_names = race["race_name"].dropna().astype(str).unique() if "race_name" in race.columns else []
    race_name = race_names[0] if len(race_names) else f"Round {selected_round}"
    winner = race.iloc[0]

    left, right = st.columns([2.2,1])
    with left:
        st.markdown(f"### {race_name}")
        st.caption(f"2026 SEASON  /  ROUND {selected_round:02d}  /  POST-QUALIFYING MODEL")
    with right:
        st.markdown('<div style="text-align:right;padding-top:10px"><span class="status-chip">MODEL FORECAST</span></div>', unsafe_allow_html=True)

    # Public-facing ranks are ordinal positions (P1, P2, P3...), not the
    # Random Forest's continuous regression estimates (for example, 2.37).
    # The regression estimates are used internally to order the drivers only.
    race = race.reset_index(drop=True)
    race["display_rank"] = range(1, len(race) + 1)

    team_col = first_existing(race, ["team", "constructor_name", "constructor"])
    qualifying_col = first_existing(race, ["qualifying_position", "grid_position", "grid"])

    def public_text(value, fallback="—"):
        if value is None or pd.isna(value):
            return fallback
        return html.escape(str(value))

    # FDS-style podium cards with readable driver and team information.
    top_three = race.head(3)
    podium_cols = st.columns(3)
    podium_classes = ["p1", "p2", "p3"]
    for i, (_, driver_row) in enumerate(top_three.iterrows()):
        team_value = public_text(driver_row[team_col]) if team_col else "Team unavailable"
        q_value = fmt(driver_row[qualifying_col], 0) if qualifying_col else "N/A"
        podium_cols[i].markdown(
            f'<div class="podium-card {podium_classes[i]}">'
            f'<div class="podium-position">P{i + 1} · PREDICTED</div>'
            f'<div class="podium-driver">{public_text(driver_row.get("driver_name", "Unknown"))}</div>'
            f'<div class="podium-detail">{team_value}'
            f'<br>Qualifying position: <b>{q_value}</b></div></div>',
            unsafe_allow_html=True,
        )

    a,b,c,d = st.columns(4)
    a.metric("Predicted winner", str(winner.get("driver_name", "N/A")))
    b.metric("Drivers ranked", len(race))
    q_count = int(race[qualifying_col].notna().sum()) if qualifying_col else 0
    c.metric("Qualifying records", f"{q_count}/{len(race)}")
    d.metric("Forecast round", f"R{selected_round:02d}")

    st.subheader("Predicted finishing order")
    public_table = pd.DataFrame({
        "Predicted Rank": [f"P{rank}" for rank in race["display_rank"]],
        "Driver": race["driver_name"].fillna("Unknown").astype(str).values,
    })
    if team_col:
        public_table["Team"] = race[team_col].fillna("—").astype(str).values
    if qualifying_col:
        public_table["Qualifying Position"] = race[qualifying_col].map(
            lambda value: "—" if pd.isna(value) else str(int(value)) if float(value).is_integer() else fmt(value, 1)
        ).values
    display_table(public_table)

    st.subheader("Predicted winners · Rounds 16–23")
    winners = data["winners"]
    if winners is not None and not winners.empty:
        w_round = first_existing(winners, ["round", "Round"])
        w_name = first_existing(winners, ["driver_name", "predicted_winner", "predicted_driver_name", "winner", "driver"])
        w_race = first_existing(winners, ["race_name", "grand_prix", "gp_name", "name"])
        if w_round and w_name:
            winners_view = pd.DataFrame({
                "Round": winners[w_round],
                "Predicted Winner": winners[w_name].astype(str),
                "Predicted Rank": "P1",
            })
            if w_race:
                winners_view.insert(1, "Grand Prix", winners[w_race].astype(str))
            display_table(winners_view.sort_values("Round"))
        else:
            # Do not expose raw decimal regression estimates in the public view.
            safe_winners = winners.drop(columns=[c for c in winners.columns if str(c).strip().lower() in {
                "predicted_position", "prediction", "prediction_position", "predicted_rank"
            }], errors="ignore")
            display_table(safe_winners)
    else:
        derived = pred.sort_values("predicted_rank").groupby("round", as_index=False).first()
        winners_view = pd.DataFrame({
            "Round": derived["round"].astype(int),
            "Predicted Winner": derived["driver_name"].astype(str),
            "Predicted Rank": "P1",
        })
        if "race_name" in derived.columns:
            winners_view.insert(1, "Grand Prix", derived["race_name"].astype(str))
        display_table(winners_view.sort_values("Round"))

    st.download_button(
        "Download selected race predictions",
        public_table.to_csv(index=False).encode("utf-8"),
        file_name=f"F1_Round_{selected_round}_Predicted_Order.csv",
        mime="text/csv"
    )
    st.caption("Predicted ranks are generated by sorting the Random Forest's finishing-position estimates. These are model predictions, not official race results.")

# ============================================================
# 02 / MODEL EVALUATION
# ============================================================
elif page == "Model Evaluation":
    st.markdown('<div class="section-tag">02 / MODEL CHECK</div>', unsafe_allow_html=True)
    st.header("Model Evaluation")
    st.caption("Chronological validation results exported from the BDA notebook.")

    metrics = data["validation_metrics"]
    if metrics is None or metrics.empty:
        st.warning(f"Validation metrics file is missing: {FILES['validation_metrics']}")
    else:
        specs = [
            ("Winner accuracy",["winner_accuracy_percent","winner_accuracy","Winner Accuracy"],True),
            ("Top-10 accuracy",["top10_accuracy_percent","top_10_accuracy_percent","top10_accuracy"],True),
            ("MAE",["MAE","mae"],False),
            ("RMSE",["RMSE","rmse"],False),
            ("R²",["R2","r2","r_squared"],False),
        ]
        cards = st.columns(5)
        for card,(label,aliases,is_pct) in zip(cards,specs):
            value = metric_value(metrics,aliases)
            card.metric(label, "N/A" if value is None else (f"{value:.2f}%" if is_pct else f"{value:.4f}"))
        with st.expander("Validation metric details"):
            display_table(metrics)

    validation_winners = data["validation_winners"]
    if validation_winners is not None and not validation_winners.empty:
        st.subheader("Race-wise winner validation")
        actual_col = first_existing(validation_winners,["actual_winner","actual_driver_name","actual_winner_name"])
        predicted_col = first_existing(validation_winners,["predicted_winner","predicted_driver_name","predicted_winner_name"])
        if actual_col and predicted_col:
            chart_df = validation_winners.copy()
            chart_df["Result"] = chart_df.apply(
                lambda row: "Correct" if str(row[actual_col]).strip().casefold()==str(row[predicted_col]).strip().casefold() else "Incorrect",axis=1
            )
            counts = chart_df["Result"].value_counts().rename_axis("Result").reset_index(name="Races")
            fig = px.bar(counts,x="Result",y="Races",color="Result",
                         color_discrete_map={"Correct":"#65e6b2","Incorrect":"#ff6b79"})
            fig.update_layout(showlegend=False)
            st.plotly_chart(dark_chart(fig,300),use_container_width=True)
        display_table(validation_winners)
    else:
        st.info("Race-wise winner comparison is not available.")

    validation_drivers = data["validation_drivers"]
    if validation_drivers is not None and not validation_drivers.empty:
        st.subheader("Driver-level validation comparison")
        display_table(validation_drivers)
    else:
        st.info("Driver-level validation comparison is not available.")

    st.caption("Validation metrics are separate from the optional future-round actual-results evaluation.")

# ============================================================
# 03 / ACTUAL VS PREDICTED
# ============================================================
else:
    st.markdown('<div class="section-tag">03 / CLASSIFICATION REVIEW</div>', unsafe_allow_html=True)
    st.header("Actual vs Predicted")
    st.caption("This section uses actual-results exports generated after matching completed races.")

    actual_eval = data["actual_evaluation"]
    if actual_eval is not None and not actual_eval.empty:
        st.subheader("Actual-results evaluation")
        specs = [
            ("Winner accuracy",["winner_accuracy_percent","winner_accuracy"],True),
            ("Top-10 accuracy",["top10_accuracy_percent","top_10_accuracy_percent"],True),
            ("MAE",["MAE","mae"],False),
            ("RMSE",["RMSE","rmse"],False),
            ("R²",["R2","r2","r_squared"],False),
        ]
        cards = st.columns(5)
        for card,(label,aliases,is_pct) in zip(cards,specs):
            value = metric_value(actual_eval,aliases)
            card.metric(label,"N/A" if value is None else (f"{value:.2f}%" if is_pct else f"{value:.4f}"))
        with st.expander("Actual evaluation details"):
            display_table(actual_eval)
    else:
        st.info("Actual evaluation export is not available yet. This section will populate when actual race results are evaluated.")

    actual_winners = data["actual_winners"]
    if actual_winners is not None and not actual_winners.empty:
        st.subheader("Race-wise winner comparison")
        display_table(actual_winners)
    else:
        st.info("Actual race-winner comparison is not available.")

    actual_driver = data["actual_comparison"]
    if actual_driver is not None and not actual_driver.empty:
        st.subheader("Driver-wise finishing position comparison")
        round_col = first_existing(actual_driver,["round"])
        if round_col:
            rounds_actual = sorted(int(x) for x in actual_driver[round_col].dropna().unique())
            chosen = st.selectbox("FILTER ROUND",["All rounds"]+rounds_actual)
            if chosen != "All rounds":
                actual_driver = actual_driver[actual_driver[round_col] == chosen]

        show_cols = [c for c in [
            "round","race_name","predicted_rank","predicted_driver_name",
            "actual_driver_name","qualifying_position","predicted_position",
            "actual_position","absolute_error","status"
        ] if c in actual_driver.columns]
        display_table(actual_driver[show_cols] if show_cols else actual_driver)

        actual_pos = first_existing(actual_driver,["actual_position"])
        predicted_pos = first_existing(actual_driver,["predicted_position"])
        if actual_pos and predicted_pos:
            plot_df = actual_driver[[actual_pos,predicted_pos]].copy()
            plot_df[actual_pos] = pd.to_numeric(plot_df[actual_pos],errors="coerce")
            plot_df[predicted_pos] = pd.to_numeric(plot_df[predicted_pos],errors="coerce")
            plot_df = plot_df.dropna()
            if not plot_df.empty:
                st.subheader("Predicted position vs actual position")
                fig = px.scatter(plot_df,x=actual_pos,y=predicted_pos,
                                 labels={actual_pos:"Actual finishing position",predicted_pos:"Predicted finishing position"},
                                 color_discrete_sequence=["#45d6e8"])
                fig.add_trace(go.Scatter(x=[plot_df[actual_pos].min(),plot_df[actual_pos].max()],
                                         y=[plot_df[actual_pos].min(),plot_df[actual_pos].max()],
                                         mode="lines",name="Perfect prediction",
                                         line=dict(color="#c7f36b",dash="dash")))
                st.plotly_chart(dark_chart(fig,380),use_container_width=True)
    else:
        st.info("Actual vs predicted driver export is not available yet.")

st.divider()
st.markdown(
    '<div style="text-align:center;color:#6f929e;font:500 .68rem IBM Plex Mono,monospace;letter-spacing:.13em;padding:10px 0">'
    'APEX GP · BDA · SPARK MLLIB RANDOM FOREST · MODEL OUTPUTS ARE ESTIMATES</div>',
    unsafe_allow_html=True
)
