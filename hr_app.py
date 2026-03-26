import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from pathlib import Path

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MLB HR Predictor",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #f0f3f7; }

    /* Hide default Streamlit header chrome */
    #MainMenu, footer, header { visibility: hidden; }

    /* App header */
    .app-header {
        background: linear-gradient(135deg, #1a3a5c, #2563a8);
        padding: 22px 30px 18px 30px;
        border-radius: 14px;
        margin-bottom: 22px;
        color: white;
    }
    .app-header h1 { color: white !important; margin: 0; font-size: 28px; font-weight: 800; }
    .app-header p  { color: rgba(255,255,255,0.75); margin: 4px 0 0 0; font-size: 13px; }

    /* Cards */
    .card {
        background: white;
        border-radius: 12px;
        padding: 20px 22px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        margin-bottom: 18px;
    }
    .section-header {
        font-size: 11.5px;
        font-weight: 700;
        color: #1a3a5c;
        text-transform: uppercase;
        letter-spacing: 1px;
        border-bottom: 2px solid #2563a8;
        padding-bottom: 6px;
        margin-bottom: 14px;
    }

    /* Stat boxes */
    .stat-row { display: flex; gap: 14px; margin-bottom: 18px; }
    .stat-box {
        flex: 1;
        background: linear-gradient(135deg, #1a3a5c, #2563a8);
        color: white;
        border-radius: 10px;
        padding: 16px 12px;
        text-align: center;
    }
    .stat-val { font-size: 38px; font-weight: 800; line-height: 1; }
    .stat-lbl { font-size: 11px; opacity: 0.8; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 4px; }

    /* Prediction box */
    .pred-box {
        background: linear-gradient(135deg, #1a3a5c, #2563a8);
        color: white;
        border-radius: 14px;
        padding: 28px 20px;
        text-align: center;
        margin-bottom: 18px;
        box-shadow: 0 6px 20px rgba(37,99,168,0.35);
    }
    .pred-num  { font-size: 88px; font-weight: 800; line-height: 1; color: white; }
    .pred-lbl  { font-size: 13px; opacity: 0.8; text-transform: uppercase; letter-spacing: 1.2px; margin-top: 6px; }
    .pred-range { font-size: 12px; opacity: 0.6; margin-top: 6px; }

    /* Tier badge */
    .badge {
        display: inline-block; padding: 3px 12px;
        border-radius: 20px; font-size: 12px; font-weight: 700; color: white;
    }
    .badge-elite  { background: #c0392b; }
    .badge-power  { background: #e67e22; }
    .badge-solid  { background: #2563a8; }
    .badge-avg    { background: #7f8c8d; }

    /* Tab style */
    div[data-testid="stTabs"] button {
        font-weight: 600;
        font-size: 14px;
        color: #1a3a5c;
    }

    /* Slider */
    .stSlider > div > div { background: #2563a8; }

    /* Table */
    .stDataFrame { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "Home Run Data 23-25.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.lstrip("\ufeff")
    df.rename(columns={df.columns[0]: "player_name"}, inplace=True)
    features = [
        "exit_velocity_avg", "launch_angle_avg", "sweet_spot_percent",
        "barrel_batted_rate", "hard_hit_percent", "avg_best_speed",
        "avg_hyper_speed", "pull_percent", "groundballs_percent",
        "flyballs_percent", "linedrives_percent",
    ]
    cols = ["player_name", "player_id", "year", "home_run"] + features
    df = df[cols].copy()
    for c in ["home_run"] + features:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(inplace=True)
    return df, features

df, FEATURES = load_data()

FEAT_LABELS = {
    "exit_velocity_avg":   "Avg Exit Velocity (mph)",
    "launch_angle_avg":    "Avg Launch Angle (°)",
    "sweet_spot_percent":  "Sweet Spot %",
    "barrel_batted_rate":  "Barrel Rate %",
    "hard_hit_percent":    "Hard Hit %",
    "avg_best_speed":      "Avg Best Speed (mph)",
    "avg_hyper_speed":     "Avg Hyper Speed (mph)",
    "pull_percent":        "Pull %",
    "groundballs_percent": "Groundball %",
    "flyballs_percent":    "Flyball %",
    "linedrives_percent":  "Line Drive %",
}

TIER_COLORS = {
    "Elite (40+ HR)":   "#c0392b",
    "Power (30–39 HR)": "#e67e22",
    "Solid (20–29 HR)": "#2563a8",
    "Average (<20 HR)": "#7f8c8d",
}

# ── Train model ────────────────────────────────────────────────────────────────
@st.cache_resource
def train_model(df, features):
    X = df[features]
    y = df["home_run"]
    model = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    model.fit(X, y)
    preds = model.predict(X)
    rmse  = np.sqrt(mean_squared_error(y, preds))
    r2    = np.corrcoef(y, preds)[0, 1] ** 2
    return model, rmse, r2

model, RMSE, R2 = train_model(df, FEATURES)

# ── 2026 Projections ───────────────────────────────────────────────────────────
@st.cache_data
def build_projections(df, features, _model):
    p25 = df[df.year == 2025].copy()
    p24 = df[df.year == 2024][["player_id"] + features].add_suffix("_24").rename(columns={"player_id_24": "player_id"})
    p23 = df[df.year == 2023][["player_id"] + features].add_suffix("_23").rename(columns={"player_id_23": "player_id"})

    merged = p25.merge(p24, on="player_id", how="left").merge(p23, on="player_id", how="left")

    blended = merged.copy()
    for f in features:
        f24, f23 = f + "_24", f + "_23"
        has24 = merged[f24].notna()
        has23 = merged[f23].notna()
        blended[f] = np.where(
            has24 & has23,
            0.60 * merged[f] + 0.30 * merged[f24] + 0.10 * merged[f23],
            np.where(has24,
                     0.70 * merged[f] + 0.30 * merged[f24],
                     merged[f])
        )

    blended["pred_hr_2026"] = np.round(_model.predict(blended[features])).clip(1).astype(int)
    blended["tier"] = pd.cut(
        blended["pred_hr_2026"],
        bins=[0, 19, 29, 39, 999],
        labels=["Average (<20 HR)", "Solid (20–29 HR)", "Power (30–39 HR)", "Elite (40+ HR)"]
    )
    return blended.sort_values("pred_hr_2026", ascending=False).reset_index(drop=True)

proj = build_projections(df, FEATURES, model)

# ── Correlation data ───────────────────────────────────────────────────────────
cors = {f: df["home_run"].corr(df[f]) for f in FEATURES}
cor_df = pd.DataFrame({
    "feature": [FEAT_LABELS[f] for f in FEATURES],
    "r":       [round(cors[f], 3) for f in FEATURES],
    "r2":      [round(cors[f]**2, 3) for f in FEATURES],
}).sort_values("r", ascending=False)

imp_df = pd.DataFrame({
    "feature":    [FEAT_LABELS[f] for f in FEATURES],
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>⚾ MLB Home Run Predictor</h1>
  <p>Random Forest · 2023–2025 Statcast (408 player-seasons) · Projecting 2026 · Model R² = {r2:.3f} · RMSE ±{rmse:.1f} HR</p>
</div>
""".format(r2=R2, rmse=RMSE), unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 2026 MLB Projections", "🔬 What Produces Home Runs", "🎯 Custom Batter"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — 2026 PROJECTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # Stat summary boxes
    elite_n  = (proj.tier == "Elite (40+ HR)").sum()
    power_n  = (proj.tier == "Power (30–39 HR)").sum()
    hr_leader = proj.iloc[0]["player_name"]
    hr_top   = proj.iloc[0]["pred_hr_2026"]

    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-box"><div class="stat-val">{len(proj)}</div><div class="stat-lbl">Players Projected</div></div>
      <div class="stat-box"><div class="stat-val">{elite_n}</div><div class="stat-lbl">Elite (40+ HR)</div></div>
      <div class="stat-box"><div class="stat-val">{power_n}</div><div class="stat-lbl">Power (30–39 HR)</div></div>
      <div class="stat-box"><div class="stat-val">{hr_top}</div><div class="stat-lbl">Proj. HR Leader</div></div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])

    with col2:
        st.markdown('<div class="section-header">Filters</div>', unsafe_allow_html=True)
        tier_filter = st.selectbox("Tier", ["All"] + list(TIER_COLORS.keys()))
        top_n       = st.slider("Show top N players", 10, 145, 40, 5)
        st.markdown("---")
        st.markdown('<div class="section-header">HR Distribution</div>', unsafe_allow_html=True)
        fig_dist = px.histogram(
            proj, x="pred_hr_2026", nbins=20,
            color_discrete_sequence=["#2563a8"],
            labels={"pred_hr_2026": "Projected HR", "count": "# Players"},
        )
        fig_dist.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            bargap=0.05,
            height=220,
        )
        fig_dist.update_traces(marker_line_color="white", marker_line_width=0.5)
        st.plotly_chart(fig_dist, use_container_width=True)

    with col1:
        d = proj.copy()
        if tier_filter != "All":
            d = d[d.tier == tier_filter]
        d = d.head(top_n).sort_values("pred_hr_2026")

        fig_bar = go.Figure()
        for tier, color in TIER_COLORS.items():
            td = d[d.tier == tier]
            if len(td):
                fig_bar.add_trace(go.Bar(
                    x=td["pred_hr_2026"],
                    y=td["player_name"],
                    orientation="h",
                    name=tier,
                    marker_color=color,
                    text=td["pred_hr_2026"].astype(str) + " HR",
                    textposition="outside",
                    customdata=np.stack([
                        td["barrel_batted_rate"],
                        td["exit_velocity_avg"],
                        td["hard_hit_percent"],
                        td["home_run"],
                    ], axis=-1),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "2026 Proj: %{x} HR<br>"
                        "2025 Actual: %{customdata[3]} HR<br>"
                        "Barrel %: %{customdata[0]}<br>"
                        "Exit Velo: %{customdata[1]} mph<br>"
                        "Hard Hit %: %{customdata[2]}%"
                        "<extra></extra>"
                    )
                ))

        bar_height = max(400, top_n * 22)
        fig_bar.update_layout(
            barmode="overlay",
            height=bar_height,
            margin=dict(l=0, r=60, t=10, b=30),
            xaxis=dict(title="Projected Home Runs (2026)", showgrid=True, gridcolor="#eee", zeroline=False),
            yaxis=dict(title="", tickfont=dict(size=10)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", x=0.25, y=1.02),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Full table
    st.markdown('<div class="section-header" style="margin-top:8px">Full Projections Table</div>', unsafe_allow_html=True)
    display_df = proj[[
        "player_name", "home_run", "pred_hr_2026", "tier",
        "barrel_batted_rate", "exit_velocity_avg", "hard_hit_percent",
        "flyballs_percent", "pull_percent"
    ]].rename(columns={
        "player_name":        "Player",
        "home_run":           "2025 HR",
        "pred_hr_2026":       "2026 Proj HR",
        "tier":               "Tier",
        "barrel_batted_rate": "Barrel %",
        "exit_velocity_avg":  "Exit Velo",
        "hard_hit_percent":   "Hard Hit %",
        "flyballs_percent":   "Flyball %",
        "pull_percent":       "Pull %",
    })
    st.dataframe(display_df, use_container_width=True, height=400, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CORRELATIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Pearson Correlation with Home Runs (r)</div>', unsafe_allow_html=True)
        cor_sorted = cor_df.sort_values("r")
        fig_cor = go.Figure(go.Bar(
            x=cor_sorted["r"],
            y=cor_sorted["feature"],
            orientation="h",
            marker_color=["#e74c3c" if r < 0 else "#2563a8" for r in cor_sorted["r"]],
            text=[f"r = {r:.3f}" for r in cor_sorted["r"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>r = %{x:.3f}<extra></extra>",
        ))
        fig_cor.update_layout(
            height=400, margin=dict(l=0, r=80, t=10, b=30),
            xaxis=dict(title="Pearson r", range=[-0.6, 1.05], zeroline=True,
                       zerolinecolor="#bbb", showgrid=False),
            yaxis=dict(title=""),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cor, use_container_width=True)
        st.caption("r closer to ±1 = stronger linear relationship with HR total.")

    with col2:
        st.markdown('<div class="section-header">R² — % of HR Variance Explained (solo)</div>', unsafe_allow_html=True)
        r2_sorted = cor_df.sort_values("r2")
        colors_r2 = px.colors.sequential.Blues[3:]
        fig_r2 = go.Figure(go.Bar(
            x=r2_sorted["r2"],
            y=r2_sorted["feature"],
            orientation="h",
            marker_color=["#aac4e8" if i < len(r2_sorted)//2 else "#1a3a5c"
                          for i in range(len(r2_sorted))],
            text=[f"{round(r*100)}%" for r in r2_sorted["r2"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>R² = %{x:.3f} (%{text} of HR variance)<extra></extra>",
        ))
        fig_r2.update_layout(
            height=400, margin=dict(l=0, r=60, t=10, b=30),
            xaxis=dict(title="R² (solo predictor)", range=[0, 0.85],
                       tickformat=".0%", showgrid=False),
            yaxis=dict(title=""),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_r2, use_container_width=True)
        st.caption("How much of HR variation a single stat explains on its own.")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<div class="section-header">Random Forest Feature Importance (Combined Effect)</div>', unsafe_allow_html=True)
        imp_sorted = imp_df.sort_values("importance")
        fig_imp = go.Figure(go.Bar(
            x=imp_sorted["importance"],
            y=imp_sorted["feature"],
            orientation="h",
            marker_color="#e67e22",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        ))
        fig_imp.update_layout(
            height=400, margin=dict(l=0, r=10, t=10, b=30),
            xaxis=dict(title="Feature Importance", showgrid=False),
            yaxis=dict(title=""),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("How much each stat reduces prediction error across 500 decision trees.")

    with col4:
        st.markdown('<div class="section-header">Stat vs Home Runs — Scatter</div>', unsafe_allow_html=True)
        feat_choice = st.selectbox(
            "Select stat",
            options=FEATURES,
            format_func=lambda f: FEAT_LABELS[f],
            index=FEATURES.index("barrel_batted_rate"),
        )
        r_val = round(cors[feat_choice], 3)

        # Trendline via numpy
        x_data = df[feat_choice].values
        y_data = df["home_run"].values
        m, b = np.polyfit(x_data, y_data, 1)
        x_line = np.linspace(x_data.min(), x_data.max(), 100)
        y_line = m * x_line + b

        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(
            x=df[feat_choice], y=df["home_run"],
            mode="markers",
            marker=dict(color="#2563a8", opacity=0.5, size=7),
            text=df["player_name"] + " (" + df["year"].astype(str) + ")<br>" +
                 FEAT_LABELS[feat_choice] + ": " + df[feat_choice].astype(str) +
                 "<br>HR: " + df["home_run"].astype(str),
            hovertemplate="%{text}<extra></extra>",
            name="Players",
        ))
        fig_sc.add_trace(go.Scatter(
            x=x_line, y=y_line,
            mode="lines",
            line=dict(color="#e74c3c", width=2, dash="dash"),
            name=f"Trend (r={r_val})",
        ))
        fig_sc.update_layout(
            height=380,
            margin=dict(l=0, r=0, t=10, b=10),
            xaxis=dict(title=FEAT_LABELS[feat_choice], showgrid=True, gridcolor="#eee"),
            yaxis=dict(title="Home Runs", showgrid=True, gridcolor="#eee"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    # Key findings
    st.markdown("---")
    st.markdown('<div class="section-header">Key Findings</div>', unsafe_allow_html=True)
    kf1, kf2, kf3 = st.columns(3)
    with kf1:
        st.markdown("**🔴 Barrel Rate dominates (r = 0.829)**")
        st.markdown("Barrel rate explains **69%** of HR variance on its own — far more than any other stat. A batter barreling the ball consistently is the #1 power indicator.")
    with kf2:
        st.markdown("**🟠 Speed metrics are #2 (r ≈ 0.65)**")
        st.markdown("Avg Best Speed and Avg Hyper Speed are nearly tied as the second-strongest predictors. Raw bat-to-ball speed drives power output.")
    with kf3:
        st.markdown("**🔵 Flyball % > Launch Angle (r = 0.59 vs 0.40)**")
        st.markdown("Elevating the ball consistently matters more than average launch angle. Groundball % is a strong *negative* predictor (r = –0.43).")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — CUSTOM BATTER
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    # Slider ranges from data
    ranges = {f: (df[f].min(), df[f].max(), round(df[f].mean(), 1)) for f in FEATURES}

    col_sliders, col_output = st.columns([1, 2])

    with col_sliders:
        st.markdown('<div class="section-header">Input Batter Stats</div>', unsafe_allow_html=True)

        reset = st.button("↺ Reset to League Average")

        slider_vals = {}
        for f in FEATURES:
            lo, hi, avg = ranges[f]
            default = avg if reset else avg
            slider_vals[f] = st.slider(
                FEAT_LABELS[f],
                min_value=float(round(lo, 1)),
                max_value=float(round(hi, 1)),
                value=float(default),
                step=0.1,
            )

    with col_output:
        # Prediction
        input_row = pd.DataFrame([slider_vals])
        pred_hr   = int(round(max(1, model.predict(input_row)[0])))
        lo_hr     = max(0, pred_hr - round(RMSE))
        hi_hr     = pred_hr + round(RMSE)

        if pred_hr >= 40:
            tier_label, tier_class = "Elite Power Hitter", "badge-elite"
        elif pred_hr >= 30:
            tier_label, tier_class = "Power Hitter", "badge-power"
        elif pred_hr >= 20:
            tier_label, tier_class = "Solid Power", "badge-solid"
        else:
            tier_label, tier_class = "Below Average Power", "badge-avg"

        st.markdown(f"""
        <div class="pred-box">
            <div class="pred-lbl">Projected Home Runs</div>
            <div class="pred-num">{pred_hr}</div>
            <div class="pred-lbl"><span class="badge {tier_class}">{tier_label}</span></div>
            <div class="pred-range">Typical range: {lo_hr}–{hi_hr} HR &nbsp;|&nbsp; Model RMSE ±{RMSE:.1f}</div>
        </div>
        """, unsafe_allow_html=True)

        pcol1, pcol2 = st.columns(2)

        with pcol1:
            st.markdown('<div class="section-header">Percentile Ranks vs MLB</div>', unsafe_allow_html=True)
            pcts = {f: round((df[f] <= slider_vals[f]).mean() * 100) for f in FEATURES}
            pct_df = pd.DataFrame({
                "stat":       [FEAT_LABELS[f] for f in FEATURES],
                "percentile": [pcts[f] for f in FEATURES],
            }).sort_values("percentile")

            bar_colors = [
                "#27ae60" if p >= 80 else
                "#2563a8" if p >= 50 else
                "#e67e22" if p >= 20 else
                "#e74c3c"
                for p in pct_df["percentile"]
            ]
            fig_pct = go.Figure(go.Bar(
                x=pct_df["percentile"],
                y=pct_df["stat"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{p}th" for p in pct_df["percentile"]],
                textposition="outside",
                hovertemplate="%{y}: %{x}th percentile<extra></extra>",
            ))
            fig_pct.update_layout(
                height=360, margin=dict(l=0, r=50, t=10, b=20),
                xaxis=dict(title="Percentile", range=[0, 115], showgrid=False, zeroline=False),
                yaxis=dict(title="", tickfont=dict(size=11)),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig_pct, use_container_width=True)

        with pcol2:
            st.markdown('<div class="section-header">Where You Land — Barrel % vs HR</div>', unsafe_allow_html=True)
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Scatter(
                x=df["barrel_batted_rate"], y=df["home_run"],
                mode="markers",
                marker=dict(
                    color=df["flyballs_percent"],
                    colorscale="Blues",
                    size=df["hard_hit_percent"] / 5,
                    opacity=0.55,
                    colorbar=dict(title="Flyball %", thickness=10),
                ),
                text=df["player_name"] + " (" + df["year"].astype(str) + ")<br>"
                     + "Barrel: " + df["barrel_batted_rate"].astype(str) + "%<br>"
                     + "HR: " + df["home_run"].astype(str),
                hovertemplate="%{text}<extra></extra>",
                name="MLB Players",
            ))
            fig_comp.add_trace(go.Scatter(
                x=[slider_vals["barrel_batted_rate"]], y=[pred_hr],
                mode="markers",
                marker=dict(color="white", size=18, symbol="star",
                            line=dict(color="#e74c3c", width=3)),
                name="Your Batter",
                text=[f"Your Batter<br>Barrel: {slider_vals['barrel_batted_rate']}%<br>Proj HR: {pred_hr}"],
                hovertemplate="%{text}<extra></extra>",
            ))
            fig_comp.update_layout(
                height=360, margin=dict(l=0, r=0, t=10, b=10),
                xaxis=dict(title="Barrel Rate %", showgrid=True, gridcolor="#eee"),
                yaxis=dict(title="Home Runs", showgrid=True, gridcolor="#eee"),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=-0.18),
            )
            st.plotly_chart(fig_comp, use_container_width=True)
