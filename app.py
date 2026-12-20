from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# -------------------------------------------------------------------
# Laptop Price AI | Streamlit application
# Keep this file in the same folder as laptop_price_model.joblib.
# Run: streamlit run app.py
# -------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "laptop_price_model.joblib"

st.set_page_config(
    page_title="Laptop Price AI",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Premium red / white / charcoal design system
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
      --red: #e11d48;
      --red-dark: #be123c;
      --ink: #111827;
      --muted: #64748b;
      --line: #e8eaf0;
      --surface: #ffffff;
      --soft: #fff1f2;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
      background:
        radial-gradient(circle at 88% 2%, rgba(225,29,72,.09), transparent 25rem),
        linear-gradient(180deg, #fff 0%, #f7f8fc 100%);
      color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(255,255,255,.78); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
      border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #f8fafc !important; }
    [data-testid="stSidebar"] .stCaption { color: #cbd5e1 !important; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
    .hero {
      position: relative; overflow: hidden; padding: 2rem 2.1rem;
      border-radius: 26px; color: white;
      background: linear-gradient(120deg, #991b1b 0%, #e11d48 52%, #fb7185 100%);
      box-shadow: 0 18px 45px rgba(190,18,60,.18);
      margin-bottom: 1.4rem;
    }
    .hero:after {
      content: ""; position:absolute; width:280px; height:280px; right:-65px; top:-120px;
      border:1px solid rgba(255,255,255,.22); border-radius:50%;
      box-shadow: 0 0 0 35px rgba(255,255,255,.05), 0 0 0 75px rgba(255,255,255,.04);
    }
    .eyebrow { text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:800; opacity:.82; }
    .hero h1 { font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4vw,3.3rem); line-height:1.08; margin:.55rem 0; color:white; }
    .hero p { max-width:650px; color:rgba(255,255,255,.88); font-size:1rem; margin:0; }
    .hero-chip { display:inline-flex; gap:.45rem; align-items:center; margin-top:1.15rem;
      padding:.42rem .75rem; border:1px solid rgba(255,255,255,.3); border-radius:99px;
      background:rgba(255,255,255,.13); font-size:.78rem; font-weight:700; }
    .panel {
      background:rgba(255,255,255,.94); border:1px solid var(--line); border-radius:20px;
      padding:1.25rem 1.35rem; box-shadow:0 8px 28px rgba(15,23,42,.045);
    }
    .section-kicker { color:var(--red); font-size:.72rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
    .section-title { font-family:'Space Grotesk',sans-serif; color:#111827; font-size:1.35rem; font-weight:700; margin:.2rem 0 .35rem; }
    .muted { color:var(--muted); font-size:.9rem; }
    .metric-card {
      background:white; border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem;
      box-shadow:0 7px 22px rgba(15,23,42,.035); min-height:104px;
    }
    .metric-label { color:#64748b; font-size:.78rem; font-weight:700; }
    .metric-value { font-family:'Space Grotesk',sans-serif; font-size:1.45rem; font-weight:700; color:#111827; margin-top:.25rem; }
    .status-dot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#22c55e; margin-right:7px; box-shadow:0 0 0 4px rgba(34,197,94,.12); }
    div.stButton > button {
      border:0; border-radius:12px; min-height:3rem; font-weight:800;
      background:linear-gradient(100deg,#be123c,#e11d48); color:white;
      box-shadow:0 8px 18px rgba(225,29,72,.2); transition:all .2s ease;
    }
    div.stButton > button:hover { transform:translateY(-2px); box-shadow:0 12px 24px rgba(225,29,72,.28); color:white; }
    div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] > div {
      border-radius:11px !important;
    }
    .prediction {
      background:linear-gradient(135deg,#111827,#263449); color:white; padding:1.5rem;
      border-radius:20px; position:relative; overflow:hidden;
    }
    .prediction:after { content:""; position:absolute; right:-30px; bottom:-95px; width:210px; height:210px;
      border:1px solid rgba(255,255,255,.15); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
    .prediction-label { color:#cbd5e1; font-size:.8rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
    .prediction-value { font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4vw,3rem); font-weight:700; color:white; margin:.35rem 0; }
    .prediction-note { color:#cbd5e1; font-size:.85rem; }
    .stProgress > div > div > div > div { background:linear-gradient(90deg,#be123c,#fb7185); }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place laptop_price_model.joblib beside app.py."
        )
    return joblib.load(MODEL_PATH)

# Sidebar
with st.sidebar:
    st.markdown("## 🔴 LAPTOP PRICE AI")
    st.caption("INTELLIGENT VALUATION SYSTEM")
    st.markdown("---")
    st.markdown("### Navigation")
    page = st.radio(
        "Choose a workspace",
        ["Price estimator", "About the model"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### System status")
    try:
        model = load_model()
        st.markdown('<span class="status-dot"></span>Model loaded and ready', unsafe_allow_html=True)
        st.caption("Pipeline: missing-value imputation → Linear Regression")
    except Exception as exc:
        model = None
        st.error("Model unavailable")
        st.caption(str(exc))
    st.markdown("---")
    st.caption("Built with Python · Streamlit · scikit-learn")

# Header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-powered pricing workspace</div>
      <h1>Know the value.<br>Make the smarter move.</h1>
      <p>Estimate a used laptop's selling price from its RAM, storage capacity and age.
      A trained machine-learning pipeline powers every prediction.</p>
      <div class="hero-chip">✦ MODEL ONLINE &nbsp;·&nbsp; INSTANT ESTIMATES</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Price estimator":
    left, right = st.columns([1.02, 1], gap="large")

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">01 / Device specifications</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Configure your laptop</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">Enter the device details below to generate an estimated market value.</div>', unsafe_allow_html=True)
        st.write("")

        ram = st.select_slider("RAM", options=[4, 8, 16, 32, 64], value=16, format_func=lambda x: f"{x} GB")
        storage = st.select_slider("Storage", options=[128, 256, 512, 1024, 2048], value=512, format_func=lambda x: f"{x} GB")
        age = st.slider("Laptop age", min_value=0, max_value=15, value=2, step=1, format="%d years")
        st.caption("Tip: use the device's actual installed RAM and storage capacity.")
        run_prediction = st.button("✦  Generate price estimate", use_container_width=True, disabled=(model is None))
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-kicker">02 / Intelligence output</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Your valuation</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted">The model returns an estimated price based on patterns learned from its training data.</div>', unsafe_allow_html=True)
        st.write("")

        if run_prediction and model is not None:
            with st.spinner("Running inference • preparing device features • calculating estimate..."):
                progress = st.progress(0, text="Initialising prediction engine")
                for pct, label in [(25, "Validating specifications"), (55, "Applying preprocessing pipeline"), (82, "Running regression inference"), (100, "Finalising estimate")]:
                    time.sleep(0.18)
                    progress.progress(pct, text=label)
                features = pd.DataFrame([{
                    "ram_gb": ram,
                    "storage_gb": storage,
                    "age_years": age,
                }])
                prediction_thousand = float(model.predict(features)[0])
                prediction_naira = prediction_thousand * 1000
                st.session_state["last_prediction"] = prediction_naira
                st.session_state["last_features"] = (ram, storage, age)
                progress.empty()

        if "last_prediction" in st.session_state:
            value = st.session_state["last_prediction"]
            r, s, a = st.session_state["last_features"]
            st.markdown(
                f"""
                <div class="prediction">
                  <div class="prediction-label">Estimated selling price</div>
                  <div class="prediction-value">₦{value:,.0f}</div>
                  <div class="prediction-note">For a {r} GB RAM · {s} GB storage · {a}-year-old laptop</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Model output</div><div class="metric-value">₦{value/1000:,.1f}k</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="metric-label">Device age</div><div class="metric-value">{a} years</div></div>', unsafe_allow_html=True)
            st.write("")
            st.download_button(
                "⬇ Download estimate (CSV)",
                data=pd.DataFrame([{
                    "ram_gb": r, "storage_gb": s, "age_years": a,
                    "predicted_price_naira": round(value, 2)
                }]).to_csv(index=False).encode("utf-8"),
                file_name="laptop_price_estimate.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.markdown(
                """
                <div class="panel" style="min-height:260px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;">
                  <div style="font-size:2.6rem;">⌁</div>
                  <div class="section-title">Awaiting device input</div>
                  <div class="muted">Your prediction will appear here after you run the estimator.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown(
        """
        <div class="panel">
          <div class="section-kicker">How it works</div>
          <div class="section-title">A complete ML pipeline, not just a formula</div>
          <div class="muted">Your saved artifact contains the preprocessing step and trained regression estimator.
          The app loads that artifact and sends new device details through the same pipeline.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif page == "About the model":
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Model documentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Inside the prediction engine</div>', unsafe_allow_html=True)
    st.write(
        "This application uses the saved Linear Regression pipeline trained for used-laptop "
        "price estimation. Its input features are RAM (GB), storage (GB), and age (years). "
        "The model target is price in thousands of naira; the app converts the result to naira."
    )
    st.markdown("**Pipeline stages**")
    st.markdown("1. `SimpleImputer(strategy='median')` — fills missing numeric values if present.")
    st.markdown("2. `LinearRegression()` — estimates the laptop price.")
    st.markdown("3. `joblib` — loads the fitted pipeline from disk.")
    st.warning(
        "The assignment dataset is synthetic. Treat estimates as a demonstration until "
        "the model is trained and validated on representative real sales data."
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    "<div style='text-align:center;color:#94a3b8;font-size:.78rem;padding:2rem 0 0;'>"
    "LAPTOP PRICE AI · MODEL-ASSISTED ESTIMATES · NOT A GUARANTEED MARKET QUOTE"
    "</div>",
    unsafe_allow_html=True,
)
