"""
Bengaluru House Price Predictor - Streamlit App (Dark Mode Redesign)
------------------------------------------------------------------------
Full dark-mode "fintech dashboard" style, distinct from prior light designs.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

MODEL_PATH = "house_price_predictor.pkl"
DATA_PATH = "Bengaluru_House_Data_clean.csv"
LOCATION_CLASSES_PATH = "location_classes.json"
AREA_TYPE_CLASSES_PATH = "area_type_classes.json"

FEATURE_ORDER = ["area_type", "location", "total_sqft", "bath", "balcony", "bhk"]

BG = "#0B0F14"
PANEL = "#141B22"
BORDER = "#2A2438"
ACCENT = "#9B6DFF"
ACCENT_DIM = "#2E1F52"
TEXT = "#E7EEF2"
SUBTEXT = "#8B98A5"

st.set_page_config(page_title="Bengaluru House Price Predictor", page_icon="\U0001F3D9", layout="wide")

st.markdown(f"""
<style>
    #MainMenu, footer, header {{visibility: hidden;}}

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], body {{
        background-color: {BG} !important;
        color: {TEXT} !important;
    }}

    [data-testid="stHeader"] {{
        background-color: {BG} !important;
    }}

    h1, h2, h3, h4, p, span, label, .stMarkdown {{
        color: {TEXT};
    }}

    .title-row {{
        display: flex;
        align-items: baseline;
        gap: 12px;
        margin-bottom: 0.2rem;
    }}
    .title-row h1 {{
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0;
    }}
    .subtitle {{
        color: {SUBTEXT};
        font-size: 0.95rem;
        margin-bottom: 1.6rem;
    }}

    .panel {{
        background: {PANEL};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
    }}

    .result-card {{
        background: linear-gradient(135deg, {ACCENT_DIM} 0%, {PANEL} 70%);
        border: 1px solid {ACCENT};
        border-radius: 10px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.2rem;
    }}
    .result-label {{
        color: {ACCENT};
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
    }}
    .result-amount {{
        font-size: 2.8rem;
        font-weight: 900;
        color: {TEXT};
        margin: 0.2rem 0;
    }}
    .result-sub {{
        color: {SUBTEXT};
        font-size: 0.9rem;
    }}

    div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input {{
        background-color: {PANEL} !important;
        color: {TEXT} !important;
        border: 1px solid {BORDER} !important;
    }}

    div[data-testid="stMetric"] {{
        background: {PANEL};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {SUBTEXT} !important;
    }}
    div[data-testid="stMetricValue"] {{
        color: {ACCENT} !important;
    }}

    .stSlider [data-baseweb="slider"] {{
        color: {ACCENT};
    }}

    button[kind="primary"], button[kind="primaryFormSubmit"] {{
        background-color: {ACCENT} !important;
        color: {BG} !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 800 !important;
    }}

    .streamlit-expanderHeader {{
        background: {PANEL} !important;
        color: {TEXT} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 8px;
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 8px;
    }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(LOCATION_CLASSES_PATH) as f:
        locations = json.load(f)
    with open(AREA_TYPE_CLASSES_PATH) as f:
        area_types = json.load(f)
    return locations, area_types


@st.cache_data
def load_reference_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


def build_features(area_type_idx, location_idx, total_sqft, bath, balcony, bhk):
    row = {
        "area_type": area_type_idx,
        "location": location_idx,
        "total_sqft": total_sqft,
        "bath": bath,
        "balcony": balcony,
        "bhk": bhk,
    }
    return pd.DataFrame([row])[FEATURE_ORDER]


st.markdown("""
<div class="title-row">
    <h1>Bengaluru House Price Predictor</h1>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="subtitle">Instant property valuation powered by a Random Forest model trained on real Bengaluru listings</div>', unsafe_allow_html=True)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at '{MODEL_PATH}'. Place it in the app folder.")
    st.stop()

model = load_model()
locations, area_types = load_classes()
ref_df = load_reference_data()

with st.form("estimator_form"):
    st.markdown("**Property details**")
    c1, c2, c3 = st.columns(3)

    with c1:
        location = st.selectbox("Location", sorted(locations))
        area_type = st.selectbox("Area Type", area_types)

    with c2:
        total_sqft = st.number_input("Total Sqft", min_value=200, max_value=10000, value=1200, step=50)
        bhk = st.slider("Bedrooms (BHK)", 1, 8, 3)

    with c3:
        bath = st.slider("Bathrooms", 1, 8, 2)
        balcony = st.slider("Balconies", 0, 4, 1)

    submitted = st.form_submit_button("Estimate Price", type="primary", use_container_width=True)

if submitted:
    loc_idx = locations.index(location)
    area_idx = area_types.index(area_type)

    X = build_features(area_idx, loc_idx, total_sqft, bath, balcony, bhk)
    pred_price = model.predict(X)[0]
    price_per_sqft = (pred_price * 100000) / total_sqft if total_sqft else 0

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    r1, r2 = st.columns([1, 1.4])
    with r1:
        st.markdown('<div class="result-label">Estimated Price</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-amount">Rs {pred_price:,.2f} L</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-sub">Rs {price_per_sqft:,.0f} per sqft - {bhk} BHK - {total_sqft:,} sqft - {location}</div>', unsafe_allow_html=True)

    with r2:
        if ref_df is not None:
            avg_price = ref_df["price"].mean()
            fig = go.Figure()
            fig.add_trace(go.Bar(y=["This property"], x=[pred_price], orientation="h", marker_color=ACCENT, name="Predicted"))
            fig.add_trace(go.Bar(y=["Market average"], x=[avg_price], orientation="h", marker_color=SUBTEXT, name="Average"))
            fig.update_layout(
                height=160, margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color=TEXT, showlegend=False, xaxis_title="Price (Lakhs)"
            )
            st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

st.write("")

with st.expander("Market Insights"):
    if hasattr(model.named_steps["model"], "feature_importances_"):
        importances = pd.Series(model.named_steps["model"].feature_importances_, index=FEATURE_ORDER).sort_values(ascending=True)
        fig_imp = px.bar(importances, orientation="h",
                          labels={"value": "Importance", "index": "Feature"},
                          color=importances.values, color_continuous_scale=[PANEL, ACCENT],
                          title="What drives predicted price the most?")
        fig_imp.update_layout(showlegend=False, coloraxis_showscale=False, height=380,
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=TEXT)
        st.plotly_chart(fig_imp, use_container_width=True)

    if ref_df is not None:
        c1, c2 = st.columns(2)
        with c1:
            fig_sqft = px.scatter(ref_df, x="total_sqft", y="price", color="bhk", title="Total Sqft vs Price")
            fig_sqft.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color=TEXT)
            st.plotly_chart(fig_sqft, use_container_width=True)
        with c2:
            top_locations = ref_df.groupby("location")["price"].mean().sort_values(ascending=False).head(10)
            fig_loc = px.bar(top_locations, orientation="h", title="Top 10 Locations by Average Price",
                              color_discrete_sequence=[ACCENT])
            fig_loc.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color=TEXT, showlegend=False)
            st.plotly_chart(fig_loc, use_container_width=True)
    else:
        st.info("Add the cleaned dataset CSV to the app folder to see market insight charts.")