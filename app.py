from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="CrowdVision", page_icon="CV", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

      html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        color: #e9edf7;
      }
      [data-testid="stAppViewContainer"] {
        background-color: #05070f;
        background-image: url("/app/static/bg-night-sky.jpg");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
      }
      [data-testid="stHeader"] {
        background: rgba(5, 7, 15, 0.72);
      }
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1460px;
        background: rgba(5, 7, 15, 0.78);
        backdrop-filter: blur(6px);
        -webkit-backdrop-filter: blur(6px);
        border-radius: 18px;
        border: 1px solid #1c2442;
        margin-top: 1.25rem;
        margin-bottom: 1.5rem;
      }
      [data-testid="stSidebar"] {
        background: rgba(5, 7, 15, 0.9);
        border-right: 1px solid #1c2442;
      }
      [data-testid="stSidebar"] * {
        color: #e9edf7;
      }
      h1, h2, h3 {
        font-family: 'Cormorant Garamond', Georgia, serif;
        color: #f3ece0;
        letter-spacing: 0.02em;
      }
      h1 {
        border-bottom: 1px solid #3a4470;
        padding-bottom: 0.35rem;
      }
      [data-testid="stMetric"] {
        background: rgba(12, 18, 36, 0.85);
        border: 1px solid #1c2442;
        padding: 12px 16px;
        border-radius: 14px;
        box-shadow: none;
      }
      [data-testid="stMetricLabel"] p {
        font-size: 0.9rem !important;
        color: #c6d0e4;
      }
      [data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        color: #e0a15a;
      }
      div.stButton > button {
        border: 1px solid #3a4470;
        background: transparent;
        color: #e9edf7;
        border-radius: 10px;
      }
      div.stButton > button:hover {
        border-color: #8ab4ff;
        color: #f3ece0;
      }
      div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 10px;
        background: #e0a15a;
        color: #1a1206;
        font-weight: 650;
      }
      div.stButton > button[kind="primary"]:hover {
        background: #f0b872;
        color: #1a1206;
      }
      [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #3a4470;
        background: rgba(12, 18, 36, 0.6);
        border-radius: 12px;
      }
      [data-testid="stContainer"] {
        border-radius: 16px;
      }
      input[type="radio"], input[type="checkbox"], [data-baseweb="slider"] {
        accent-color: #e0a15a;
      }
      a {
        color: #8ab4ff;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

from src.ui.common import configure_sidebar
from src.ui.dashboard import page_dashboard
from src.ui.image_analysis import page_image_analysis
from src.ui.video_analysis import page_video_analysis
from src.ui.tracking import page_tracking
from src.ui.crowd_density import page_crowd_density
from src.ui.model_comparison import page_model_comparison
from src.ui.zone_monitoring import page_zone_monitoring
from src.ui.reports import page_evaluation_reports


page, confidence, iou, image_size, device, weights = configure_sidebar()
if page == "Dashboard":
    page_dashboard()
elif page == "Image Analysis":
    page_image_analysis(device, weights, confidence, iou, image_size)
elif page == "Video Analysis":
    page_video_analysis(device, weights, confidence, iou, image_size)
elif page == "Tracking & Line Crossing":
    page_tracking(device, weights, confidence, iou, image_size)
elif page == "Crowd Density":
    page_crowd_density(device)
elif page == "Model Comparison":
    page_model_comparison(device, weights, confidence, iou, image_size)
elif page == "Zone Monitoring":
    page_zone_monitoring(device, weights, confidence, iou, image_size)
else:
    page_evaluation_reports()
