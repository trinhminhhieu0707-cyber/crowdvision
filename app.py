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
      .cv-stepper {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 0.75rem 0 1.25rem;
      }
      .cv-step {
        background: rgba(12, 18, 36, 0.85);
        border: 1px solid #1c2442;
        border-radius: 12px;
        padding: 10px 12px;
        color: #c6d0e4;
        font-size: 0.92rem;
        font-weight: 600;
      }
      .cv-step--active {
        border-color: #e0a15a;
        color: #f3ece0;
      }
      .cv-step--done {
        border-color: #3a6b54;
        color: #e9edf7;
      }
      .cv-zone-card {
        background: rgba(12, 18, 36, 0.85);
        border: 1px solid #1c2442;
        border-radius: 12px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
      .cv-zone-card-title {
        color: #f3ece0;
        font-weight: 700;
        font-size: 0.98rem;
      }
      .cv-zone-card-meta {
        color: #c6d0e4;
        font-size: 0.85rem;
        margin-top: 2px;
      }
      /* Sticky right preview column in Step 2; stack preview on top on narrow screens */
      [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) {
        align-items: flex-start;
      }
      [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) > [data-testid="stColumn"]:nth-child(2) {
        position: sticky;
        top: 1rem;
        align-self: flex-start;
      }
      [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) > [data-testid="stColumn"]:nth-child(2) img,
      [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) > [data-testid="stColumn"]:nth-child(2) iframe {
        max-height: 75vh;
        object-fit: contain;
      }
      @media (max-width: 900px) {
        [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) {
          flex-direction: column-reverse;
        }
        [data-testid="stHorizontalBlock"]:has(.cv-sticky-preview-anchor) > [data-testid="stColumn"]:nth-child(2) {
          position: static;
        }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

from src.ui.common import configure_sidebar
from src.ui.reports import page_evaluation_reports
from src.ui.video_analysis import page_video_analysis

page, confidence, iou, image_size, device, weights = configure_sidebar()
if page == "Giám sát":
    page_video_analysis(device, weights, confidence, iou, image_size)
else:
    page_evaluation_reports()
