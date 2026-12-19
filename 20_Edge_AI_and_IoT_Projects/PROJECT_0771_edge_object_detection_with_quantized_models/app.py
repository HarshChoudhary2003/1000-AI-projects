"""Locked Streamlit Studio for PROJECT_0771: Edge Object Detection with Quantized Models."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="PROJECT_0771 · Edge Object Detection with Quantized Models",
    page_icon="⚡",
    layout="wide",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=771, locked=True)
