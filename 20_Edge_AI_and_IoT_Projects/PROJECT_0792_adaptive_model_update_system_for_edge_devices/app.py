"""Locked Streamlit Studio for PROJECT_0792: Adaptive Model Update System for Edge Devices."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="PROJECT_0792 · Adaptive Model Update System for Edge Devices",
    page_icon="⚡",
    layout="wide",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=792, locked=True)
