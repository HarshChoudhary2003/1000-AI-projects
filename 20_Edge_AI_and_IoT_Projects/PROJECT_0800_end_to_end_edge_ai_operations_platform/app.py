"""Locked Streamlit Studio for PROJECT_0800: End-to-End Edge AI Operations Platform."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="PROJECT_0800 · End-to-End Edge AI Operations Platform",
    page_icon="⚡",
    layout="wide",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=800, locked=True)
