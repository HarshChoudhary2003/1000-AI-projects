"""Locked Streamlit Studio for PROJECT_0761: TinyML Image Classifier on Microcontroller."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="PROJECT_0761 · TinyML Image Classifier on Microcontroller",
    page_icon="⚡",
    layout="wide",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=761, locked=True)
