"""Locked Streamlit Studio for PROJECT_0476: Medical Entity Recognition (Bio-NER)."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from healthcare_core import render_cat12_studio

st.set_page_config(
    page_title="PROJECT_0476 · Medical Entity Recognition (Bio-NER)",
    page_icon="🩺",
    layout="wide",
)

if __name__ == "__main__":
    render_cat12_studio(default_num=476, locked=True)
