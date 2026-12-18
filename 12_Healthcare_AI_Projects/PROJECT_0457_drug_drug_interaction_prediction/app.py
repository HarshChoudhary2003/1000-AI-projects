"""Locked Streamlit Studio for PROJECT_0457: Drug-Drug Interaction Checker."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from healthcare_core import render_cat12_studio

st.set_page_config(
    page_title="PROJECT_0457 · Drug-Drug Interaction Checker",
    page_icon="🩺",
    layout="wide",
)

if __name__ == "__main__":
    render_cat12_studio(default_num=457, locked=True)
