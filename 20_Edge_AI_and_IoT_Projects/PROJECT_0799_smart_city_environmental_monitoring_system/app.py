"""Locked Streamlit Studio for PROJECT_0799: Smart City Environmental Monitoring System."""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="PROJECT_0799 · Smart City Environmental Monitoring System",
    page_icon="⚡",
    layout="wide",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=799, locked=True)
