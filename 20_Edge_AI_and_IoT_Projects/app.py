"""Unified Category 20: Edge AI & IoT Interactive Studio (0761-0800)."""
import streamlit as st
from edge_core import render_cat20_studio

st.set_page_config(
    page_title="Category 20 · Edge AI & IoT Studio (0761–0800)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

if __name__ == "__main__":
    render_cat20_studio(default_num=761, locked=False)
