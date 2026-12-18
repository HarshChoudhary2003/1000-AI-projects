"""Unified Category 12: Healthcare AI Interactive Studio & Workspace."""
import streamlit as st
from healthcare_core import render_cat12_studio

st.set_page_config(
    page_title="Category 12 · Healthcare AI Studio (0441–0480)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

if __name__ == "__main__":
    render_cat12_studio(default_num=441, locked=False)
