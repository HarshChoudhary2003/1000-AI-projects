"""
Synthetic Data Generation and Validation — Interactive Streamlit Studio (PROJECT_0972)
Run with: streamlit run app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from meta_studio_core import render_project_studio  # noqa: E402

if __name__ == "__main__":
    render_project_studio(default_num=972, locked=True)
