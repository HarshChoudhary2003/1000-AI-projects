"""
XGBoost-Style Tabular Boosting — Interactive Applied ML Streamlit Studio (PROJECT_0073)
Run with: streamlit run app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ml_intermediate_core import render_cat02_studio  # noqa: E402

if __name__ == "__main__":
    render_cat02_studio(default_num=73, locked=True)
