"""
Transfer Learning with Pre-Trained Models — Interactive Deep Learning Streamlit Studio (PROJECT_0087)
Run with: streamlit run app.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from dl_basic_core import render_cat03_studio  # noqa: E402

if __name__ == "__main__":
    render_cat03_studio(default_num=87, locked=True)
