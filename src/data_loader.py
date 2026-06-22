
import pandas as pd


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV file uploaded through Streamlit.
    """
    try:
        return pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        return pd.read_csv(uploaded_file, encoding="latin-1")