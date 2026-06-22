
import pandas as pd


def get_basic_summary(df: pd.DataFrame) -> dict:
    """
    Return basic dataset information.
    """
    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numeric_columns": df.select_dtypes(include=["number"]).shape[1],
        "categorical_columns": df.select_dtypes(exclude=["number"]).shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return missing value count and percentage by column.
    """
    missing_count = df.isna().sum()
    missing_percent = (missing_count / len(df)) * 100

    missing_df = pd.DataFrame({
        "column": missing_count.index,
        "missing_count": missing_count.values,
        "missing_percent": missing_percent.values
    })

    missing_df = missing_df[missing_df["missing_count"] > 0]
    missing_df = missing_df.sort_values("missing_percent", ascending=False)

    return missing_df