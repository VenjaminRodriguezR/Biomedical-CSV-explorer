import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score


def detect_target_type(y: pd.Series) -> str:
    """
    Detect whether the target should be treated as classification or regression.
    """
    y_clean = y.dropna()

    if y_clean.dtype == "object" or y_clean.dtype.name == "category":
        return "classification"

    unique_values = y_clean.nunique()

    if unique_values <= 10:
        return "classification"

    return "regression"


def run_random_forest_feature_selection(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    n_estimators: int = 300,
    max_depth: int | None = None,
    test_size: float = 0.25,
    random_state: int = 42
):
    """
    Run Random Forest feature selection using selected numeric features.

    Returns
    -------
    importance_df : pd.DataFrame
        Feature importance ranking.

    model_score : float
        Accuracy for classification or R2 for regression.

    target_type : str
        Either 'classification' or 'regression'.
    """

    selected_data = df[feature_columns + [target_column]].copy()
    selected_data = selected_data.dropna()

    if selected_data.empty:
        return None, None, None

    X = selected_data[feature_columns]
    y = selected_data[target_column]

    target_type = detect_target_type(y)

    if target_type == "classification":
        encoder = LabelEncoder()
        y_processed = encoder.fit_transform(y.astype(str))

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight="balanced"
        )

    else:
        y_processed = y.values

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )

    if len(selected_data) < 10:
        return None, None, None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_processed,
        test_size=test_size,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if target_type == "classification":
        model_score = accuracy_score(y_test, y_pred)
    else:
        model_score = r2_score(y_test, y_pred)

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["rank"] = importance_df.index + 1

    return importance_df, model_score, target_type