import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def run_pca(
    df: pd.DataFrame,
    selected_columns: list[str],
    scale_data: bool = True,
    n_components: int = 2
):
    """
    Run PCA on selected numeric columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    selected_columns : list[str]
        Numeric columns selected for PCA.

    scale_data : bool
        Whether to standardize features before PCA.

    n_components : int
        Number of PCA components.

    Returns
    -------
    pca_df : pd.DataFrame
        DataFrame containing PC scores.

    explained_variance_df : pd.DataFrame
        Explained variance by component.

    pca_model : PCA
        Fitted PCA model.
    """

    pca_input = df[selected_columns].copy()

    # PCA cannot handle missing values
    pca_input = pca_input.dropna()

    if pca_input.empty:
        return None, None, None

    if scale_data:
        scaler = StandardScaler()
        X = scaler.fit_transform(pca_input)
    else:
        X = pca_input.values

    pca_model = PCA(n_components=n_components)
    pca_scores = pca_model.fit_transform(X)

    component_names = [f"PC{i + 1}" for i in range(n_components)]

    pca_df = pd.DataFrame(
        pca_scores,
        columns=component_names,
        index=pca_input.index
    )

    explained_variance_df = pd.DataFrame({
        "component": component_names,
        "explained_variance_ratio": pca_model.explained_variance_ratio_,
        "explained_variance_percent": pca_model.explained_variance_ratio_ * 100
    })

    return pca_df, explained_variance_df, pca_model