import streamlit as st
import pandas as pd

from src.data_loader import load_csv
from src.cleaning import clean_column_names, remove_duplicates
from src.eda import get_basic_summary, get_missing_summary
from src.plots import (
    plot_missingness,
    plot_numeric_distribution,
    plot_categorical_counts,
    plot_correlation_heatmap,
    plot_group_boxplot,
    plot_pca_scatter,
    plot_feature_importance,
    plot_scatter_variables,
)

from src.pca_analysis import run_pca
from src.feature_selection import run_random_forest_feature_selection

if "rf_importance_df" not in st.session_state:
    st.session_state["rf_importance_df"] = None

if "rf_model_score" not in st.session_state:
    st.session_state["rf_model_score"] = None

if "rf_target_type" not in st.session_state:
    st.session_state["rf_target_type"] = None

if "recommended_pca_columns" not in st.session_state:
    st.session_state["recommended_pca_columns"] = None
st.set_page_config(
    page_title="Biomedical CSV Explorer",
    page_icon="🧬",
    layout="wide"
)

st.title("Biomedical CSV Explorer")
st.write(
    "Upload a biomedical CSV file and explore missing values, distributions, "
    "correlations, and group comparisons."
)

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = load_csv(uploaded_file)

    with st.sidebar:
        with st.expander("Cleaning options", expanded=True):
            clean_cols = st.checkbox("Clean column names", value=True)
            drop_duplicates = st.checkbox("Remove duplicate rows", value=True)

        all_dashboard_sections = [
            "Raw data preview",
            "Dataset summary",
            "Cleaned data preview",
            "Missing values",
            "Numeric distributions",
            "Categorical counts",
            "Correlation heatmap",
            "Scatter plot",
            "Group comparison",
            "Random Forest feature selection",
            "PCA",
            "Download cleaned data",
        ]

        with st.expander("Dashboard sections", expanded=True):
            selected_sections = st.multiselect(
                "Select sections to display",
                options=all_dashboard_sections,
                default=all_dashboard_sections,
                help="Choose only the analysis blocks you want to show."
            )

        with st.expander("Plot settings", expanded=False):
            plot_template = st.selectbox(
                "Plotly theme",
                options=[
                    "plotly_white",
                    "plotly",
                    "simple_white",
                    "ggplot2",
                    "seaborn",
                    "presentation"
                ],
                index=0
            )

            color_palette = st.selectbox(
                "Color palette",
                options=[
                    "Plotly",
                    "Viridis",
                    "Cividis",
                    "Plasma",
                    "Inferno",
                    "Turbo",
                    "Set1",
                    "Set2",
                    "Pastel",
                    "Dark24"
                ],
                index=0
            )

            heatmap_palette = st.selectbox(
                "Heatmap palette",
                options=[
                    "coolwarm",
                    "viridis",
                    "magma",
                    "plasma",
                    "cividis",
                    "rocket",
                    "vlag"
                ],
                index=0
            )

            plot_width = st.number_input(
                "Plot width",
                min_value=400,
                max_value=1800,
                value=1000,
                step=100
            )

            plot_height = st.number_input(
                "Plot height",
                min_value=300,
                max_value=1200,
                value=600,
                step=50
            )

            heatmap_width = st.number_input(
                "Heatmap width",
                min_value=5,
                max_value=20,
                value=10,
                step=1
            )

            heatmap_height = st.number_input(
                "Heatmap height",
                min_value=4,
                max_value=16,
                value=7,
                step=1
            )
            
    df_clean = df.copy()

    if clean_cols:
        df_clean = clean_column_names(df_clean)

    if drop_duplicates:
        df_clean = remove_duplicates(df_clean)
    
    numeric_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df_clean.select_dtypes(exclude=["number"]).columns.tolist()

    if "Raw data preview" in selected_sections:
        st.subheader("Raw data preview")
        st.dataframe(df.head())

    if "Dataset summary" in selected_sections:
        st.subheader("Dataset summary")
        summary = get_basic_summary(df)
        st.write(summary)

    if "Cleaned data preview" in selected_sections:
        st.subheader("Cleaned data preview")
        st.dataframe(df_clean.head())


    if "Missing values" in selected_sections:
        st.subheader("Missing values")
        missing_summary = get_missing_summary(df_clean)
        st.dataframe(missing_summary)

        if not missing_summary.empty:
            fig_missing = plot_missingness(
                missing_summary,
                color_palette=color_palette,
                template=plot_template,
                width=plot_width,
                height=plot_height
            )
            st.plotly_chart(fig_missing, use_container_width=True)

    if "Numeric distributions" in selected_sections:
        st.subheader("Numeric distributions")

        if numeric_cols:
            selected_num_col = st.selectbox("Select numeric column", numeric_cols)

            col1, col2, col3 = st.columns(3)

            with col1:
                show_kde = st.checkbox("Show KDE", value=True)

            with col2:
                outlier_mode = st.selectbox(
                    "Outlier handling",
                    options=["keep", "remove", "highlight"],
                    format_func=lambda x: {
                        "keep": "Keep outliers",
                        "remove": "Remove outliers",
                        "highlight": "Highlight outliers"
                    }[x]
                )

            with col3:
                iqr_multiplier = st.number_input(
                    "IQR multiplier",
                    min_value=0.5,
                    max_value=5.0,
                    value=1.5,
                    step=0.5
                )

            nbins = st.slider(
                "Number of histogram bins",
                min_value=10,
                max_value=100,
                value=40,
                step=5
            )

            fig_dist = plot_numeric_distribution(
                df_clean,
                selected_num_col,
                outlier_mode=outlier_mode,
                show_kde=show_kde,
                iqr_multiplier=iqr_multiplier,
                nbins=nbins,
                color_palette=color_palette,
                template=plot_template,
                width=plot_width,
                height=plot_height
            )

            st.plotly_chart(fig_dist, use_container_width=True)

        else:
            st.info("No numeric columns detected.")

    if "Categorical counts" in selected_sections:
        st.subheader("Categorical counts")

        if categorical_cols:
            selected_cat_col = st.selectbox("Select categorical column", categorical_cols)
            fig_cat = plot_categorical_counts(
                df_clean,
                selected_cat_col,
                color_palette=color_palette,
                template=plot_template,
                width=plot_width,
                height=plot_height
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("No categorical columns detected.")

    if "Correlation heatmap" in selected_sections:
        st.subheader("Correlation heatmap")

        if len(numeric_cols) >= 2:
            fig_corr = plot_correlation_heatmap(
                df_clean[numeric_cols],
                cmap=heatmap_palette,
                width=heatmap_width,
                height=heatmap_height
            )
            st.pyplot(fig_corr)
        else:
            st.info("At least two numeric columns are required for correlation analysis.")

    if "Group comparison" in selected_sections:
        st.subheader("Group comparison")

        if numeric_cols and categorical_cols:
            group_col = st.selectbox("Group column", categorical_cols, key="group_col")
            value_col = st.selectbox("Value column", numeric_cols, key="value_col")

            fig_box = plot_group_boxplot(
                df_clean,
                group_col,
                value_col,
                color_palette=color_palette,
                template=plot_template,
                width=plot_width,
                height=plot_height
            )
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Group comparison requires at least one categorical and one numeric column.")
        
    if "Random Forest feature selection" in selected_sections:
        st.subheader("Random Forest feature selection for PCA")

        if len(numeric_cols) >= 2:
            st.write(
                "Use Random Forest feature importance to identify variables that are most "
                "associated with a selected target. These variables can then be used as "
                "candidate inputs for PCA."
            )

            rf_target_col = st.selectbox(
                "Select target column",
                options=df_clean.columns.tolist(),
                key="rf_target_col",
                help="Use a biomedical outcome such as diagnosis, disease status, treatment group, or clinical score."
            )

            rf_candidate_features = [
                col for col in numeric_cols if col != rf_target_col
            ]

            rf_selected_features = st.multiselect(
                "Select candidate numeric features",
                options=rf_candidate_features,
                default=rf_candidate_features[: min(10, len(rf_candidate_features))],
                key="rf_selected_features"
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                rf_n_estimators = st.slider(
                    "Number of trees",
                    min_value=50,
                    max_value=1000,
                    value=300,
                    step=50,
                    key="rf_n_estimators"
                )

            with col2:
                rf_max_depth_option = st.selectbox(
                    "Max tree depth",
                    options=["None", 3, 5, 10, 20],
                    index=0,
                    key="rf_max_depth_option"
                )

                rf_max_depth = None if rf_max_depth_option == "None" else int(rf_max_depth_option)

            with col3:
                rf_top_n = st.slider(
                    "Top features to recommend for PCA",
                    min_value=2,
                    max_value=max(2, min(30, len(rf_candidate_features))),
                    value=min(10, max(2, len(rf_candidate_features))),
                    step=1,
                    key="rf_top_n"
                )

            run_rf = st.button(
                "Run Random Forest feature selection",
                key="run_rf_button"
            )

            if run_rf:
                if len(rf_selected_features) < 2:
                    st.warning("Select at least two candidate features.")

                elif rf_target_col in rf_selected_features:
                    st.warning("The target column cannot also be used as a feature.")

                else:
                    importance_df, model_score, target_type = run_random_forest_feature_selection(
                        df=df_clean,
                        feature_columns=rf_selected_features,
                        target_column=rf_target_col,
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth
                    )

                    if importance_df is None:
                        st.warning(
                            "Random Forest feature selection could not be computed. "
                            "Check that the selected columns have enough complete rows."
                        )

                    else:
                        recommended_pca_columns = importance_df.head(rf_top_n)["feature"].tolist()

                        st.session_state["rf_importance_df"] = importance_df
                        st.session_state["rf_model_score"] = model_score
                        st.session_state["rf_target_type"] = target_type
                        st.session_state["recommended_pca_columns"] = recommended_pca_columns

                        st.success("Random Forest feature selection completed.")

            # Display saved RF results even after app reruns
            if st.session_state["rf_importance_df"] is not None:
                importance_df = st.session_state["rf_importance_df"]
                model_score = st.session_state["rf_model_score"]
                target_type = st.session_state["rf_target_type"]

                if target_type == "classification":
                    st.write("Model type: classification")
                    st.write(f"Validation accuracy: {model_score:.3f}")
                else:
                    st.write("Model type: regression")
                    st.write(f"Validation R²: {model_score:.3f}")

                st.dataframe(
                    importance_df.style.format({
                        "importance": "{:.4f}"
                    })
                )

                fig_importance = plot_feature_importance(
                    importance_df,
                    top_n=rf_top_n,
                    color_palette=color_palette,
                    template=plot_template,
                    width=plot_width,
                    height=plot_height
                )

                st.plotly_chart(fig_importance, use_container_width=True)

                st.write("Recommended PCA columns:")
                st.write(st.session_state["recommended_pca_columns"])

                if st.button("Clear RF results", key="clear_rf_results"):
                    st.session_state["rf_importance_df"] = None
                    st.session_state["rf_model_score"] = None
                    st.session_state["rf_target_type"] = None
                    st.session_state["recommended_pca_columns"] = None
                    st.rerun()

        else:
            st.info("Random Forest feature selection requires at least two numeric columns.")
            
    if "PCA" in selected_sections:
        st.subheader("Principal Component Analysis PCA")

        if len(numeric_cols) >= 2:
            st.write(
                "Select numeric columns to reduce dimensionality and visualize the main "
                "sources of variation in the dataset."
            )
            recommended_pca_columns = st.session_state.get("recommended_pca_columns")

            if recommended_pca_columns is not None:
                default_pca_columns = [
                    col for col in recommended_pca_columns if col in numeric_cols
                ]
            else:
                default_pca_columns = numeric_cols[: min(5, len(numeric_cols))]

            pca_columns = st.multiselect(
                "Select columns for PCA",
                options=numeric_cols,
                default=default_pca_columns,
                key="pca_columns"
            )

            col1, col2 = st.columns(2)

            with col1:
                scale_pca_data = st.checkbox(
                    "Standardize variables before PCA",
                    value=True,
                    help="Recommended when variables have different units or scales."
                )

            with col2:
                color_options = ["None"] + df_clean.columns.tolist()

                pca_color_col = st.selectbox(
                    "Color PCA by column",
                    options=color_options,
                    help="Optional. Use diagnosis, outcome, group, sex, treatment, or another metadata column."
                )

            if len(pca_columns) >= 2:
                pca_df, explained_variance_df, pca_model = run_pca(
                    df_clean,
                    selected_columns=pca_columns,
                    scale_data=scale_pca_data,
                    n_components=2
                )

                if pca_df is not None:
                    st.write("Explained variance")

                    st.dataframe(
                        explained_variance_df.style.format({
                            "explained_variance_ratio": "{:.4f}",
                            "explained_variance_percent": "{:.2f}%"
                        })
                    )

                    if pca_color_col != "None":
                        color_series = df_clean[pca_color_col]

                        fig_pca = plot_pca_scatter(
                            pca_df=pca_df,
                            explained_variance_df=explained_variance_df,
                            color_series=color_series,
                            color_column=pca_color_col,
                            color_palette=color_palette,
                            template=plot_template,
                            width=plot_width,
                            height=plot_height
                        )
                    else:
                        fig_pca = plot_pca_scatter(
                            pca_df=pca_df,
                            explained_variance_df=explained_variance_df,
                            color_palette=color_palette,
                            template=plot_template,
                            width=plot_width,
                            height=plot_height
                        )

                    st.plotly_chart(fig_pca, use_container_width=True)

                    with st.expander("PCA details"):
                        st.write("Rows used for PCA after removing missing values:")
                        st.write(pca_df.shape[0])

                        st.write("Columns used:")
                        st.write(pca_columns)

                        loadings_df = pd.DataFrame(
                            pca_model.components_.T,
                            columns=["PC1", "PC2"],
                            index=pca_columns
                        )

                        st.write("PCA loadings")
                        st.dataframe(loadings_df.style.format("{:.4f}"))

                else:
                    st.warning(
                        "PCA could not be computed because the selected columns contain no valid complete rows."
                    )

            else:
                st.info("Select at least two numeric columns to run PCA.")

        else:
            st.info("PCA requires at least two numeric columns.")
    
    if "Scatter plot" in selected_sections:
        st.subheader("Scatter plot")

        if len(numeric_cols) >= 2:
            col1, col2, col3 = st.columns(3)

            with col1:
                scatter_x_col = st.selectbox(
                    "X-axis variable",
                    options=numeric_cols,
                    key="scatter_x_col"
                )

            with col2:
                scatter_y_col = st.selectbox(
                    "Y-axis variable",
                    options=numeric_cols,
                    index=1 if len(numeric_cols) > 1 else 0,
                    key="scatter_y_col"
                )

            with col3:
                scatter_color_options = ["None"] + df_clean.columns.tolist()

                scatter_color_col = st.selectbox(
                    "Color by",
                    options=scatter_color_options,
                    key="scatter_color_col",
                    help="Optional. Use diagnosis, group, sex, treatment, outcome, or another variable."
                )

            if scatter_x_col == scatter_y_col:
                st.warning("Select two different variables for X and Y axes.")
            else:
                fig_scatter = plot_scatter_variables(
                    df=df_clean,
                    x_col=scatter_x_col,
                    y_col=scatter_y_col,
                    color_col=scatter_color_col,
                    color_palette=color_palette,
                    template=plot_template,
                    width=plot_width,
                    height=plot_height
                )

                st.plotly_chart(fig_scatter, use_container_width=True)

        else:
            st.info("Scatter plot requires at least two numeric columns.")
            
    if "Download cleaned data" in selected_sections:
        st.subheader("Download cleaned data")

        csv = df_clean.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download cleaned CSV",
            data=csv,
            file_name="cleaned_biomedical_data.csv",
            mime="text/csv"
        )

    else:
        st.info("Upload a CSV file to begin.")