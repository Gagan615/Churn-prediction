import streamlit as st
st.set_page_config(page_title="Churn Intel AI", layout="wide")

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)
from imblearn.over_sampling import SMOTE

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# Global Plotly style
pio.templates.default = "plotly_dark"

# Custom CSS: Teal/Dark Blue theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        font-size: 15px;
        line-height: 1.5;
    }
    .main {
        background: radial-gradient(circle at top left, #0f172a 0%, #020617 45%, #020617 100%);
        padding-top: 0.75rem;
        padding-bottom: 1.5rem;
    }
    .metric-card {
        background: rgba(15, 23, 42, 0.9);
        padding: 0.7rem 0.9rem;
        border-radius: 10px;
        border-left: 3px solid #14b8a6;
        margin: 0.35rem 0.15rem;
    }
    .winner-badge {
        background: linear-gradient(135deg, #14b8a6, #0f766e);
        color: white;
        padding: 0.9rem 1.3rem;
        border-radius: 12px;
        font-weight: 700;
        text-align: center;
        font-size: 0.98rem;
        box-shadow: 0 8px 30px rgba(20, 184, 166, 0.35);
        margin-top: 0.75rem;
    }
    .stExpander { background: rgba(15, 23, 42, 0.8); border-radius: 10px; }
    .stExpander > div[role="button"] { font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)


# ---------- Cached data load ----------
@st.cache_data
def load_sample_dataset():
    """Load sample CSV: check for synthetic_ibm_telco_50k.csv in cwd."""
    for name in ["synthetic_ibm_telco_50k.csv", "synthetic_ibm_telco_50k_v2.csv"]:
        path = os.path.join(os.getcwd(), name)
        if os.path.exists(path):
            return pd.read_csv(path)
    return None


# ---------- Preprocessing (notebook logic) ----------
def preprocess_data(df: pd.DataFrame):
    """Cleaning, feature selection, encoding, split, scale, SMOTE."""
    df_prep = df.copy()

    # 1. Drop irrelevant columns (only those present)
    drop_cols = [
        "CustomerID", "Count", "Country", "State", "City", "Zip Code",
        "Lat Long", "Latitude", "Longitude", "Churn Label", "Churn Score", "CLTV", "Churn Reason"
    ]
    existing_drop = [c for c in drop_cols if c in df_prep.columns]
    df_prep = df_prep.drop(columns=existing_drop, errors="ignore")

    if "Churn Value" not in df_prep.columns:
        raise ValueError("Target column 'Churn Value' not found.")

    # 2. Total Charges: numeric, fill NaN with median
    if "Total Charges" in df_prep.columns:
        df_prep["Total Charges"] = pd.to_numeric(df_prep["Total Charges"], errors="coerce")
        med = df_prep["Total Charges"].median()
        df_prep["Total Charges"] = df_prep["Total Charges"].fillna(med if not pd.isna(med) else 0)

    # Fill any remaining NaN in numeric columns with median
    for col in df_prep.select_dtypes(include=[np.number]).columns:
        if col != "Churn Value" and df_prep[col].isnull().any():
            df_prep[col] = df_prep[col].fillna(df_prep[col].median())
    df_prep = df_prep.fillna(0)

    # 3. Target and features
    y = df_prep["Churn Value"].astype(int).clip(0, 1)
    X = df_prep.drop("Churn Value", axis=1)

    if len(np.unique(y)) < 2:
        raise ValueError("Target 'Churn Value' must have at least two classes (0 and 1).")

    # 4. Encoding: get_dummies for categorical (drop_first=True)
    X = pd.get_dummies(X, drop_first=True)
    if X.shape[1] == 0:
        raise ValueError("No features left after encoding. Check your data columns.")

    # Align dtypes for SMOTE (no NaN)
    X = X.astype(np.float64)
    X = X.fillna(0)

    # 5. Split 80% train / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. MinMaxScaler (0-1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )
    X_train_scaled = X_train_scaled.fillna(0)
    X_test_scaled = X_test_scaled.fillna(0)

    # 7. SMOTE on training set only
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    return {
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "feature_names": list(X.columns),
    }


# ---------- Model training (cached) ----------
# Max training samples for SVM (RBF is O(n²); subsample to keep training under ~2 min)
SVM_MAX_TRAIN = 10000
# Fewer trees for faster RF (still accurate)
RF_N_ESTIMATORS = 50


@st.cache_resource
def train_all_models(X_train, y_train, X_test, y_test):
    """Train LR, RF, XGBoost, SVC and return metrics + trained models. SVM subsampled when large."""
    n_train = len(X_train)
    # Subsample for SVM when dataset is large (SVC is O(n²) and very slow on 40k+ rows)
    if n_train > SVM_MAX_TRAIN:
        rng = np.random.RandomState(42)
        idx = rng.choice(n_train, size=SVM_MAX_TRAIN, replace=False)
        if hasattr(X_train, "iloc"):
            X_train_svm, y_train_svm = X_train.iloc[idx], y_train.iloc[idx]
        else:
            X_train_svm, y_train_svm = X_train[idx], y_train[idx]
    else:
        X_train_svm, y_train_svm = X_train, y_train

    models_config = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=42)),
        ("XGBoost", XGBClassifier(n_estimators=100, random_state=42) if HAS_XGB else None),
        ("SVM", SVC(kernel="linear", probability=True, random_state=42)),
    ]
    models_config = [(n, m) for n, m in models_config if m is not None]

    results = []
    trained = {}

    for name, model in models_config:
        # Use subsampled data only for SVM when large
        if name == "SVM" and n_train > SVM_MAX_TRAIN:
            model.fit(X_train_svm, y_train_svm)
        else:
            model.fit(X_train, y_train)
        trained[name] = model
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)
        auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.5
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": auc,
        })

    return pd.DataFrame(results), trained


def encode_and_scale_single_row(raw_row_df: pd.DataFrame, feature_names: list, scaler: MinMaxScaler):
    """Encode a single raw row (same as preprocessing: get_dummies drop_first) and scale. Returns (1, n_features) array."""
    X = pd.get_dummies(raw_row_df, drop_first=True)
    row = pd.DataFrame(0.0, index=[0], columns=feature_names)
    for c in X.columns:
        if c in feature_names:
            row[c] = X[c].values[0]
    return scaler.transform(row)


# ---------- UI: Hero ----------
hero_col = st.container()
with hero_col:
    st.markdown(
        """
        <div style="text-align:center; margin-bottom: 0.75rem;">
            <div style="font-size:3.4rem; margin-bottom:0.25rem;">📡</div>
            <h2 style="margin-bottom:0.1rem; font-size:2.2rem;">Churn Intel AI</h2>
            <p style="opacity:0.9; font-size:0.98rem;">
                End‑to‑end Telco churn intelligence: ingest data, train multiple models, and explore why customers leave.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("How it works (Upload → Train → Analyze)"):
    st.markdown(
        """
        1. **Upload / Sample** — Provide your Telco churn dataset or use the built‑in sample.
        2. **Preprocess & Balance** — Clean, encode, scale, and apply SMOTE to handle class imbalance.
        3. **Train Models** — Compare Logistic Regression, Random Forest, XGBoost, and SVM side‑by‑side.
        4. **Deep Dive** — Inspect the winner’s confusion matrix, ROC curve, and key churn drivers.
        5. **Predict** — Use the **Predict Churn** tab for single‑customer predictions.
        """
    )

tab_pipeline, tab_predict = st.tabs(["Pipeline (Train & Evaluate)", "Predict Churn"])

with tab_pipeline:
    # ---------- Container A: Data Intelligence ----------
    data_container = st.container()
    with data_container:
        if "df" not in st.session_state:
            st.session_state["df"] = None

        st.subheader("📊 Data Intelligence")
        col_up, col_sample = st.columns([1, 1])
        with col_up:
            uploaded = st.file_uploader("Upload your Dataset (CSV)", type=["csv"], key="upload_csv")
        with col_sample:
            use_sample = st.button("Use Sample Dataset", key="btn_sample")

        if use_sample:
            loaded = load_sample_dataset()
            if loaded is not None:
                st.session_state["df"] = loaded
                st.info("Using built-in sample dataset `synthetic_ibm_telco_50k.csv`.")
                st.toast("Sample dataset loaded.")
            else:
                st.error("Sample file `synthetic_ibm_telco_50k.csv` not found in the app directory.")
        elif uploaded is not None:
            try:
                st.session_state["df"] = pd.read_csv(uploaded)
                st.success("Dataset uploaded successfully.")
                st.toast("Dataset uploaded.")
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

        df = st.session_state["df"]

        if df is not None:
            top_cols = st.columns([2, 1])
            with top_cols[0]:
                st.markdown("**Preview**")
                st.dataframe(df.head(), use_container_width=True)
            with top_cols[1]:
                st.markdown("**Key metrics**")
                m1, m2, m3 = st.columns(3)
                total_rows = df.shape[0]
                churn_rate = float(df["Churn Value"].mean() * 100) if "Churn Value" in df.columns else 0.0
                with m1:
                    st.metric("Rows", f"{total_rows:,}")
                with m2:
                    st.metric("Columns", f"{df.shape[1]}")
                with m3:
                    st.metric("Churn Rate (%)", f"{churn_rate:.1f}")

            # Correlation heatmap (numeric features)
            if "Churn Value" in df.columns:
                corr = df.select_dtypes(include=[np.number]).corr()
                if not corr.empty:
                    st.markdown("**Correlation heatmap (numeric features)**")
                    fig_corr = px.imshow(
                        corr,
                        color_continuous_scale="RdBu",
                        origin="lower",
                        aspect="auto",
                    )
                    fig_corr.update_traces(
                        hovertemplate="Feature X: %{x}<br>Feature Y: %{y}<br>Correlation: %{z:.2f}"
                    )
                    fig_corr.update_layout(height=400)
                    st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("Load or upload a dataset to begin.")

    # ---------- Container B: Model Training Arena ----------
    train_container = st.container()
    with train_container:
        st.subheader("🏋️ Model Training Arena")
        prep_data = None
        if df is not None:
            if st.button("Run Preprocessing", key="btn_preprocess"):
                with st.spinner("Preprocessing (clean, encode, split, scale, SMOTE)…"):
                    try:
                        prep_data = preprocess_data(df)
                        st.session_state["prep_data"] = prep_data
                        st.success("Preprocessing complete. You can now train models.")
                        st.toast("Preprocessing complete!")
                    except Exception as e:
                        st.error(f"Preprocessing failed: {e}")
                        import traceback

                        st.code(traceback.format_exc())
            if "prep_data" in st.session_state:
                prep_data = st.session_state["prep_data"]
        else:
            st.info("Load or upload a dataset in Data Intelligence first.")

        if prep_data is not None:
            n_train = len(prep_data["X_train_smote"])
            if n_train > SVM_MAX_TRAIN:
                st.caption(
                    f"💡 Training set has {n_train:,} rows. SVM will use a random subset of "
                    f"{SVM_MAX_TRAIN:,} for faster training (~1–3 min total)."
                )
            train_clicked = st.button("Train Models", key="btn_train")
            if train_clicked:
                progress = st.progress(0)
                status = st.empty()
                status.info("Training models…")

                def _progress_callback(done, total):
                    progress.progress(int(done / total * 100))

                try:
                    # Wrap train_all_models to update progress after each model
                    results_df, trained_models = train_all_models(
                        prep_data["X_train_smote"],
                        prep_data["y_train_smote"],
                        prep_data["X_test_scaled"],
                        prep_data["y_test"],
                    )
                    progress.progress(100)
                    status.empty()
                    st.session_state["results_df"] = results_df
                    st.session_state["trained_models"] = trained_models
                    st.toast("Model training complete!")
                except Exception as e:
                    status.empty()
                    st.error(str(e))

            if "results_df" in st.session_state and "trained_models" in st.session_state:
                results_df = st.session_state["results_df"]
                trained_models = st.session_state["trained_models"]
                results_df = results_df.sort_values("Accuracy", ascending=False).reset_index(drop=True)

                st.markdown("**Model comparison**")
                num_models = len(results_df)
                mcols = st.columns(num_models)
                best_model_name = results_df.iloc[0]["Model"]
                for idx, (_, row) in enumerate(results_df.iterrows()):
                    with mcols[idx]:
                        is_winner = row["Model"] == best_model_name
                        delta = "Best model" if is_winner else ""
                        st.metric(
                            row["Model"],
                            f"{row['Accuracy']:.4f}",
                            delta=delta,
                        )
                        st.caption(
                            f"F1: {row['F1-Score']:.4f} · Precision: {row['Precision']:.4f} · Recall: {row['Recall']:.4f}"
                        )
                st.dataframe(
                    results_df.style.highlight_max(subset=["Accuracy"], color="rgba(20, 184, 166, 0.3)"),
                    use_container_width=True,
                )

    # ---------- Container C: Deep Dive (Winner) ----------
    deep_container = st.container()
    with deep_container:
        st.subheader("🔍 Deep Dive — Best Model")
        if prep_data is not None and "results_df" in st.session_state and "trained_models" in st.session_state:
            results_df = st.session_state["results_df"]
            trained_models = st.session_state["trained_models"]
            best_row = results_df.loc[results_df["Accuracy"].idxmax()]
            best_name = best_row["Model"]
            best_acc = best_row["Accuracy"]
            best_model = trained_models[best_name]

            st.markdown(
                f'<div class="winner-badge">🏆 Best Model: {best_name} — Accuracy: {best_acc:.4f}</div>',
                unsafe_allow_html=True,
            )

            X_test = prep_data["X_test_scaled"]
            y_test = prep_data["y_test"]
            y_pred = best_model.predict(X_test)
            if hasattr(best_model, "predict_proba"):
                y_proba = best_model.predict_proba(X_test)[:, 1]
            else:
                # fall back to using predictions as scores
                y_proba = y_pred.astype(float)
            feature_names = prep_data["feature_names"]

            tab_cm, tab_roc = st.tabs(["Confusion Matrix", "ROC Curve"])
            with tab_cm:
                cm = confusion_matrix(y_test, y_pred)
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=cm,
                        x=["No Churn", "Churn"],
                        y=["No Churn", "Churn"],
                        colorscale="Teal",
                        text=cm,
                        texttemplate="%{text}",
                        textfont={"size": 14},
                    )
                )
                fig_cm.update_layout(
                    title=f"Confusion Matrix — {best_name}",
                    xaxis_title="Predicted",
                    yaxis_title="Actual",
                    height=400,
                )
                st.plotly_chart(fig_cm, use_container_width=True)

            with tab_roc:
                fpr, tpr, thresholds = roc_curve(y_test, y_proba)
                auc = roc_auc_score(y_test, y_proba)
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{best_name}",
                        line=dict(color="#14b8a6", width=2),
                        customdata=np.stack([thresholds], axis=-1),
                        hovertemplate=(
                            "False Positive Rate: %{x:.3f}<br>"
                            "True Positive Rate: %{y:.3f}<br>"
                            "Threshold: %{customdata[0]:.3f}<extra></extra>"
                        ),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random",
                        line=dict(dash="dash", color="gray"),
                        hoverinfo="skip",
                    )
                )
                fig_roc.update_layout(
                    title=f"ROC Curve — {best_name} (AUC = {auc:.3f})",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    height=400,
                )
                st.plotly_chart(fig_roc, use_container_width=True)

            st.subheader("Top Drivers of Churn")
            if hasattr(best_model, "feature_importances_"):
                imp = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=True).tail(15)
                fig_fi = px.bar(
                    imp,
                    x=imp.values,
                    y=imp.index,
                    orientation="h",
                    title=f"Feature Importance — {best_name}",
                    color=imp.values,
                    color_continuous_scale="Teal",
                )
                fig_fi.update_traces(
                    hovertemplate="Feature: %{y}<br>Importance: %{x:.2f}<extra></extra>"
                )
                fig_fi.update_layout(showlegend=False, yaxis_title="", height=450)
                st.plotly_chart(fig_fi, use_container_width=True)
            elif hasattr(best_model, "coef_"):
                coef = pd.Series(best_model.coef_[0], index=feature_names).reindex(feature_names).fillna(0)
                coef_abs = coef.abs().sort_values(ascending=True).tail(15)
                fig_coef = px.bar(
                    coef_abs,
                    x=coef_abs.values,
                    y=coef_abs.index,
                    orientation="h",
                    title=f"Top Coefficients (magnitude) — {best_name}",
                    color=coef_abs.values,
                    color_continuous_scale="Teal",
                )
                fig_coef.update_traces(
                    hovertemplate="Feature: %{y}<br>Importance: %{x:.2f}<extra></extra>"
                )
                fig_coef.update_layout(showlegend=False, yaxis_title="", height=450)
                st.plotly_chart(fig_coef, use_container_width=True)
            else:
                st.info("Feature importance not available for this model type.")

            st.subheader("💡 Business Insight")
            if hasattr(best_model, "feature_importances_"):
                top_feat = pd.Series(best_model.feature_importances_, index=feature_names).nlargest(5)
            elif hasattr(best_model, "coef_"):
                top_feat = pd.Series(best_model.coef_[0], index=feature_names).abs().nlargest(5)
            else:
                top_feat = pd.Series(dtype=float)

            if len(top_feat) > 0:
                names = list(top_feat.index)
                insight = (
                    f"The best model (**{best_name}**) is most influenced by: **{', '.join(names[:5])}**. "
                    "High **Support_Tickets** and **Monthly Charges** often increase churn risk; longer **Tenure** and **Two year** contracts tend to reduce it. "
                    "Use these levers to target at-risk customers with retention offers and better support."
                )
                st.markdown(insight)
            else:
                st.markdown(
                    "Train a model that supports feature importance (e.g. Random Forest or XGBoost) to see top drivers and business insights."
                )

# ---------- Predict Churn tab ----------
with tab_predict:
    st.header("Predict Churn")
    st.markdown("Enter customer features below. The model will predict whether the customer is likely to churn.")
    if "prep_data" not in st.session_state or "trained_models" not in st.session_state:
        st.warning("Please complete **Pipeline**: load data, run preprocessing, and train models. Then return here to predict.")
    else:
        prep_data = st.session_state["prep_data"]
        trained_models = st.session_state["trained_models"]
        results_df = st.session_state.get("results_df")
        if results_df is not None:
            best_name = results_df.loc[results_df["Accuracy"].idxmax(), "Model"]
        else:
            best_name = list(trained_models.keys())[0]
        model_choice = st.selectbox("Model to use", list(trained_models.keys()), index=list(trained_models.keys()).index(best_name) if best_name in trained_models else 0, key="predict_model")
        model = trained_models[model_choice]
        scaler = prep_data["scaler"]
        feature_names = prep_data["feature_names"]

        with st.form("predict_form"):
            st.subheader("Customer features")
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Female", "Male"], key="p_gender")
                senior = st.selectbox("Senior Citizen", ["No", "Yes"], key="p_senior")
                partner = st.selectbox("Partner", ["No", "Yes"], key="p_partner")
                dependents = st.selectbox("Dependents", ["No", "Yes"], key="p_dependents")
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=24, key="p_tenure")
                phone = st.selectbox("Phone Service", ["No", "Yes"], key="p_phone")
                multiple = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"], key="p_multiple")
            with c2:
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="p_internet")
                security = st.selectbox("Online Security", ["No", "No internet service", "Yes"], key="p_security")
                backup = st.selectbox("Online Backup", ["No", "No internet service", "Yes"], key="p_backup")
                device = st.selectbox("Device Protection", ["No", "No internet service", "Yes"], key="p_device")
                support = st.selectbox("Tech Support", ["No", "No internet service", "Yes"], key="p_support")
                streaming_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"], key="p_tv")
                streaming_movies = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"], key="p_movies")
            with c3:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="p_contract")
                paperless = st.selectbox("Paperless Billing", ["No", "Yes"], key="p_paperless")
                payment = st.selectbox("Payment Method", [
                    "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"
                ], key="p_payment")
                monthly = st.number_input("Monthly Charges", min_value=0.0, max_value=500.0, value=70.0, step=5.0, key="p_monthly")
                total = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=1500.0, step=100.0, key="p_total")
                support_tickets = st.number_input("Support Tickets", min_value=0, max_value=20, value=0, key="p_tickets")

            submitted = st.form_submit_button("Predict Churn")
            if submitted:
                raw = pd.DataFrame([{
                    "Gender": gender,
                    "Senior Citizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "Tenure Months": tenure,
                    "Phone Service": phone,
                    "Multiple Lines": multiple,
                    "Internet Service": internet,
                    "Online Security": security,
                    "Online Backup": backup,
                    "Device Protection": device,
                    "Tech Support": support,
                    "Streaming TV": streaming_tv,
                    "Streaming Movies": streaming_movies,
                    "Contract": contract,
                    "Paperless Billing": paperless,
                    "Payment Method": payment,
                    "Monthly Charges": monthly,
                    "Total Charges": total,
                    "Support_Tickets": support_tickets,
                }])
                try:
                    X_row = encode_and_scale_single_row(raw, feature_names, scaler)
                    pred = model.predict(X_row)[0]
                    proba = model.predict_proba(X_row)[0, 1] if hasattr(model, "predict_proba") else float(pred)
                    churn_label = "Yes" if pred == 1 else "No"
                    st.success(f"**Prediction: Churn = {churn_label}** (probability: {proba:.2%})")
                    if pred == 1:
                        st.info("This customer is at risk. Consider retention offers or support outreach.")
                    else:
                        st.info("This customer is predicted to stay.")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

# ---------- Footer ----------
st.markdown("---")
st.caption("Telco Churn Intelligence AI — Built with Streamlit & Plotly")
