import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean cards and metrics
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #14345C 0%, #21618C 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }
    .prediction-card-churn {
        background-color: #FDEDEC;
        border-left: 6px solid #C0392B;
        padding: 1.25rem;
        border-radius: 8px;
        color: #78281F;
    }
    .prediction-card-active {
        background-color: #EAFAF1;
        border-left: 6px solid #1E8449;
        padding: 1.25rem;
        border-radius: 8px;
        color: #145A32;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Feature Engineering Helper
# -----------------------------------------------------------------------------
def engineer_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df_out = df_in.copy()
    df_out["Total_Service_Revenue"] = (
        df_out["Aggregate_SMS_Rev"] + df_out["Aggregate_Data_Rev"]
    )
    df_out["Onnet_Offnet_Revenue_Ratio"] = (
        df_out["Aggregate_ONNET_REV"]
        / df_out["Aggregate_OFFNET_REV"].replace(0, np.nan)
    )
    df_out["Revenue_Per_Call"] = (
        df_out["Aggregate_Total_Rev"]
        / df_out["Aggregate_Calls"].replace(0, np.nan)
    )
    df_out["Data_Revenue_Share"] = (
        df_out["Aggregate_Data_Rev"]
        / df_out["Aggregate_Total_Rev"].replace(0, np.nan)
    )
    df_out["User_Type_Changed"] = (
        df_out["august_user_type"].fillna("Unknown")
        != df_out["september_user_type"].fillna("Unknown")
    ).astype(int)
    df_out["Favourite_Operator_Changed"] = (
        df_out["august_favourite_operator"].fillna("Unknown")
        != df_out["september_favourite_operator"].fillna("Unknown")
    ).astype(int)
    return df_out


# -----------------------------------------------------------------------------
# Data Loading & Multi-Model Training Cache
# -----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    possible_paths = [
        "South Asian Wireless Telecom Operator (SATO 2015).csv",
        os.path.join("dataset", "South Asian Wireless Telecom Operator (SATO 2015).csv"),
    ]
    csv_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if csv_path is None:
        return None

    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().reset_index(drop=True)

    cat_cols = ["aug_user_type", "sep_user_type", "aug_fav_a", "sep_fav_a"]
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    df = df.rename(
        columns={
            "aug_user_type": "august_user_type",
            "sep_user_type": "september_user_type",
            "aug_fav_a": "august_favourite_operator",
            "sep_fav_a": "september_favourite_operator",
        }
    )
    df = engineer_features(df)
    return df


@st.cache_resource
def train_all_models(df: pd.DataFrame):
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].map({"Active": 0, "Churned": 1}).astype(int)

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    # Tuned configurations matching notebook results
    classifiers = {
        "XGBoost": XGBClassifier(
            n_estimators=249,
            max_depth=4,
            learning_rate=0.02717,
            subsample=0.7,
            colsample_bytree=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=287,
            max_depth=10,
            min_samples_split=11,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            min_samples_split=13,
            min_samples_leaf=6,
            class_weight="balanced",
            random_state=42,
        ),
        "SVM": SVC(
            C=6.7966,
            gamma=0.000168,
            kernel="linear",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            C=0.9847,
            max_iter=2000,
            random_state=42,
        ),
    }

    trained_pipelines = {}
    metrics_list = []
    confusion_matrices = {}

    for name, clf in classifiers.items():
        pipe = Pipeline(
            steps=[("preprocessor", preprocessor), ("classifier", clf)]
        )
        # Use pre-saved XGBoost model if present on disk
        if name == "XGBoost" and os.path.exists("customer_churn_best_model.pkl"):
            try:
                pipe = joblib.load("customer_churn_best_model.pkl")
            except Exception:
                pipe.fit(X_train, y_train)
        else:
            pipe.fit(X_train, y_train)

        trained_pipelines[name] = pipe
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        metrics_list.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
            }
        )
        confusion_matrices[name] = confusion_matrix(y_test, y_pred)

    metrics_df = (
        pd.DataFrame(metrics_list)
        .sort_values(by="F1 Score", ascending=False)
        .reset_index(drop=True)
    )
    return trained_pipelines, metrics_df, confusion_matrices, X_test, y_test


def get_feature_importance_df(pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [f"Feature_{i}" for i in range(30)]

    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
    else:
        return pd.DataFrame()

    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


# -----------------------------------------------------------------------------
# Load Data & Models
# -----------------------------------------------------------------------------
df = load_dataset()
saved_pkl_exists = os.path.exists("customer_churn_best_model.pkl")

if df is not None:
    trained_pipelines, live_metrics_df, confusion_matrices, X_test, y_test = (
        train_all_models(df)
    )
elif saved_pkl_exists:
    trained_pipelines = {"XGBoost": joblib.load("customer_churn_best_model.pkl")}
    live_metrics_df = pd.DataFrame(
        [
            {
                "Model": "XGBoost",
                "Accuracy": 0.7700,
                "Precision": 0.7673,
                "Recall": 0.7750,
                "F1 Score": 0.7711,
                "ROC-AUC": 0.8514,
            }
        ]
    )
    confusion_matrices = {}
else:
    st.error(
        "Dataset CSV ('South Asian Wireless Telecom Operator (SATO 2015).csv') or saved model ('customer_churn_best_model.pkl') not found in the app directory."
    )
    st.stop()

# -----------------------------------------------------------------------------
# Header & Sidebar Navigation
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📡 Telecom Customer Churn Prediction System</h1>
      
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Select Module:",
    [
        "🔮 Churn Prediction",
        "⭐ Feature Importance",
        "📊 Data Visualizations",
        "🏆 Model Performance",
    ],
)

st.sidebar.markdown("---")
selected_model_name = st.sidebar.selectbox(
    "🤖 Choose Prediction Model:",
    list(trained_pipelines.keys()),
    index=0,
)
st.sidebar.info(
    f"**Active Model:** {selected_model_name}\n\n"
    "Switch between any of the 5 trained classifiers to compare real-time churn probabilities."
)

# -----------------------------------------------------------------------------
# PAGE 1: CHURN PREDICTION
# -----------------------------------------------------------------------------
if page == "🔮 Churn Prediction":
    st.subheader("Subscriber Profile & Real-Time Churn Prediction")
    st.write(
        "Enter subscriber usage, billing, and network metrics below, then click **Predict Customer Churn**."
    )

    with st.form("churn_input_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**📅 Account & Usage**")
            network_age = st.number_input(
                "Network Age (Days)", min_value=0, max_value=10000, value=1200, step=10
            )
            aggregate_calls = st.number_input(
                "Aggregate Calls", min_value=0, max_value=10000, value=250, step=5
            )
            aggregate_data_vol = st.number_input(
                "Aggregate Data Volume (KB)",
                min_value=0.0,
                max_value=200000000.0,
                value=500000.0,
                step=10000.0,
            )
            complaint_count = st.number_input(
                "Aggregate Complaint Count", min_value=0, max_value=100, value=1, step=1
            )

        with col2:
            st.markdown("**💰 Revenue Breakdown**")
            total_rev = st.number_input(
                "Aggregate Total Revenue",
                min_value=0.0,
                max_value=50000.0,
                value=850.0,
                step=25.0,
            )
            sms_rev = st.number_input(
                "Aggregate SMS Revenue",
                min_value=0.0,
                max_value=5000.0,
                value=25.0,
                step=5.0,
            )
            data_rev = st.number_input(
                "Aggregate Data Revenue",
                min_value=0.0,
                max_value=15000.0,
                value=45.0,
                step=5.0,
            )
            onnet_rev = st.number_input(
                "Aggregate ONNET Revenue",
                min_value=0,
                max_value=500000,
                value=5000,
                step=100,
            )
            offnet_rev = st.number_input(
                "Aggregate OFFNET Revenue",
                min_value=0,
                max_value=500000,
                value=12000,
                step=100,
            )

        with col3:
            st.markdown("**📶 Network & Operator Trends**")
            aug_user_type = st.selectbox(
                "August User Type", ["3G", "2G", "Other"], index=0
            )
            sep_user_type = st.selectbox(
                "September User Type", ["3G", "2G", "Other"], index=0
            )
            aug_fav_op = st.selectbox(
                "August Favourite Operator",
                ["ufone", "ptcl", "mobilink", "telenor", "zong", "warid", "0"],
                index=0,
            )
            sep_fav_op = st.selectbox(
                "September Favourite Operator",
                ["ufone", "ptcl", "mobilink", "telenor", "zong", "warid"],
                index=0,
            )

        submitted = st.form_submit_button(
            "🚀 Predict Customer Churn", use_container_width=True
        )

    if submitted:
        raw_input = pd.DataFrame(
            [
                {
                    "network_age": network_age,
                    "Aggregate_Total_Rev": total_rev,
                    "Aggregate_SMS_Rev": sms_rev,
                    "Aggregate_Data_Rev": data_rev,
                    "Aggregate_Data_Vol": aggregate_data_vol,
                    "Aggregate_Calls": aggregate_calls,
                    "Aggregate_ONNET_REV": onnet_rev,
                    "Aggregate_OFFNET_REV": offnet_rev,
                    "Aggregate_complaint_count": complaint_count,
                    "august_user_type": aug_user_type,
                    "september_user_type": sep_user_type,
                    "august_favourite_operator": aug_fav_op,
                    "september_favourite_operator": sep_fav_op,
                }
            ]
        )

        processed_input = engineer_features(raw_input)
        active_pipeline = trained_pipelines[selected_model_name]

        pred_class = int(active_pipeline.predict(processed_input)[0])
        churn_prob = float(active_pipeline.predict_proba(processed_input)[0][1])
        active_prob = 1.0 - churn_prob

        st.markdown("### 🎯 Prediction Results")
        res_col1, res_col2 = st.columns([1.2, 1])

        with res_col1:
            if pred_class == 1:
                st.markdown(
                    f"""
                    <div class="prediction-card-churn">
                        <h3>⚠️ High Risk: Customer Likely to CHURN</h3>
                        <p><strong>Selected Model:</strong> {selected_model_name}</p>
                        <p><strong>Churn Probability:</strong> {churn_prob:.2%} | <strong>Retention Probability:</strong> {active_prob:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="prediction-card-active">
                        <h3>✅ Low Risk: Customer Likely to Remain ACTIVE</h3>
                        <p><strong>Selected Model:</strong> {selected_model_name}</p>
                        <p><strong>Churn Probability:</strong> {churn_prob:.2%} | <strong>Retention Probability:</strong> {active_prob:.2%}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.write("**Churn Risk Meter:**")
            st.progress(min(max(churn_prob, 0.0), 1.0))

        with res_col2:
            st.markdown("**📌 Computed Behavioral Indicators & Insights**")
            eng_row = processed_input.iloc[0]
            m1, m2 = st.columns(2)
            m1.metric("Service Revenue", f"{eng_row['Total_Service_Revenue']:.2f}")
            m2.metric("Revenue / Call", f"{eng_row['Revenue_Per_Call']:.2f}")
            m1.metric("Data Rev Share", f"{eng_row['Data_Revenue_Share']:.1%}")
            m2.metric(
                "Network Tier Shift",
                "Yes" if eng_row["User_Type_Changed"] == 1 else "No",
            )

        # Actionable Retention Guidance
        st.markdown("### 💡 Relevant Retention Recommendations")
        tips = []
        if complaint_count >= 3:
            tips.append(
                f"• **Elevated Complaint History ({complaint_count} complaints):** Prioritize immediate customer care outreach and service quality resolution."
            )
        if eng_row["User_Type_Changed"] == 1:
            tips.append(
                f"• **Network Tier Transition ({aug_user_type} → {sep_user_type}):** Offer a targeted data/voice bundle tailored to their updated network tier."
            )
        if eng_row["Favourite_Operator_Changed"] == 1:
            tips.append(
                f"• **Competitor Calling Shift ({aug_fav_op} → {sep_fav_op}):** Provide discounted off-net calling minutes to prevent SIM switching."
            )
        if network_age < 365:
            tips.append(
                "• **Early-Tenure Subscriber (< 1 year):** Enroll customer in a first-year loyalty bonus program."
            )
        if not tips:
            tips.append(
                "• **Stable Engagement Profile:** Maintain periodic loyalty rewards and monitor monthly data usage trends."
            )
        for tip in tips:
            st.write(tip)

# -----------------------------------------------------------------------------
# PAGE 2: FEATURE IMPORTANCE
# -----------------------------------------------------------------------------
elif page == "⭐ Feature Importance":
    st.subheader(f"Feature Importance Analysis — {selected_model_name}")
    active_pipeline = trained_pipelines[selected_model_name]
    imp_df = get_feature_importance_df(active_pipeline)

    if imp_df.empty:
        st.warning(
            f"{selected_model_name} (with non-linear kernel) does not expose direct feature weights. Select XGBoost, Random Forest, Decision Tree, or Logistic Regression in the sidebar."
        )
    else:
        top_n = st.slider("Number of Top Features to Display:", 5, len(imp_df), 15)
        top_df = imp_df.head(top_n)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=top_df,
            x="Importance",
            y="Feature",
            palette="Blues_r",
            ax=ax,
        )
        ax.set_title(f"Top {top_n} Most Influential Features ({selected_model_name})")
        ax.set_xlabel("Relative Importance Score")
        ax.set_ylabel("Feature")
        plt.tight_layout()
        st.pyplot(fig)

        with st.expander("View Full Feature Importance Table"):
            st.dataframe(imp_df, use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 3: DATA VISUALIZATIONS
# -----------------------------------------------------------------------------
elif page == "📊 Data Visualizations":
    st.subheader("Exploratory Data Analysis — SATO 2015 Telecom Dataset")
    if df is None:
        st.warning("Dataset CSV not found. Place the CSV file in the project root to view live EDA charts.")
    else:
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Total Subscribers", f"{len(df):,}")
        kpi2.metric("Churn Rate", f"{(df['Class'] == 'Churned').mean():.1%}")
        kpi3.metric("Avg Total Revenue", f"{df['Aggregate_Total_Rev'].mean():.2f}")
        kpi4.metric("Avg Network Age", f"{df['network_age'].mean():.0f} days")

        c1, c2 = st.columns(2)
        with c1:
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df, x="Class", palette=["#2E86C1", "#E74C3C"], ax=ax1
            )
            ax1.set_title("Subscriber Class Distribution")
            ax1.set_xlabel("Customer Status")
            ax1.set_ylabel("Count")
            st.pyplot(fig1)

        with c2:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df,
                x="september_user_type",
                hue="Class",
                palette=["#2E86C1", "#E74C3C"],
                ax=ax2,
            )
            ax2.set_title("Churn by September Network User Type")
            ax2.set_xlabel("September User Type")
            ax2.set_ylabel("Count")
            st.pyplot(fig2)

        c3, c4 = st.columns(2)
        with c3:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=df,
                x="Class",
                y="network_age",
                palette=["#2E86C1", "#E74C3C"],
                ax=ax3,
            )
            ax3.set_title("Network Age (Tenure) by Churn Status")
            ax3.set_xlabel("Customer Status")
            ax3.set_ylabel("Network Age (Days)")
            st.pyplot(fig3)

        with c4:
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            sns.countplot(
                data=df,
                x="Favourite_Operator_Changed",
                hue="Class",
                palette=["#2E86C1", "#E74C3C"],
                ax=ax4,
            )
            ax4.set_title("Impact of Favourite Operator Change on Churn")
            ax4.set_xticklabels(["Unchanged (0)", "Changed (1)"])
            ax4.set_xlabel("Favourite Operator Changed (Aug vs. Sep)")
            ax4.set_ylabel("Count")
            st.pyplot(fig4)

# -----------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# -----------------------------------------------------------------------------
elif page == "🏆 Model Performance":
    st.subheader("Model Evaluation & Hyperparameter Tuning Comparison")

    before_after_data = pd.DataFrame(
        [
            ["XGBoost", 0.7750, 0.7772, 0.8518, 0.7700, 0.7711, 0.8514],
            ["Random Forest", 0.7625, 0.7595, 0.8434, 0.7650, 0.7577, 0.8437],
            ["Decision Tree", 0.6475, 0.6651, 0.6475, 0.7450, 0.7424, 0.8024],
            ["SVM", 0.7050, 0.7122, 0.7976, 0.7325, 0.7422, 0.8065],
            ["Logistic Regression", 0.7225, 0.7338, 0.8030, 0.7225, 0.7338, 0.8029],
        ],
        columns=[
            "Model",
            "Accuracy (Before)",
            "F1 Score (Before)",
            "ROC-AUC (Before)",
            "Accuracy (After)",
            "F1 Score (After)",
            "ROC-AUC (After)",
        ],
    )

    st.markdown("### 📋 Performance Before vs. After RandomizedSearchCV Tuning")
    st.dataframe(
        before_after_data.style.format(
            {
                "Accuracy (Before)": "{:.4f}",
                "F1 Score (Before)": "{:.4f}",
                "ROC-AUC (Before)": "{:.4f}",
                "Accuracy (After)": "{:.4f}",
                "F1 Score (After)": "{:.4f}",
                "ROC-AUC (After)": "{:.4f}",
            }
        ),
        use_container_width=True,
    )

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown("### 📈 Tuned Model Metrics Comparison")
        fig_bar, ax_bar = plt.subplots(figsize=(8, 4.5))
        plot_df = live_metrics_df.set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        ]
        plot_df.plot(kind="bar", ax=ax_bar, ylim=(0.5, 1.0))
        ax_bar.set_title("Test Set Metrics Across All Five Models")
        ax_bar.set_ylabel("Score")
        ax_bar.set_xlabel("")
        plt.xticks(rotation=20, ha="right")
        plt.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_bar)

    with col_right:
        if selected_model_name in confusion_matrices:
            st.markdown(f"### 🧩 Confusion Matrix ({selected_model_name})")
            cm = confusion_matrices[selected_model_name]
            fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Active", "Churned"],
                yticklabels=["Active", "Churned"],
                ax=ax_cm,
            )
            ax_cm.set_xlabel("Predicted Label")
            ax_cm.set_ylabel("Actual Label")
            ax_cm.set_title(f"{selected_model_name} Test Predictions")
            plt.tight_layout()
            st.pyplot(fig_cm)
