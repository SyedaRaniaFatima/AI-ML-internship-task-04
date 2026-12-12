# 📡 Telecom Customer Churn Prediction System (Task 04)

An end-to-end Machine Learning classification and deployment project built for **Devixo Solutions — AI/ML Internship (Task 04)**. The system predicts whether a wireless telecom subscriber will remain **Active** or **Churn** using historical usage, billing, complaint, and network migration data from the **South Asian Wireless Telecom Operator (SATO 2015)** dataset.

---

## 🚀 Key Features

- **End-to-End Data Preprocessing & Feature Engineering:**
  - Automated mode imputation for categorical missing values and median imputation + standard scaling for numerical features inside a leak-free Scikit-learn `ColumnTransformer`.
  - Outlier detection via the Interquartile Range (IQR) method.
  - Six engineered domain features (`Total_Service_Revenue`, `Onnet_Offnet_Revenue_Ratio`, `Revenue_Per_Call`, `Data_Revenue_Share`, `User_Type_Changed`, `Favourite_Operator_Changed`).
- **Five Trained & Tuned ML Models:**
  - **XGBoost** (Best overall model: `77.50%` baseline accuracy, `0.8518` ROC-AUC)
  - **Random Forest** (`76.50%` tuned accuracy, `0.8437` ROC-AUC)
  - **Decision Tree** (`74.50%` tuned accuracy, `+9.75%` gain after tuning)
  - **Support Vector Machine (SVM)** (`73.25%` tuned accuracy, `0.8065` ROC-AUC)
  - **Logistic Regression** (`72.25%` accuracy, `0.8030` ROC-AUC)
- **Interactive Streamlit Web Application (`app.py`):**
  - **Churn Prediction Page:** Interactive subscriber input form, real-time feature calculation, model selector across all 5 models, churn probability gauge, and tailored retention recommendations.
  - **Feature Importance Page:** Visualizes top churn drivers for the selected model.
  - **Data Visualizations Page:** Interactive exploratory plots of tenure, revenue, network tier, and operator switching trends.
  - **Model Performance Page:** Side-by-side comparison before and after `RandomizedSearchCV` hyperparameter tuning, plus confusion matrices.

---

## 📂 Project Structure

```text
├── app.py                                                  # Streamlit web application frontend
├── requirements.txt                                        # Python dependencies
├── README.md                                               # Project documentation
├── Customer_Churn_Prediction_Report.docx                   # Detailed technical project report
├── customer_churn_best_model.pkl                           # Saved best XGBoost pipeline (Joblib)
├── customer_churn_model_comparison.csv                     # Exported evaluation metrics
└── South Asian Wireless Telecom Operator (SATO 2015).csv   # Telecom subscriber dataset
```

---

## 🛠️ Local Setup & Installation

1. **Clone or download the project directory** and place `South Asian Wireless Telecom Operator (SATO 2015).csv` (and optionally `customer_churn_best_model.pkl`) in the root folder.
2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deploying Online (Streamlit Community Cloud)

1. Push `app.py`, `requirements.txt`, `README.md`, `customer_churn_best_model.pkl`, and `South Asian Wireless Telecom Operator (SATO 2015).csv` to a public GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **New app**, select your repository, branch, and set the main file path to `app.py`.
4. Click **Deploy** to publish your live interactive ML web application.
