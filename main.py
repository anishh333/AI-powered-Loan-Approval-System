import streamlit as st
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Smart Loan Approval System",
    layout="wide"
)

# ---------------- LOAD CSS ----------------
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_df():
    return pd.read_csv("./dataset/loan.csv")

data = load_df()

# ---------------- PREPROCESS (UNCHANGED) ----------------
data['Self_Employed'] = data['Self_Employed'].fillna(data['Self_Employed'].mode()[0])
data['Credit_History'] = data['Credit_History'].fillna(data.Credit_History.mode()[0])
data['LoanAmount'] = data['LoanAmount'].fillna(data.LoanAmount.median())
data['Self_Employed'] = data['Self_Employed'].map({'Yes': 1, 'No': 0})

features = ['Self_Employed', 'Credit_History', 'LoanAmount', 'ApplicantIncome']
X = data[features]
X = pd.get_dummies(X, drop_first=True)

le = LabelEncoder()
y = le.fit_transform(data['Loan_Status'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- STACKING MODEL ----------------
base_models = [
    ("Logistic Regression", LogisticRegression(max_iter=1000)),
    ("Decision Tree", DecisionTreeClassifier(max_depth=3)),
    ("Random Forest", RandomForestClassifier(n_estimators=100)),
    ("KNN", KNeighborsClassifier(n_neighbors=5)),
    ("SVM", SVC(probability=True))
]

meta_model = LogisticRegression(max_iter=1000)

stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5
)

stack_model.fit(X_train, y_train)

# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
    <h1>🎯 Smart Loan Approval System</h1>
    <p>Stacking Ensemble Machine Learning Model</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📋 Applicant Information")

app_income = st.sidebar.number_input("Applicant Income", min_value=0, step=500)
loan_amount = st.sidebar.number_input("Loan Amount", min_value=0, step=500)
credit_history = st.sidebar.radio("Credit History", ["Yes", "No"])
employment = st.sidebar.selectbox("Self Employed", ["Yes", "No"])

# ---------------- MODEL INFO ----------------
st.markdown("""
<div class="card">
    <h2>🧩 Stacking Model Architecture</h2>
    <ul>
        <li><b>Base Models:</b> Logistic Regression, Decision Tree, Random Forest, KNN, SVM</li>
        <li><b>Meta Model:</b> Logistic Regression</li>
    </ul>
    <p class="muted">
        Base model predictions are combined and used by the meta-model
        to generate a more reliable final decision.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if st.button("🔍 Check Loan Eligibility", use_container_width=True):

    input_df = pd.DataFrame([{
        "Self_Employed": 1 if employment == "Yes" else 0,
        "Credit_History": 1 if credit_history == "Yes" else 0,
        "LoanAmount": loan_amount,
        "ApplicantIncome": app_income
    }])

    final_prediction = stack_model.predict(input_df)[0]
    confidence = int(stack_model.predict_proba(input_df)[0][1] * 100)

    status_map = {1: "Approved", 0: "Rejected"}
    status_text = status_map[final_prediction]

    st.markdown("<hr>", unsafe_allow_html=True)

    # ---------------- RESULT ----------------
    if status_text == "Approved":
        st.markdown("<div class='result approved'>✅ Loan Approved</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result rejected'>❌ Loan Rejected</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <h3>📈 Confidence Score</h3>

    <div class="confidence-bar">
        <div class="confidence-fill" style="width:{confidence}%;">
            {confidence}%
        </div>
    </div>
    """, unsafe_allow_html=True)




    # ---------------- BUSINESS EXPLANATION ----------------
    st.markdown(f"""
    <div class="business">
        <h3>💼 Business Explanation</h3>
        <p>
        The system evaluates applicant income, loan amount,
        credit history, and employment status using multiple
        machine learning models.
        </p>
        <p>
        By combining predictions through stacking,
        the model reduces individual model bias and
        improves decision reliability.
        </p>
        <p>
        Therefore, the loan application is
        <b>{status_text.lower()}</b>.
        </p>
    </div>
    """, unsafe_allow_html=True)
