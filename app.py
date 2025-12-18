import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.title("💳 Credit Card Fraud Detection using Logistic Regression")

# File uploader
uploaded_file = st.file_uploader("📂 Upload your creditcard.csv dataset", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    credit_card_data = pd.read_csv(uploaded_file)
    st.subheader("📌 First 5 Rows of Dataset")
    st.write(credit_card_data.head())

    # Check missing values
    st.subheader("🔍 Missing Values")
    st.write(credit_card_data.isnull().sum())

    # Distribution
    st.subheader("📊 Class Distribution (Legit vs Fraud)")
    st.write(credit_card_data['Class'].value_counts())

    # Separate Legit & Fraud
    legit = credit_card_data[credit_card_data.Class == 0]
    fraud = credit_card_data[credit_card_data.Class == 1]

    # Balancing the dataset

    legit_sample = legit.sample(n=len(fraud), random_state=2)
    balanced_data = pd.concat([legit_sample, fraud], axis=0)

    # Splitting Data
    X = balanced_data.drop(columns='Class', axis=1)
    Y = balanced_data['Class']
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2,
                                                        stratify=Y, random_state=2)

    # Model Training
    model = LogisticRegression(max_iter=10000)

    model.fit(X_train, Y_train)

    # Accuracy
    X_train_pred = model.predict(X_train)
    train_acc = accuracy_score(X_train_pred, Y_train)

    X_test_pred = model.predict(X_test)
    test_acc = accuracy_score(X_test_pred, Y_test)

    st.subheader("✅ Model Accuracy")
    st.write(f"Training Accuracy: **{train_acc:.4f}**")
    st.write(f"Testing Accuracy: **{test_acc:.4f}**")

    # ----------------- Visualizations -----------------
    st.subheader("📈 Original vs Balanced Dataset")

    fraud_count_orig = fraud.shape[0]
    legit_count_orig = legit.shape[0]
    total_orig = fraud_count_orig + legit_count_orig

    fraud_count_bal = balanced_data['Class'].value_counts()[1]
    legit_count_bal = balanced_data['Class'].value_counts()[0]
    total_bal = fraud_count_bal + legit_count_bal

    labels = ['Legit', 'Fraud']
    colors = ['skyblue', 'salmon']

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    # Original Pie
    axs[0, 0].pie([legit_count_orig, fraud_count_orig],
                  labels=labels, colors=colors, autopct='%1.2f%%',
                  startangle=90, shadow=True)
    axs[0, 0].set_title("Original Dataset - Pie Chart")

    # Original Bar
    axs[0, 1].bar(labels, [legit_count_orig, fraud_count_orig], color=colors)
    axs[0, 1].set_title("Original Dataset - Bar Chart")

    # Original Line
    axs[0, 2].plot(labels, [legit_count_orig, fraud_count_orig], marker='o', color='green')
    axs[0, 2].set_title("Original Dataset - Line Graph")

    # Balanced Pie
    axs[1, 0].pie([legit_count_bal, fraud_count_bal],
                  labels=labels, colors=colors, autopct='%1.2f%%',
                  startangle=90, shadow=True)
    axs[1, 0].set_title("Balanced Dataset - Pie Chart")

    # Balanced Bar
    axs[1, 1].bar(labels, [legit_count_bal, fraud_count_bal], color=colors)
    axs[1, 1].set_title("Balanced Dataset - Bar Chart")

    # Balanced Line
    axs[1, 2].plot(labels, [legit_count_bal, fraud_count_bal], marker='o', color='green')
    axs[1, 2].set_title("Balanced Dataset - Line Graph")

    st.pyplot(fig)

    # ----------------- Prediction Section -----------------
    st.subheader("🧪 Test on Custom Transaction Data")

    input_data = []
    for col in X.columns:
        val = st.number_input(f"Enter value for {col}", value=float(X[col].mean()))
        input_data.append(val)

    if st.button("🔮 Predict"):
        input_data = np.array(input_data).reshape(1, -1)
        prediction = model.predict(input_data)[0]
        if prediction == 0:
            st.success("✅ Transaction is **Legit**")
        else:
            st.error("⚠️ Transaction is **Fraudulent**")
