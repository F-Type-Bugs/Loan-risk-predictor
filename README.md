# 💳 loan-risk-predictor

A Machine Learning web application that predicts whether a loan applicant is **risky or safe** based on financial and personal attributes.

---

## 🚀 Project Overview

This project uses real-world inspired credit data to build a classification model that helps financial institutions assess loan risk.

The system analyzes customer information such as:

- Age
- Loan Amount
- Credit History
- Account Status
- Loan Purpose
- Installment Behavior

And predicts:

👉 **Risky Customer (High Risk)**  
👉 **Safe Customer (Low Risk)**

---

## 🧠 Machine Learning Workflow

This project follows a complete end-to-end ML pipeline:

1. Data Cleaning & Preprocessing  
2. Exploratory Data Analysis (EDA)  
3. Feature Encoding (One-Hot Encoding)  
4. Model Training  
   - Logistic Regression  
   - Random Forest (Selected Model)  
   - XGBoost (Comparison)  
5. Model Evaluation  
   - Accuracy  
   - Confusion Matrix  
   - Precision / Recall / F1-score  
6. Cross Validation  
7. Feature Importance Analysis  
8. Model Export using Joblib  
9. Web App Deployment using Streamlit  

---

## 📊 Model Performance

- Accuracy: ~75%
- Strong Recall for Risky Customers
- Cross Validation Score: ~74%

> Model is optimized to reduce **False Negatives** (very important in banking).

---

## 🧩 Features

- Interactive UI (Streamlit)
- Real-time prediction
- Risk probability display
- Clean and structured input system
- Feature importance insights

---

## 🖥️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

---

## ⚙️ Installation & Run

### 1. Clone the repository

Download it and enjoy...