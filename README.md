# Fraud Detection Pipeline & Streamlit App

An end-to-end machine learning project for detecting potentially fraudulent financial transactions.  
This project covers the full workflow: data preprocessing, model training, serialization, and deployment via a Streamlit web app.

---

## 📌 Project Overview

This application uses a **Logistic Regression model with a full preprocessing pipeline** to classify transactions as either legitimate or potentially fraudulent.

Key features:
- End-to-end **scikit-learn Pipeline**
- Numerical scaling + categorical encoding
- Class imbalance handling (`class_weight="balanced"`)
- Interactive **Streamlit** interface for real-time predictions
- Model persistence using `joblib`

---

## 🧠 Model & Features

### Input Features
- `type` – Transaction type (PAYMENT, TRANSFER, CASH_OUT, etc.)
- `amount` – Transaction amount
- `oldbalanceOrg` – Sender balance before transaction
- `newbalanceOrig` – Sender balance after transaction
- `oldbalanceDest` – Receiver balance before transaction
- `newbalanceDest` – Receiver balance after transaction

### Target
- `isFraud` (binary classification)

---

## ⚙️ Tech Stack

- **Python 3.11**
- **Pandas / NumPy**
- **scikit-learn**
- **Streamlit**
- **joblib**

---

## 🏗️ Project Structure

fraud_detection_pipeline/
│
├── analysis_and_model.py # Model training & export
├── fraud_detection_app.py # Streamlit inference app
├── fraud_detection_pipeline.pkl # Trained model pipeline
├── data.csv # Dataset (not included in repo)
├── requirements.txt
└── .venv/


> ⚠️ `data.csv` is not included due to file size constraints.

---

## 🚀 How to Run Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/<your-username>/fraud_detection_pipeline.git
cd fraud_detection_pipeline

2️⃣ Create & activate virtual environment
python -m venv .venv
source .venv/bin/activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Train the model
python analysis_and_model.py


This will generate:

fraud_detection_pipeline.pkl

5️⃣ Launch the Streamlit app
streamlit run fraud_detection_app.py

📊 App Functionality

Users input transaction details via a web UI

The model returns:

Fraud classification

Fraud probability score

Includes basic sanity checks for inconsistent inputs

🔒 Notes on Deployment

Model loading uses path-safe logic to ensure reliability across environments

Preprocessing is fully embedded in the model pipeline to prevent training/inference mismatch

📈 Future Improvements

Add model evaluation metrics (ROC-AUC, Precision/Recall)

Feature importance / explainability

Threshold-based risk levels (Low / Medium / High)

Cloud deployment (Streamlit Cloud / Render)

👤 Author

Kyle Scott
Computer Science @ UNLV
Focus: Applied ML, data pipelines, real-world deployment

📄 License

This project is for educational and portfolio purposes.