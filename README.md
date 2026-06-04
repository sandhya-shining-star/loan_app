# 🏦 Loan Status Prediction

A Machine Learning web application that predicts whether a loan application will be **Approved** or **Rejected** based on applicant details — built with Python, Scikit-learn, and Streamlit.

---

 

---

## 📌 Project Overview

This project uses a **Support Vector Machine (SVM)** classifier to predict loan approval status. The model is trained on applicant features like income, credit history, education, and property area.

---

## 🧠 ML Workflow

```
Data Collection → Preprocessing → EDA → Model Training → Evaluation → Deployment
```

| Step | Details |
|------|---------|
| Algorithm | Support Vector Machine (Linear Kernel) |
| Train/Test Split | 90% / 10% |
| Libraries | NumPy, Pandas, Scikit-learn, Streamlit |

---

## 📊 Features Used

| Feature | Description |
|--------|-------------|
| Gender | Male / Female |
| Married | Yes / No |
| Dependents | 0 / 1 / 2 / 3+ |
| Education | Graduate / Not Graduate |
| Self Employed | Yes / No |
| Applicant Income | Monthly income of applicant |
| Co-applicant Income | Monthly income of co-applicant |
| Loan Amount | Loan amount (in thousands ₹) |
| Loan Amount Term | Repayment term in months |
| Credit History | Meets guidelines or not |
| Property Area | Urban / Semiurban / Rural |

---

## 🖥️ App Screenshot
 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/1d72210c-6938-4b57-9d37-9ba153aa5343" />
 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/c123fc42-b60e-4e4f-9dcd-008a43871228" />
 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/7de4661a-1fa1-46da-bbac-c2a2e3b31d24" />




---

## 📁 Project Structure

```
loan_app/
│
├── app.py               # Streamlit web application
├── requirements.txt     # Python dependencies
├── dataset.csv          # Loan dataset (add your CSV here)
├── loan_model.pkl       # Saved SVM model (auto-generated on first run)
└── README.md            # Project documentation
```

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/your-username/loan-status-prediction.git
cd loan-status-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 📦 Requirements

```
streamlit==1.35.0
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.4.2
```

---

## 🌐 Deployment

This app is deployed on **Streamlit Community Cloud** (free hosting).

To deploy your own:
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the main file
5. Click **Deploy** ✅

---

## 📈 Model Performance

| Dataset | Accuracy |
|---------|----------|
| Training Data | ~80%+ |
| Test Data | ~80%+ |

*(Accuracy may vary based on your dataset)*

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikit-learn)
![NumPy](https://img.shields.io/badge/NumPy-1.26-blue?logo=numpy)
![Pandas](https://img.shields.io/badge/Pandas-2.2-green?logo=pandas)

---

## 👤 Author

**Your Name**  
📧 your.email@gmail.com  
🔗 [LinkedIn] https://www.linkedin.com/in/sandhya-reddy-ai/
🐙 [GitHub] https://github.com/sandhya-shining-star/

---

## ⭐ Show Your Support

If you found this project helpful, please give it a **⭐ star** on GitHub!

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
