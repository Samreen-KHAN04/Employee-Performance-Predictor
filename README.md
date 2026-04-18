# 🚀 Employee Performance Prediction System

An end-to-end Machine Learning project that predicts employee performance using real-world HR analytics data. Built with a production-ready ML pipeline, interactive dashboard, and explainable AI (SHAP).

---

## 📌 Overview

This project analyzes employee data and predicts performance levels (**High / Medium / Low**) using advanced machine learning techniques.

It includes:

* 🔍 Predictive modeling
* 📊 Interactive analytics dashboard
* 🤖 Explainable AI (SHAP)
* 📂 Batch prediction support

---

## 🎯 Key Features

✔ Real-world dataset (IBM HR Analytics)
✔ Scikit-learn Pipeline (no data leakage)
✔ Hyperparameter tuning (GridSearchCV)
✔ Streamlit interactive UI
✔ Batch predictions via CSV upload
✔ Insightful visualizations (charts, heatmaps)
✔ SHAP-based model explainability

---

## 🧠 Machine Learning

* Model: Random Forest Classifier
* Pipeline: ColumnTransformer + OneHotEncoder
* Evaluation: Classification Report (Precision, Recall, F1-score)
* Optimization: GridSearchCV

---

## 📊 Dashboard Features

* 📌 Single employee prediction
* 📂 Batch prediction (CSV upload)
* 🎯 Highlighted prediction results
* 📈 Performance distribution charts
* 🔥 Feature correlation heatmap
* 📉 Attrition analysis
* 🔍 SHAP explainability (Why prediction?)

---

## 🏗️ Project Structure

```
Employee-Performance-Predictor/
│
├── data/
│   └── employee_data.csv
│
├── src/
│   └── train_model.py
│
├── models/
│   └── model.pkl
│
├── app.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 Run the Project

### Step 1: Train Model

```bash
python src/train_model.py
```

### Step 2: Launch App

```bash
streamlit run app.py
```


## 💼 Use Case

* HR analytics
* Employee performance evaluation
* Workforce planning
* Decision support systems

---

## 🚀 Future Improvements

* Deploy on Streamlit Cloud
* Add user authentication
* Integrate real-time database
* Improve UI with animations

---

## 👩‍💻 Author

**Samreen**
B.Tech IT | Data Science Enthusiast


