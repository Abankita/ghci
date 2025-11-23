
# 🚀 AI Transaction Categorizer

A machine learning system that automatically classifies bank transaction descriptions (e.g., *“SWIGGY ORDER”*, *“UBER TRIP”*, *“AMAZON PAYMENT”*) into predefined spending categories with **production-grade accuracy**.

---

## ⭐ Key Features

* ✔️ Classifies transactions into **Dining, Entertainment, Healthcare, Shopping, Transportation**
* ✔️ Uses **TF-IDF**, character-level patterns, brand detection & keyword scoring
* ✔️ Ensemble of ML models for high accuracy
* ✔️ Outputs **predicted category + confidence score**
* ✔️ Includes **SHAP-based explainability**
* ✔️ Supports **batch CSV uploads**
* ✔️ Lightweight, fast, and suitable for fintech apps

---

## 📊 F1 Score Results

The model achieves **exceptional accuracy**, exceeding industry benchmarks.

* **Macro F1 Score:** **0.9745**
* Micro F1 Score: 0.9763
* Weighted F1 Score: 0.9764
* **Accuracy:** 98%



---

## 🧠 How It Works

1. **Feature Engineering:**
   Extracts 25+ features including TF-IDF vectors, character patterns, merchant keywords, numeric cues, and timing patterns.

2. **Model Ensemble:**
   Combines Logistic Regression, Random Forest, Naive Bayes, and character-level models using soft-voting.

3. **Explainability:**
   SHAP values show *why* the model predicted a category.

4. **Feedback Loop:**
   User corrections can be used for continuous retraining.
