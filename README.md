# County Cricket Tracking Analysis & Predictive Modeling

This repository contains a Python-based data science pipeline designed to simulate, analyze, and productize high-frequency ball-tracking data across UK County Cricket grounds (e.g., Lord's, Taunton, The Oval). 

## 🚀 Core Features
* **Metric Innovation:** Developed a custom metric, **Expected Pitch Deviation (EPD)**, which contextualizes lateral ball movement against stadium-specific historical baselines.
* **Predictive Modeling:** Built and tuned an **XGBoost Classifier** to evaluate the probability of an induced "False Shot" or "Control Error" based on ball release speed and pitch-map spatial dynamics.
* **Model Assurance:** Implemented rigorous back-testing using ROC-AUC validation metrics to ensure professional-grade model reliability.

## 📦 Tech Stack
* **Language:** Python 3.x
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `xgboost`

## 🛠️ How To Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the analysis engine: `python main.py`
