# credit-risk-prediction
## Project Overview
This project predicts the likelihood of loan default using machine learning.
It helps identify borrowers who may have a higher risk of default based
on their financial and credit-related information.

## Dataset
The dataset contains borrower information such as:
- Age
- Annual income
- Home ownership
- Employment length
- Loan intent
- Loan grade
- Loan amount
- Interest rate
- Previous default history
- Credit history length

## Data Preprocessing
- Removed duplicate records
- Handled missing values
- Removed unrealistic age values
- Encoded categorical features
- Addressed class imbalance

## Machine Learning
Algorithms explored:
- Random Forest
- Gradient Boosting
- Extra Trees Classifier

Final selected model: Extra Trees Classifier

Hyperparameter tuning was performed using RandomizedSearchCV.

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 84.98% |
| Precision | 63.26% |
| Recall | 74.68% |
| F1 Score | 68.50% |
| ROC-AUC | 87.40% |

## Application
A Streamlit web application allows users to enter borrower details
and receive a predicted default probability and risk classification.

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn imbalanced-learn streamlit joblib matplotlib seaborn
pip install -r requirements.txt
streamlit run app.py
streamlit run app.py
