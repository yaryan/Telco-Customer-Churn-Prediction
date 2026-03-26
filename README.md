# Telco-Customer-Churn-Prediction

A machine learning project that predicts whether a telecom customer will churn (leave the service) based on their usage patterns, account information, and demographics.

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

## Overview

Customer churn is a critical metric for subscription-based businesses. This project builds a predictive model to identify customers who are likely to churn, enabling proactive retention strategies. The model analyzes customer demographics, service subscriptions, contract details, and billing information to make predictions.

## Dataset

- **Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 records × 21 features
- **Target Variable:** `Churn` (Yes/No)
- **Class Distribution:** ~73% No Churn, ~27% Churn (imbalanced)

### Key Features
| Feature | Description |
|---------|-------------|
| `tenure` | Number of months the customer has stayed |
| `MonthlyCharges` | Monthly charge amount |
| `TotalCharges` | Total charges over the customer's lifetime |
| `Contract` | Type of contract (Month-to-month, One year, Two year) |
| `InternetService` | Type of internet service (DSL, Fiber optic, No) |
| `PaymentMethod` | Payment method used |

## Tech Stack

- **Language:** Python 3
- **Libraries:**
  - `pandas`, `numpy` — Data manipulation
  - `matplotlib`, `seaborn` — Visualization
  - `scikit-learn` — Model training & evaluation
  - `xgboost` — Gradient boosting classifier
  - `imbalanced-learn` — SMOTE for class balancing
  - `pickle` — Model serialization

## Project Workflow

1. **Data Loading & Exploration**
   - Loaded dataset and inspected structure, types, and missing values
   - Identified 11 records with blank `TotalCharges` (tenure = 0) and handled them

2. **Exploratory Data Analysis (EDA)**
   - Distribution analysis of numerical features (tenure, MonthlyCharges, TotalCharges)
   - Box plot analysis for outlier detection
   - Correlation heatmap for numerical features

3. **Data Preprocessing**
   - Label encoding for all categorical features
   - Train-test split (80/20)
   - Applied **SMOTE** to balance the training set (4,138 per class)

4. **Model Training & Comparison**
   - Trained three models with 5-fold cross-validation:
     - Decision Tree
     - Random Forest
     - XGBoost

5. **Model Evaluation**
   - Evaluated best model on held-out test set
   - Generated accuracy, confusion matrix, and classification report

6. **Model Serialization**
   - Saved trained model and label encoders as pickle files for deployment

## Results

### Cross-Validation Accuracy (5-Fold)

| Model | Mean CV Accuracy |
|-------|-----------------|
| Decision Tree | 0.78 |
| **Random Forest** | **0.84** |
| XGBoost | 0.84 |

### Test Set Performance (Random Forest)

| Metric | No Churn (0) | Churn (1) |
|--------|:------------:|:---------:|
| Precision | 0.85 | 0.58 |
| Recall | 0.84 | 0.60 |
| F1-Score | 0.85 | 0.59 |

- **Overall Accuracy:** 77.9%
- **Best Model:** Random Forest Classifier

### Sample Prediction
```
Input: Female, tenure=1, Month-to-month contract, DSL, $29.85/month
Output: No Churn (72% confidence)
```

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/yaryan/customer-churn-prediction.git
   cd customer-churn-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
   ```

3. **Run the notebook**
   - Open `Churn_Prediction.ipynb` in Jupyter Notebook or Google Colab
   - Execute all cells sequentially

4. **Make predictions**
   - Load the saved model (`customer_churn_model.pkl`) and encoders (`encoders.pkl`)
   - Pass new customer data through the prediction pipeline

## Project Structure

```
customer-churn-prediction/
├── Churn_Prediction.ipynb       # Main notebook with full pipeline
├── customer_churn_model.pkl     # Trained Random Forest model
├── encoders.pkl                 # Saved label encoders for preprocessing
├── ChurnData.csv                # Dataset
└── README.md                    # Project documentation
```

## Future Improvements

- **Hyperparameter tuning** using GridSearchCV/RandomizedSearchCV for Random Forest
- **Drop `customerID`** from features as it adds noise to the model
- **Feature importance analysis** to identify top churn predictors
- **Deploy as a web app** using Streamlit or Flask for real-time predictions
- **Try additional models** like Logistic Regression, SVM, or Neural Networks
- **Add feature engineering** such as tenure bins, charge-per-month ratios

## Author

**Yashaswi Aryan**
- GitHub: [yaryan](https://github.com/yaryan)
- LinkedIn: [yashaswiaryan](https://www.linkedin.com/in/yashaswiaryan)
