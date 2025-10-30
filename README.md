# Credit Risk Classification Model
## Project Overview
This project builds and evaluates several machine learning models to predict credit risk. Using the German Credit Data dataset, the goal is to classify whether a loan applicant is a "good" or "bad" credit risk based on their demographic and financial attributes. This is a binary classification task aimed at demonstrating a complete machine learning pipeline, from data cleaning and exploration to model tuning and evaluation.

## Project Workflow
The notebook is structured to follow these key data science steps:

## Data Cleaning & Preparation:

- Loaded the dataset (german_credit_data.csv).

- Handled missing values in the Saving accounts and Checking account columns by imputing them with the mode (most frequent value).

## Exploratory Data Analysis (EDA):

- Analyzed the distributions of numerical features (Age, Credit amount, Duration) using histograms and boxplots to identify outliers and skewness.

- Visualized the distributions of categorical features (Sex, Job, Housing, Purpose) using countplots.

- Investigated correlations between numerical features using a heatmap.

- Examined the relationship between each feature and the Risk target variable to find key predictors.

## Feature Engineering & Preprocessing:

- Scaling: Applied StandardScaler to numerical features to normalize their range, which is crucial for many ML algorithms.

## Encoding:

- Converted the categorical target Risk (good/bad) into numerical format (0/1).

- Applied One-Hot Encoding (pd.get_dummies) to all categorical predictor variables to make them machine-readable.

## Handling Class Imbalance:

- Identified that the target variable was imbalanced (70% "good" risk vs. 30% "bad" risk).

- Addressed this imbalance by using RandomOverSampler from the imblearn library to create a balanced dataset for training.

## Model Training & Evaluation:

- The balanced data was split into training (80%) and testing (20%) sets.

- Four different classification models were trained and evaluated on their ability to predict credit risk:

- Decision Tree Classifier

- Random Forest Classifier

- Extra Trees Classifier

- XGBoost Classifier

- Each model's performance was assessed using Accuracy, Classification Report (Precision, Recall, F1-Score), and a Confusion Matrix.

## Model Comparison & Tuning:

- Cross-Validation: cross_val_score was used to compare the robust performance of all four models on the training data, with Random Forest and Extra Trees showing the most promising results.

- Hyperparameter Tuning: GridSearchCV was performed on the RandomForestClassifier to find the optimal set of parameters to maximize its predictive accuracy.

# Results
The models achieved strong baseline accuracies between 79-82% on the test set. The Random Forest and Extra Trees classifiers were the top performers, demonstrating robust and reliable predictions. The project highlights a complete workflow for handling an imbalanced, real-world classification problem.
