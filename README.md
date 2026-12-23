# Analysis Code for the SA-AKI Prediction Study

This repository contains the available analysis scripts, hyperparameter configurations, and platform-generated source code accompanying the manuscript:

**Development and Validation of an Interpretable Machine Learning Model to Predict Sepsis-Associated Acute Kidney Injury Among Intensive Care Unit Patients**

## Repository Structure

- `analysis_pipeline/`: Available scripts for data splitting, baseline comparison, LASSO feature selection, Boruta feature selection, VIF assessment, and missing-data imputation.
- `hyperparameters/`: Available hyperparameter configurations, including the final settings of the eight machine learning models and documented search-space information.
- `platform_source/`: The available platform-generated source file for the multi-model classification workflow.

## Model Development

The eight machine learning models (logistic regression, XGBoost, LightGBM, random forest, decision tree, multilayer perceptron, support vector machine, and K-nearest neighbors) were developed using the xsmartanalysis online platform.

The repository provides the available analysis scripts and final hyperparameter configurations. For random forest, KNN, XGBoost, and LightGBM, the automatically identified configurations were further refined through targeted hyperparameter tuning. The final configurations are reported in `hyperparameters/final_model_parameters.py` and Supplementary Table S2.

## Important Note on Independent Execution

The file `platform_source/ml_classification_multimodel.py` contains the available source code for the platform's multi-model classification workflow. However, it imports additional platform-specific modules (including modules under `AnalysisFunction`) that are proprietary and are not included in this repository.

Consequently, this source file cannot be executed independently in a standard Python environment.

The deposited materials are therefore intended to provide transparency regarding the available analytical procedures, source code, and model configurations. They should not be interpreted as a fully standalone implementation capable of independently reproducing the entire modeling workflow.

## Data Availability

The de-identified dataset is available from the corresponding author upon reasonable request, subject to institutional data-governance requirements.

## Software

The available Python scripts use packages including NumPy, pandas, SciPy, scikit-learn, and statsmodels. The R scripts use packages including glmnet and Boruta.

The exact software environment and package versions should be confirmed against the environment used for the original analyses.
