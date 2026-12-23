"""
final_model_parameters.py
Final hyperparameter configurations for the eight models, as reported in
Supplementary Table S2 of the manuscript.

Selection rationale:
- For logistic regression, decision tree, MLP, and SVM, the final values were
  selected by automated search (grid / random search).
- For random forest, KNN, XGBoost, and LightGBM, the automated result was further
  refined by targeted manual tuning; final values were selected according to the
  cross-validation (out-of-fold) AUC and a subsequent overfitting check.
"""

FINAL_PARAMETERS = {
    # Automated search
    "LogisticRegression": {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
    },
    "DecisionTreeClassifier": {
        "max_depth": 1,
    },
    "MLPClassifier": {
        "hidden_layer_sizes": (30, 30),
    },
    "SVC": {
        "C": 0.1,
        "kernel": "rbf",
    },

    # Targeted manual tuning (refined from automated search)
    "XGBClassifier": {
        "learning_rate": 0.03,
        "max_depth": 1,
        "min_child_weight": 2,
    },
    "LGBMClassifier": {
        "learning_rate": 0.03,
        "max_depth": 1,
        "n_estimators": 300,
    },
    "RandomForestClassifier": {
        "max_depth": 2,
        "n_estimators": 200,
    },
    "KNeighborsClassifier": {
        "n_neighbors": 30,
        "weights": "uniform",
    },
}
