"""
hyperparameter_search_space.py
Automated hyperparameter search space for the eight machine-learning models.

For each model, the search space below defines the candidate values explored by the
automated search (grid / random search). For four of the models (random forest, KNN,
XGBoost, and LightGBM), the automatically identified configuration was subsequently
refined by targeted manual tuning; the final values were selected according to the
cross-validation (out-of-fold) AUC and a subsequent overfitting check.

Final hyperparameters are reported separately in `final_model_parameters.py`
(and in Supplementary Table S2 of the manuscript).
"""

# Legend name -> algorithm class
MODEL_CLASS = {
    "logistic":     "LogisticRegression",
    "XGBoost":      "XGBClassifier",
    "LightGBM":     "LGBMClassifier",
    "RandomForest": "RandomForestClassifier",
    "DecisionTree": "DecisionTreeClassifier",
    "MLP":          "MLPClassifier",
    "SVM":          "SVC",
    "KNN":          "KNeighborsClassifier",
}

# ---------------------------------------------------------------------------
# Automated search space (candidate values explored by grid / random search)
# ---------------------------------------------------------------------------

SEARCH_SPACE = {
    # 1. Logistic regression
    "logistic": {
        "C": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],   # np.logspace(-4, 1, 6, base=10)
        "tol": [0.0001, 0.000001],
    },

    # 2. XGBoost
    "XGBoost": {
        "reg_lambda": [0.5, 1],
        "max_depth": [4, 8],
        "min_child_weight": [2, 4, 6],
        "learning_rate": [0.1, 0.3],
        "n_estimators": [5, 20],
    },

    # 3. LightGBM
    "LightGBM": {
        "boosting_type": ["gbdt", "dart"],
        "num_leaves": [5, 100],
        "learning_rate": [0.001, 2],
        "n_estimators": [5, 50],
        "max_depth": [1, 20],
    },

    # 4. Random forest
    "RandomForest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10],
        "min_samples_split": [2, 10, 20],
        "min_samples_leaf": [1, 5, 10],
        "max_features": ["sqrt", "log2"],
    },

    # 5. Decision tree
    "DecisionTree": {
        "criterion": ["gini", "entropy", "log_loss"],
        "max_depth": [1, 20],
        "min_samples_split": [2, 50],
        "min_samples_leaf": [1, 50],
    },

    # 6. MLP
    "MLP": {
        "hidden_layer_sizes": [(10, 10), (30, 30)],
        "max_iter": [10, 20],
    },

    # 7. SVM
    "SVM": {
        "C": [1.0, 0.1],
        "tol": [0.001, 0.1],
    },

    # 8. KNN
    "KNN": {
        "n_neighbors": [2, 4, 6],
        "weights": ["uniform", "distance"],
        "leaf_size": [10, 30, 50],
    },
}
