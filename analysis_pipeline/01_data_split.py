"""
01_data_split.py
Data splitting into training and test cohorts (7:3), as described in the Methods section.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split as TTS


def datasplit(df_input, label="LABEL", validation_ratio=0.15,
              validation_set=False, test_ratio=0.3, randomState=42):
    """
    Data splitting.

    df_input:        input DataFrame
    label:           label column name (0: training, 1: validation/test, 2: test)
    validation_set:  whether to further split a validation set
    validation_ratio: validation proportion
    test_ratio:      test proportion (set to 0.3 for the 7:3 split used in this study)
    randomState:     random seed
    """
    features = df_input.columns.values.tolist()
    if label in features:
        df_input = df_input.drop([label], axis=1)

    train, test = TTS(df_input, test_size=test_ratio, random_state=randomState)
    train[label] = 0

    if validation_set:
        train, valid = TTS(train, test_size=validation_ratio, random_state=randomState)
        valid[label] = 1
        test[label] = 2
        result_df = pd.concat([train, valid, test], axis=0)
    else:
        test[label] = 1
        result_df = pd.concat([train, test], axis=0)

    return {
        "status": "success",
        "result_df": result_df,
        "n_train": len(train),
        "n_test": len(test),
    }
