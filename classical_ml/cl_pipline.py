from classical_ml.cl_utils import *
from data import *
from classical_ml.cl_model import train_stacking

import os
import pandas as pd
import numpy as np


def run_baseline_pipeline(config):
    """
    Run the baseline ML pipeline: tuning, cross-validation and model training.
    """
    X, y = get_train_data()

    model_fn = config.model.model_name

    tune_gyperparam(model_fn, X, y, config)

    config.save.save_to_csv = True
    config.save.save_model = True

    prediction_type = "class"
    run_cv(model_fn, X, y, config, prediction_type)

    config.save.save_to_csv = False
    config.save.save_model = False


def run_stacking_pipeline(config):
    """
    Train and evaluate a stacking ensemble using OOF predictions.
    """
    X, y = get_train_data()

    oof_predictions = {}

    for model_name in config.stacking.base_models:

        config.model.model_name = model_name

        _, oof = run_cv(
            model_name,
            X,
            y,
            config,
            prediction_type="proba"
        )

        oof_predictions[model_name] = oof

    train_stacking(config, oof_predictions, y)