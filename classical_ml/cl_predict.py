import os
from pathlib import Path
import sys

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

from omegaconf import OmegaConf
import numpy as np
import pandas as pd

from config import *
from data import *
from classical_ml.cl_utils import MODEL_REGISTRY
import joblib
import json
import datetime



# для стекинга 
def load_meta_model():
    """
    Load the trained stacking meta-model from disk.
    """
    return joblib.load("models/stacking_meta.pkl")

# загрузка параметров натренерованной модели
def load_trained_models(model_name):
    """
    Load trained cross-validation models and their validation scores.
    """
    path = f"models/{model_name}_5_folds.pkl"
    return joblib.load(path)

# прогоняем модель по фолдам и усреднеям или берем параметры с лучшего форлда 
def predict_proba_avg_folds(model_name, X_test, use_folds='all', higher_is_better=True):
    """
    Predict class probabilities using either all CV folds (averaged)
    or the single best-performing fold.
    """
    data = load_trained_models(model_name)
    models = data["models"]
    scores = data["scores"]

    if use_folds == 'all':
        fold_probs = [m.predict_proba(X_test)[:, 1] for m in models]
        return np.mean(fold_probs, axis=0)

    elif use_folds == 'best':
        best_idx = np.argmax(scores) if higher_is_better else np.argmin(scores)
        model = models[best_idx]
        return model.predict_proba(X_test)[:, 1]

    
# функция нужна чтобы для каждой из базовой модели в ансамбле получить ответы
def get_model_probs(model_names, X_test, use_folds='all', config=None):
    """
    Generate probability predictions for multiple trained models.
    Returns a dictionary {model_name: probabilities}.
    """
    probs_dict = {}
    for name in model_names:
        probs_dict[name] = predict_proba_avg_folds(
            name, X_test, use_folds, higher_is_better=config.metric.higher_is_better
        )
        print(f"{name}: предсказания получены (use_folds={use_folds})")
    return probs_dict

# прнедсказания для одиночной модели
def predict_single(config, X_test, threshold=0.5):
    """
    Predict labels using a single trained model.
    """
    probs_dict = get_model_probs([config.predict.model_name], X_test, config.predict.use_folds, config)
    probs = probs_dict[config.predict.model_name]
    return (probs > threshold).astype(int)

# прнедсказания для ансамбля усреднение 
def predict_ensemble_avg(config, X_test, threshold=0.5):
    """
    Predict labels by averaging probabilities from multiple models.
    """
    probs_dict = get_model_probs(config.predict.ensemble_models, X_test, config.predict.use_folds, config)
    avg_probs = np.mean(list(probs_dict.values()), axis=0)
    return (avg_probs > threshold).astype(int)

# прнедсказания для ансамбля голосование 
def predict_ensemble_voting(config, X_test, threshold=0.5):
    probs_dict = get_model_probs(config.predict.ensemble_models, X_test, config.predict.use_folds, config)
    votes = np.array([(p > threshold).astype(int) for p in probs_dict.values()])
    return (votes.mean(axis=0) > threshold).astype(int)

# для стекинга 
def predict_stacking(config, X_test):
    probs_dict = get_model_probs(
        config.model.stacking.base_models,
        X_test,
        config.predict.use_folds,
        config
    )

    X_meta = np.column_stack(list(probs_dict.values()))

    meta_model = load_meta_model()

    preds = meta_model.predict(X_meta)

    return (preds > 0.5).astype(int)


# сохранение ответов на тестовых данных
def save_submission(passenger_ids, preds, filename):
    submission = pd.DataFrame(
        {"PassengerId": passenger_ids, "Survived": preds}
    )
    output_dir = "submissions"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, filename)
    submission.to_csv(file_path, index=False)
    print(f"Сохранено: {file_path}")


# Словарь принимает (config, X_tr, y_tr, X_te)
PREDICT_DISPATCH = {
    "single": lambda cfg, X: predict_single(cfg, X),
    "ensemble_avg": lambda cfg, X: predict_ensemble_avg(cfg, X),
    "ensemble_voting": lambda cfg, X: predict_ensemble_voting(cfg, X),
    "stacking": lambda cfg, X: predict_stacking(cfg, X),
}

def run_predict(config):
    X_test, passenger_ids = get_test_data()   

    mode = config.predict.mode
    preds = PREDICT_DISPATCH[mode](config, X_test)

    filename = f"submission_{mode}.csv"
    save_submission(passenger_ids, preds, filename)