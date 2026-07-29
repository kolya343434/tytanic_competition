
from classical_ml.cl_model import MODEL_REGISTRY, METRICS_REGISTRY 
import numpy as np


from sklearn.model_selection import StratifiedKFold


import joblib
import json
import datetime

import os
os.makedirs("models", exist_ok=True)
os.makedirs("experiments", exist_ok=True)

def run_cv(model_fn, X, y, config, prediction_type="class"):# prediction_type= "class" or "proba" в стекинге нужна вероятность 
    skf = StratifiedKFold(n_splits=config.split.n_splits, shuffle=True, random_state=config.general.seed)
    oof_preds = np.zeros(len(X))
    fold_scores = []
    fold_models = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = MODEL_REGISTRY[model_fn](config)
        model.fit(X_tr, y_tr)

        #val_pred = model.predict(X_val)

        # усложнение логики из за стекинга
        if prediction_type == "class":
            val_pred = model.predict(X_val)

        elif prediction_type == "proba":
            if model_fn not in config.predict.ensemble_models:
                raise ValueError(
                    f"{model_fn} cannot be used for stacking because it does not support predict_proba()."
                )

            val_pred = model.predict_proba(X_val)[:, 1]




        oof_preds[val_idx] = val_pred
        score = METRICS_REGISTRY[config.metric.name](y_val, val_pred)
        fold_scores.append(score)
        fold_models.append(model)

    relevant_params = dict(config.model[model_fn])
    print(f"({model_fn}): mean_score = {np.mean(fold_scores)}, std = {np.std(fold_scores)}, params = {relevant_params}")

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    if config.save.save_model:
        # сохраняем модели вместе с их скорами в одном файле
        joblib.dump({"models": fold_models, "scores": fold_scores}, f"models/{model_fn}_5_folds.pkl")

    if config.save.save_oof:
        np.save(f"experiments/oof_{model_fn}.npy", oof_preds)

    if config.save.save_to_csv:
        model_params = json.dumps({"model_name": model_fn, **relevant_params})
        with open("experiments/results.csv", "a") as f:
            f.write(f"{run_id},{model_params},{np.mean(fold_scores):.4f},{np.std(fold_scores):.4f},{fold_scores}\n")

    return fold_scores, oof_preds