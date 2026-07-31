
from classical_ml.cl_train import *
import os
import glob
from itertools import product


from sklearn.linear_model import Ridge, Lasso
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV



from omegaconf import OmegaConf
import os

def tune_gridsearch(model_name, X, y, config, param_grid):
    model_cls = MODEL_REGISTRY[model_name]

    grid = GridSearchCV(
        model_cls(config),
        param_grid,
        cv=config.split.n_splits,
        scoring=config.metric.name,
        n_jobs=1,
    )
    grid.fit(X, y)

    clean_params = {
        k.replace("base_estimator__", "").replace("model__", ""): v
        for k, v in grid.best_params_.items()
    }

    params_str = ", ".join(f"{k}={v}" for k, v in clean_params.items())
    print(f"Лучшие: {params_str}, {config.metric.name}: {grid.best_score_:.4f}")

    for k, v in clean_params.items():
        setattr(config.model[model_name], k, v)

    save_best_params(model_name, clean_params)

    return clean_params


def tune_gyperparam(model_fn, X, y, config):
    

    # knn
    n_neighbors_list = [3, 5, 7, 9, 11, 15, 21]
    weights_list = ['uniform', 'distance']
    metrics_list = ['euclidean', 'manhattan']

    # decision_tree
    max_depth_list = [3, 5, 7, 10, 15, None]
    min_samples_split_list = [2, 5, 10, 20]
    min_samples_leaf_list = [1, 2, 5, 10]
    criterion_list = ['gini', 'entropy']

    # randomforest
    max_depth_rf_list = [10, 20, None]
    min_samples_split_rf_list = [2, 10]
    min_samples_leaf_rf_list = [1, 4]
    n_estimators_list = [100, 300]
    max_features_list = ['sqrt']
    criterion_list = ['gini']

    # catboost
    depth_list = [4,  8]
    learning_rate_list = [0.01,  0.1]
    l2_leaf_reg_list = [1,  5]
    iterations_list = [200, 400]

    # lightgbm
    n_estimators_lgb_list = [10,15,25]
    max_depth_lgb_list = [3, 4]
    learning_rate_lgb_list = [0.01 ,0.05]
    num_leaves_list = [3,7]


    # xgboost
    n_estimators_xgb_list = [100, 200, 300]
    max_depth_xgb_list = [3, 5, 7]
    learning_rate_xgb_list =  [0.01, 0.05, 0.1]
    max_leaves_list = [ 7,14,16]



    # lin regres
    if model_fn in ["lasso", "ridge"]:
        tune_gridsearch(model_fn, X, y, config, {"C": [0.001, 0.01, 0.1, 1.0, 10.0]})

    elif model_fn == "elasticnet":
        tune_gridsearch(model_fn, X, y, config, {
            "C": [0.001, 0.01, 0.1, 1.0, 10.0],
            "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        })
    # knn
    elif model_fn == "knn":
        tune_gridsearch(model_fn, X, y, config, {
            "model__n_neighbors": n_neighbors_list,
            "model__weights": weights_list,
            "model__metric": metrics_list,
        })

    # decision_tree
    elif model_fn == "decision_tree":
        tune_gridsearch(model_fn, X, y, config, {
            "max_depth": max_depth_list,
            "min_samples_split": min_samples_split_list,
            "min_samples_leaf": min_samples_leaf_list,
            "criterion": criterion_list,
        })


    # randomforest
    elif model_fn == "random_forest":
        tune_gridsearch(model_fn, X, y, config, {
            "n_estimators": n_estimators_list,
            "max_depth": max_depth_rf_list,
            "min_samples_split": min_samples_split_rf_list,
            "min_samples_leaf": min_samples_leaf_rf_list,
            "max_features": max_features_list,
            "criterion": criterion_list,
        })

    # catboost
    elif model_fn == "catboost":
        tune_gridsearch(model_fn, X, y, config, {
            "depth": depth_list,
            "learning_rate": learning_rate_list,
            "l2_leaf_reg": l2_leaf_reg_list,
            "iterations": iterations_list,
        })

    # lightgbm
    elif model_fn == "lightgbm":
        tune_gridsearch(model_fn, X, y, config, {
            "n_estimators": n_estimators_lgb_list,
            "max_depth": max_depth_lgb_list,
            "learning_rate": learning_rate_lgb_list,
            "num_leaves": num_leaves_list,
        })

    # xgboost
    elif model_fn == "xgboost":
        tune_gridsearch(model_fn, X, y, config, {
            "n_estimators": n_estimators_xgb_list,
            "max_depth": max_depth_xgb_list,
            "learning_rate": learning_rate_xgb_list,
            "max_leaves": max_leaves_list,
        })




def get_last_model_path():
    """
    Return the path to the most recently saved model.
    """
    files = glob.glob("models/*_last_fold.pkl")
    latest_file = max(files, key=os.path.getmtime)  # по времени изменения файла
    return latest_file

# сохранение лучших гипепараметров 
def save_best_params(model_fn, best_params, path="best_params.yaml"):
    """
    Save the best hyperparameters for a model to a YAML file.
    """
    if os.path.exists(path):
        all_params = OmegaConf.load(path)
    else:
        all_params = OmegaConf.create({})

    all_params[model_fn] = best_params
    OmegaConf.save(all_params, path)
    print(f"Сохранено в {path}: {model_fn} -> {dict(best_params)}")