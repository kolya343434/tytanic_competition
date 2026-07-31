from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline # чтобы было последовательное применение 
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression, RidgeClassifier

# linreg
def get_linear_regression(config):
   return LogisticRegression(C=np.inf, max_iter=1000)


def get_ridge(config):
    p = config.model.ridge
    return LogisticRegression(C=1 / p.alpha, max_iter=1000)

def get_lasso(config):
    p = config.model.lasso
    return LogisticRegression(
        solver="saga", l1_ratio=1, C=1 / p.alpha, max_iter=1000
    )


def get_elasticnet(config):
    p = config.model.elasticnet
    return LogisticRegression(
        solver="saga", C=1 / p.alpha, l1_ratio=p.l1_ratio, max_iter=1000
    )

# knn
def get_knn(config):
    p = config.model.knn
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(
            n_neighbors=p.n_neighbors,
            weights=p.weights,
            metric=p.metric
        )),
    ])


# decision_tree
def get_decision_tree(config):
    p = config.model.decision_tree
    return DecisionTreeClassifier(
        max_depth=p.max_depth,
        min_samples_split=p.min_samples_split,
        min_samples_leaf=p.min_samples_leaf,
        criterion=p.criterion,
        random_state=config.general.seed,
    )


# random_forest
def get_random_forest(config):
    p = config.model.random_forest
    return RandomForestClassifier(
        n_estimators=p.n_estimators,
        max_depth=p.max_depth,
        min_samples_split=p.min_samples_split,
        min_samples_leaf=p.min_samples_leaf,
        max_features=p.max_features,
        criterion=p.criterion,
        random_state=config.general.seed,
        n_jobs=-1,
    )


# catboost
def get_catboost(config):
    p = config.model.catboost
    return CatBoostClassifier(
        iterations=p.iterations,
        depth=p.depth,
        learning_rate=p.learning_rate,
        l2_leaf_reg=p.l2_leaf_reg,
        random_seed=config.general.seed,
        thread_count=-1,   
        logging_level='Silent',
    )


# lightgbm
def get_lightgbm(config):
    p = config.model.lightgbm
    return LGBMClassifier(
        n_estimators=p.n_estimators,
        max_depth=p.max_depth,
        learning_rate=p.learning_rate,
        num_leaves=p.num_leaves,
        min_child_samples=p.min_child_samples,
        random_state=config.general.seed,
        n_jobs=-1,
        verbose=-1,
    )

# xgboost
def get_xgboost(config):
    p = config.model.xgboost
    return XGBClassifier(
        n_estimators=p.n_estimators,
        max_depth=p.max_depth,
        learning_rate=p.learning_rate,
        min_child_weight=p.min_child_weight,  # Аналог min_child_samples
        reg_lambda=p.reg_lambda,  # L2-регуляризация 
        random_state=config.general.seed,
        n_jobs= -1,
        verbosity=0,  # чтоб не спамило
    )
# metrics

def accuracy_score(y_true, y_pred):
    return np.mean(y_true == (y_pred > 0.5).astype(int))

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


# registr methods

MODEL_REGISTRY = {
    "linear_regression": get_linear_regression,
    "lasso": get_lasso,
    "ridge": get_ridge,
    "elasticnet": get_elasticnet,
    "knn": get_knn,
    "decision_tree": get_decision_tree,
    "random_forest": get_random_forest,
    "catboost": get_catboost,
    "lightgbm": get_lightgbm,
    "xgboost" : get_xgboost,
}

METRICS_REGISTRY = {
    "accuracy": accuracy_score,
    "rmse": rmse,
}



# для стекинга 
META_MODEL_REGISTRY = {
    "linear_regression": get_linear_regression,
    "ridge": get_ridge,
}



def train_stacking(config, oof_predictions, y):
    """
    Train and evaluate the stacking meta-model using OOF predictions.

    Returns:
        Mean and standard deviation of the CV score.
    """
    X_meta = np.column_stack(list(oof_predictions.values()))

    meta_model = META_MODEL_REGISTRY[config.model.stacking.meta_model](config)

    # оценка качества стекинга через CV на мета-признаках
    skf = StratifiedKFold(n_splits=config.split.n_splits, shuffle=True, random_state=config.general.seed)
    scores = cross_val_score(meta_model, X_meta, y, cv=skf, scoring=config.metric.name)

    print(f"Stacking meta-model ({config.model.stacking.meta_model}): mean_score = {scores.mean():.4f}, std = {scores.std():.4f}")

    # финальное обучение мета-модели на всех OOF-данных
    meta_model.fit(X_meta, y)
    joblib.dump(meta_model, "models/stacking_meta.pkl")

    return scores.mean(), scores.std()