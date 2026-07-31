import sys
from pathlib import Path

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

import os


import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
from  dl_utils import save_experiment_results, save_loss_plot, set_seed

from dataset import TitanicDataset
from data import *
from classical_ml.cl_utils import *
from deep_learning.dl_model import Model





def train_one_fold(fold, X_train, y_train, X_val, y_val, config):

    """
    Train model on one cross-validation fold.

    Args:
        fold (int): Current fold number.
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training targets.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation targets.
        config: Training configuration.

    Returns:
        tuple:
            best_val_loss (float): Best validation loss.
            best_model_state (dict): Model weights with best performance.
    """
    set_seed(config.general.seed + fold)

    train_dataset = TitanicDataset(X_train, y_train)
    val_dataset = TitanicDataset(X_val, y_val)

    g = torch.Generator()
    g.manual_seed(config.general.seed + fold)

    d_train = DataLoader(train_dataset, batch_size=config.model.dnn.batch_size, shuffle=True, generator=g)
    d_val = DataLoader(val_dataset, batch_size=config.model.dnn.batch_size, shuffle=False)

    model = Model()
    OptimizerClass = getattr(optim, config.model.dnn.optimizer)
    optimizer = OptimizerClass(model.parameters(), lr=config.model.dnn.lr, weight_decay=config.model.dnn.weight_decay)

    pos_weight = torch.tensor([549 / 342])
    loss_func = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.model.dnn.epoch, eta_min=1e-6)

    train_history, val_history = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    epoch_bar = tqdm(range(config.model.dnn.epoch), desc=f"Fold {fold} training", leave=False)
    for e in epoch_bar:
        model.train()
        train_losses = []
        for x, y_batch in d_train:
            pred = model(x).squeeze(-1)
            loss = loss_func(pred, y_batch.float())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        train_epoch_loss = np.mean(train_losses)
        train_history.append(train_epoch_loss)

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y_batch in d_val:
                pred = model(x).squeeze(-1)
                loss = loss_func(pred, y_batch.float())
                val_losses.append(loss.item())

        val_epoch_loss = np.mean(val_losses)
        val_history.append(val_epoch_loss)

        scheduler.step()

        epoch_bar.set_postfix(train=f"{train_epoch_loss:.4f}", val=f"{val_epoch_loss:.4f}")
        # early stopping
        if val_epoch_loss < (best_val_loss - config.model.dnn.min_delta):
            best_val_loss = val_epoch_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= config.model.dnn.patience:
                tqdm.write(f"Fold {fold}: early stop на эпохе {e}")
                break

    save_loss_plot(train_history, val_history, fold, output_dir="plots")

    return best_val_loss, best_model_state

def run_dl_training(config):
    """
    Run full deep learning training pipeline.

    Performs:
    - data loading
    - Stratified K-Fold splitting
    - model training on each fold
    - saving results and model weights

    Args:
        config: Configuration object with training parameters.

    Returns:
        list:
            Validation losses for each fold.
    """
    set_seed(config.general.seed)

    os.makedirs("plots", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    X, y = get_train_data()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.general.seed)

    fold_scores = []
    fold_model_states = []
    for fold, (train_idx, val_idx) in enumerate(tqdm(skf.split(X, y), total=skf.get_n_splits(), desc="Folds")):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        fold_score, fold_model_state = train_one_fold(fold, X_train, y_train, X_val, y_val, config)
        fold_scores.append(fold_score)
        fold_model_states.append(fold_model_state)
        tqdm.write(f"Fold {fold}: best val loss = {fold_score:.4f}")

    print(f"mean = {np.mean(fold_scores):.4f}, std = {np.std(fold_scores):.4f}")

    if config.save.save_model:
        torch.save({"model_states": fold_model_states, "scores": fold_scores}, "models/dnn_5_folds.pt")

    save_experiment_results(fold_scores, config)

    return fold_scores