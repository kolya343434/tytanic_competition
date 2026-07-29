import datetime
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_loss_plot(train_history, val_history, fold, output_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(train_history, label="train loss")
    ax.plot(val_history, label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title(f"Fold {fold}: train vs val loss")
    ax.legend()
    ax.grid(True)
    fig.savefig(os.path.join(output_dir, f"fold_{fold}_loss.png"))
    plt.close(fig)

def save_experiment_results(fold_scores, config):
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    relevant_params = dict(config.model.dnn)

    if config.save.save_to_csv:
        csv_file_path = "experiments/results.csv"
        model_params = json.dumps({"model_name": "Model", **relevant_params})
        file_exists = os.path.isfile(csv_file_path)

        with open(csv_file_path, "a", encoding="utf-8") as f:
            if not file_exists:
                f.write("run_id,params,mean_score,std_score,fold_scores\n")

            fold_scores_str = f'"{fold_scores}"'
            params_str = f'"{model_params}"'
            f.write(f"{run_id},{params_str},{np.mean(fold_scores):.4f},{np.std(fold_scores):.4f},{fold_scores_str}\n")
    
    
        print(f"Эксперимент {run_id} успешно сохранён!")

