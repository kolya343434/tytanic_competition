import sys
from pathlib import Path

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

from deep_learning.dl_model import Model
import torch
import pandas as pd
import os
from data import get_test_data


def run_predict(config):
    """
    Generate predictions using all saved DNN fold models and
    save the averaged predictions as a Kaggle submission file.
    """
    X_test, passenger_ids = get_test_data()
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)

    checkpoint = torch.load("models/dnn_5_folds.pt", weights_only=False)

    models = []
    for state in checkpoint["model_states"]:
        m = Model()
        m.load_state_dict(state)
        m.eval()
        models.append(m)

    print(f"Загружено {len(models)} моделей, scores по фолдам: {checkpoint['scores']}")

    with torch.no_grad():
        all_probs = []
        for m in models:
            logits = m(X_test_tensor).squeeze(-1)
            probs = torch.sigmoid(logits)
            all_probs.append(probs)

        avg_probs = torch.stack(all_probs).mean(dim=0)
        preds = (avg_probs > 0.5).int()

    submission = pd.DataFrame({
        'PassengerId': passenger_ids,
        'Survived': preds.numpy()
    })

    output_dir = 'submissions'
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, 'submission.csv')
    submission.to_csv(file_path, index=False)
    print(f"Сохранено: {file_path}")


if __name__ == "__main__":
    from config import config
    run_predict(config)