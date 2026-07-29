import sys
from pathlib import Path

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.append(str(PARENT_DIR))

from deep_learning.dl_model import Model   # импортируй класс Model из отдельного файла, не из train.py
import torch
import pandas as pd
import os
from data import get_test_data

X_test, passenger_ids = get_test_data()
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)

models = []
for fold in range(5):
    m = Model()
    m.load_state_dict(torch.load(f"models/model_fold_{fold}.pt"))
    m.eval()
    models.append(m)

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
    'Survived': preds.numpy()          # tensor -> numpy для корректной записи в DataFrame
})

output_dir = 'submissions'
os.makedirs(output_dir, exist_ok=True)
file_path = os.path.join(output_dir, 'submission.csv')
submission.to_csv(file_path, index=False)
print(f"Сохранено: {file_path}")