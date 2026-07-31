from classical_ml.cl_utils import *
from data import *
from classical_ml.cl_pipline import *
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "deep_learning"))

from config import config
from deep_learning.dl_predict import run_predict as run_dl_predict
from classical_ml.cl_pipline import run_baseline_pipeline
from classical_ml.cl_predict import run_predict
from classical_ml.cl_predict import run_predict as run_classic_predict
from deep_learning.dl_train import *



def train():
    if config.model.model_name == "dnn":
        run_dl_training(config)
    elif config.model.model_name == "stacking":
        run_stacking_pipeline(config)
    else:
        run_baseline_pipeline(config)


def predict():
    if config.model.model_name == "dnn":
        run_dl_predict(config)
    else:
        run_classic_predict(config)


def train_and_predict():
    train()
    predict()



RUN_DISPATCH = {
    "train": train,
    "predict": predict,
    "train_and_predict": train_and_predict,

}


if __name__ == "__main__":
    RUN_DISPATCH[config.run.action]()

