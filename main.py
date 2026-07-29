from classical_ml.cl_utils import *
from data import *
from classical_ml.cl_pipline import *
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent / "deep_learning"))

from config import config

from classical_ml.cl_pipline import run_baseline_pipeline
from classical_ml.cl_predict import run_predict



#avaliable models
"""       
            "linear_regression": 
            "lasso": 
            "ridge": 
            "elasticnet": 
            knn
            decision_tree
            random_forest
            catboost
            lightgbm
        
"""


#if config.model.model_name  == "dnn":
   # run_dl_training(config)
#else:

#run_baseline_pipeline(config)
#run_stacking_pipeline(config)
run_predict(config)

    

