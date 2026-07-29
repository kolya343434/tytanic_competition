from omegaconf import OmegaConf


config = {
    
    # 1. БАЗОВЫЕ И НЕИЗМЕНЯЕМЫЕ НАСТРОЙКИ 
    # =========================================================================

    'general': {
        'num_classes': 250, 
        'experiment_name': '200e',
        'seed': 0xFACED,
    },


    'paths': {
        'path_to_train_csv': './dataset/train.csv',
        'path_to_test_csv': './dataset/test.csv',
        
    },

    'predict': {
        'mode': 'stacking',              # 'single' | 'ensemble_avg' | 'ensemble_voting' | 'ensemble_stacking' | stacking
        'model_name': 'linear_regression',      # используется, если mode == 'single'
        'ensemble_models': [  "linear_regression" ,"random_forest", "xgboost", "lightgbm"],  # для ensemble режимов
        'use_folds': 'best',   # 'all' | 'best' 
    },

    # для стекинга 
    'stacking': {
        'base_models': ["linear_regression" ,"random_forest", "xgboost", "lightgbm"],
        'meta_model': "linear_regression",   # или linear_regression , ridge
    },

    'model': {
        'model_name': "lightgbm", # linear_regression,  ridge, lasso,  elasticnet,  knn,  decision_tree, random_forest, catboost, lightgbm, xgboost

        'linear_regression': {},

        'ridge': {
            'alpha': 0.5,
        },

        'lasso': {
            'alpha': 0.5,
        },

        'elasticnet': {
            'alpha': 0.5,
            'l1_ratio': 0.4,
        },

        'knn': {
            'n_neighbors': 15,
            'weights': 'uniform',
            'metric': 'manhattan',
        },

        'decision_tree': {
            'max_depth': 3,
            'min_samples_split': 10,
            'min_samples_leaf': 2,
            'criterion': 'entropy',
        },

        'random_forest': {
            'n_estimators': 25,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'criterion': 'gini',
        },


        'catboost': {
            'iterations': 500,
            'depth': 3,
            'learning_rate': 0.03,
            'l2_leaf_reg': 5,
        },

        'lightgbm': {
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.03,
            'num_leaves': 4,
            'min_child_samples': 20,
        },

        'xgboost': {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'max_leaves': 7,          # Аналог num_leaves 
            'min_child_weight': 20,    # Аналог min_child_samples 
            'reg_lambda': 1.0
        },

        'dnn' :{
            "lr": 0.01, #+
            "batch_size": 32,
            "epoch": 10,     #+
            "patience": 5, #+
            "optimizer": 'AdamW',#+
            "activation": "GELU",
            'weight_decay': 1e-2  ,#+
            'min_delta' : 0.01
        }

    },
    'loss': {
        
    },

    'metric': {
        'name': 'accuracy',
        'params': {},
        'higher_is_better': True
    },

    # 2. ПАРАМЕТРЫ ЭКСПЕРИМЕНТА И ГИПЕРПАРАМЕТРЫ 
    # =========================================================================

    
    'training': {
        'num_epochs': 200,
        'early_stopping_epochs': 100,
        'lr': 1e-4 / 100,

        'mixed_precision': True,
        'gradient_accumulation': False,
        'gradient_clipping': False,
        'gradient_accumulation_steps': 8,
        'clip_value': 2,
        
        'warmup_scheduler': True,
        'warmup_epochs': 5,
        'warmup_multiplier': 100,

        'debug': False,
        'number_of_train_debug_samples': 5000,
        'number_of_val_debug_samples': 1000,

        'device': 'cuda',
        'save_best': True,
        'save_last': False,
        'verbose_plots': False,
        'resume_from_latest_checkpoint': False,
    },


    'split': {
        'n_splits': 5,
    },

    'save': {
        'save_model': False,
        'save_oof': False,
        'save_to_csv': True
    }

    
    
}

config = OmegaConf.create(config)