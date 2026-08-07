from omegaconf import OmegaConf


config = {
    
    # 1. БАЗОВЫЕ И НЕИЗМЕНЯЕМЫЕ НАСТРОЙКИ 
    # =========================================================================

    'general': {
        'num_classes': 250, 
        'experiment_name': '200e',
        'seed': 0xFACED,
    },

    'run': {   # перед запуском ознакомиться с : predict , stacking , model
    'action': 'train',
        # варианты:
        # 'train'              — обучение (classic ML или DNN или stacking, смотря на config.model.model_name)
        # 'predict'             — только инференс (используются уже сохранённые модели)
        # 'train_and_predict'   — обучение + сразу инференс
        # 'stacking'            — обучение стекинга (base_models + мета-модель)
    },


    'paths': {
        'path_to_train_csv': './dataset/train.csv',
        'path_to_test_csv': './dataset/test.csv',
        
    },

    # настройки предикт файла только для классик мл , обязательно здесь надо выбрать нужную настройку 
    'predict': {
        'mode': 'single',              # 'single' | 'ensemble_avg' | 'ensemble_voting' |  stacking
        'model_name': 'linear_regression',      # используется, если mode == 'single' , а также важно чтобы эта модель была обучена до этого
        'ensemble_models': [  "linear_regression" ,"random_forest", "xgboost", "lightgbm"],  # для ensemble режимов
        'use_folds': 'all',   # 'all' | 'best' 
    },

    

    'model': {
        'model_name': "linear_regression", #stacking , dnn , linear_regression,  ridge, lasso,  elasticnet,  knn,  decision_tree, random_forest, catboost, lightgbm, xgboost 
        # для стекинга 
        'stacking': {
                'base_models': ["linear_regression" ,"random_forest", "xgboost", "lightgbm"],
                'meta_model': "linear_regression",   # или linear_regression , ridge
            },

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

        'device': 'cuda',
        
    },


    'split': {
        'n_splits': 5,
    },

    'save': {
        'save_model': True,
        'save_oof': True,
        'save_to_csv': True
    }

    
    
}

config = OmegaConf.create(config)