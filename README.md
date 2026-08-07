# Titanic ML Pipeline

Полный пайплайн для соревнования [Kaggle Titanic](https://www.kaggle.com/competitions/titanic).

## Структура проекта

```
.
├── config.py                  # Единая точка конфигурации всего пайплайна
├── data.py                    # Загрузка сырых CSV, препроцессинг, feature engineering
├── main.py                    # Точка входа —  запуск нужного пайплайна
│
├── classical_ml/
│   ├── cl_model.py            # Фабрики классических моделей 
│   ├── cl_train.py            # run_cv — сохранение моделей/логов и обучение классических моеделей 
│   ├── cl_pipline.py          # run_baseline_pipeline, run_stacking_pipeline ( хранения вспомогательных функций для мейн )
│   ├── cl_predict.py          # Инференс: запуск моделей на тестовых данных и сохранение
│   └── cl_utils.py            # вспомогательные функции: тюнинг гиперпараметров, сохранение best_params.yaml  
│
├── deep_learning/
│   ├── dl_model.py            # Архитектура нейросети 
│   ├── dl_train.py            # run_dl_training — CV-обучение с early stopping
│   ├── dl_predict.py          # Инференс модели 
│   ├── dl_utils.py            # вспомогательные функции: set_seed, построение графиков train/val loss
│   ├── dataset.py             # класс датасет для обработки данных для днн модели
│
├── dataset/                   # Исходные данные (train.csv, test.csv, gender_submission.csv)
├── experiments/
│   ├── results.csv            # Лог всех запусков: параметры, mean/std score, fold_scores
│   └── oof_*.npy              # Out-of-fold предсказания (стекинга)
├── models/                    # Сохранённые параметры моделей (по 5 фолдов на алгоритм)
├── plots/                     # Графики train vs val loss (по фолдам, для DNN)
├── submissions/               # Готовые файлы для загрузки на Kaggle
├── best_params.yaml           # Последние подобранные гиперпараметры по каждой модели
├── eda.ipynb                  # Разведочный анализ данных
├── future_importance.ipynb  # Эксперименты с новыми признаками(анализ future importance)
└── house-prices-advanced-regression-techniques.zip               
```

## Принципы, на которых построен пайплайн

- **Сырые данные неизменны.** `train.csv`/`test.csv` никогда не перезаписываются. Весь препроцессинг выполняется заново при каждом запуске через `preprocess()` в `data.py` .
- **EDA — только исследование.** Ноутбуки `eda.ipynb`/`feature_engineering.ipynb` ничего не сохраняют на диск; вся логика трансформаций, которую решили оставить, переносится кодом в `data.py`.
- **Конфиг — единая точка запуска** Все гиперпараметры моделей, пути к данным, настройки сохранения и режим инференса задаются в `config.py` .
- **Реестры ** `MODEL_REGISTRY`, `METRICS_REGISTRY`, `PREDICT_DISPATCH` — добавление новой модели/режима не требует правки диспетчерской логики.

## Feature Engineering

Помимо стандартных признаков (Pclass, Sex, Embarked, Age_band, Fare_cat, Family_Size, Alone, Initial — извлечён из имени), добавлен признак:

- **`Family_Survival`** — доля выживших женщин и детей в той же семейной группе (Фамилия + номер билета). Словарь строится **только по train** (`build_family_survival_map`), чтобы не было утечки данных; для test и для одиночных пассажиров без статистики подставляется нейтральное значение `0.5`.

## Классические ML-модели

Поддерживаемые алгоритмы (регистрируются в `MODEL_REGISTRY`):

| Модель | Особенности реализации |
|---|---|
| `linear_regression`, `ridge`, `lasso`, `elasticnet` | `LogisticRegression`  |
| `knn` | `Pipeline(StandardScaler + KNeighborsClassifier)` — масштабирование обязательно для корректных расстояний |
| `decision_tree`, `random_forest` | `sklearn`, без масштабирования |
| `catboost`, `lightgbm` | Градиентный бустинг, гиперпараметры под маленький датасет (ограниченная глубина/`num_leaves`, чтобы не переобучаться на ~890 строках) |

**Кросс-валидация:** `StratifiedKFold(n_splits=5)` .

**Тюнинг гиперпараметров:** `tune_gyperparam()` → `GridSearchCV` по каждой модели .

**Сохранение моделей:** для каждого алгоритма сохраняются **все 5 моделей** (по одной на фолд) в одном файле `models/{model_name}_5_folds.pkl`, вместе с их val-скорами. При инференсе можно выбрать режим через `config.predict.use_folds`:
- `"all"` — усреднение вероятностей по всем 5 фолдам (рекомендуемый, статистически надёжный вариант),
- `"best"` — фолд с лучшим val score,

## Нейросеть (PyTorch)

Простой MLP , обучается той же схемой CV (`StratifiedKFold`, 5 фолдов), с:
- **Early stopping** по val loss (`patience`, `min_delta` — из конфига);
- **CosineAnnealingLR** — для снижения learning rate;
- **`BCEWithLogitsLoss(pos_weight=...)`** ;
- **Полная детерминированность** — фиксация seed для `random`/`numpy`/`torch`, включая `DataLoader` через явный `torch.Generator`, отдельный детерминированный seed на каждый фолд;
- Графики train/val loss сохраняются по каждому фолду в `plots/fold_N_loss.png` (перезаписываются при новом запуске).

Инференс — усреднение вероятностей всех 5 моделей (`deep_learning/dl_predict.py`), аналогично classic ML.

## Ансамбли

Три реализованных подхода (`config.predict.mode`):

1. **Averaging** — среднее  нескольких моделей.
2. **Voting** — голосование большинством по бинарным предсказаниям.
3. **Stacking** — мета-модель (`Ridge`/`LogisticRegression`) обучается на OOF-предсказаниях (out-of-fold ) базовых моделей как признаках. Качество мета-модели оценивается через `cross_val_score` на тех же OOF-признаках, чтобы можно было сравнить со скором отдельных базовых моделей.

Модели для ансамбля и мета-модель задаются в `config.stacking`/`config.predict.ensemble_models`.

## Логирование экспериментов

Каждый запуск `run_cv` дописывает строку в `experiments/results.csv`: `run_id, params (JSON), mean_score, std_score, fold_scores`.  `best_params.yaml`  хранится только **последний** подобранный набор параметров на каждую модель .

## Запуск

Всё управляется через `config.py` (какая модель/режим активны) и единую точку входа `main.py`:
по дефолту установлено обучение байзлайна(linear_regression) и вывод информации о качестве на валидации




## Конфигурация запуска (config.py)

Порядок настройки перед запуском:

1. **`run.action`** — выбираем режим: `train` / `predict` / `train_and_predict` / `stacking`
2. Если **`predict`** — настраиваем секцию `predict` (mode, model_name, ensemble_models, use_folds). ⚠️ Важно: указывать можно только те модели, которые уже обучены — иначе пайплайн упадёт при инференсе.
3. Если **`train`** — идём в `model`, выбираем `model_name` и её гиперпараметры

более подробное пояснение функционала 
### run
| Значение | Что делает |
| :--- | :--- |
| `train` | Обучение (classic ML / DNN / stacking — зависит от `model.model_name`) |
| `predict` | Только инференс на уже сохранённых моделях |
| `train_and_predict` | Обучение + сразу инференс |
| `stacking` | Обучение стекинга (base_models + мета-модель) |

### predict (используется только при action = 'predict')
- `mode`: `single` / `ensemble_avg` / `stacking`
- `model_name`: используется при `mode == 'single'`
- `ensemble_models`: список моделей для `mode == 'ensemble_avg'`
- `use_folds`: `all` / `best`

### model (используется только при action = 'train')
- `model_name`: `stacking`, `dnn`, `linear_regression`, `ridge`, `lasso`, `elasticnet`, `knn`, `decision_tree`, `random_forest`, `catboost`, `lightgbm`, `xgboost`
- `stacking.base_models` / `stacking.meta_model` — настройки стекинга
- гиперпараметры каждой модели — в соответствующей секции (выбранные гиперпараметры для классик мл будут работать только если закомментировать в файле cl_pipline внутри функции run_baseline_pipeline строку tune_gyperparam(model_fn, X, y, config))

```python


python main.py

py -m pip install -r requirements.txt
```

`main.py` определяет, что запускать, по `config.model.model_name` .


## Baseline
 

The baseline model is **Logistic Regression**.

| Model | CV | Public LB |
| :--- | ---: | ---: |
| Linregression Regression | **0.7968** | **0.78947** |

## Final Results

| Model | CV | Public LB |
| :--- | ---: | ---: |
| Logistic Regression | 0.7968 | 0.78947 |
| LightGBM | **0.8350** | 0.77511 |
| CatBoost | 0.8316 | 0.77511 |
| Random Forest | 0.8260 | 0.75598 |
| DNN | 0.7870 | 0.77272 |
| Ensemble | 0.8305 | **0.77990** |


дисклеймер: к сожалению не все эксперементы могут совпасть точно тк в процессе разрработки проекта вносились достаточные изменения в структуру 

более подробные пояснения и експеременты и выводы здесь https://pond-gasoline-587.notion.site/tytanic-tamplate-3a6716d12a948064a573c60ca47adf9c

