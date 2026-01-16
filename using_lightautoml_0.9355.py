import os
import numpy as np
import pandas as pd
import copy
from pathlib import Path
from sklearn.metrics import mean_squared_error, accuracy_score

# LightAutoML presets, task and report generation
from lightautoml.automl.presets.tabular_presets import TabularAutoML, TabularUtilizedAutoML
from lightautoml.tasks import Task

from dataset_funcs import RANDOM_SEED, read_data, generate_features

# from custom_stacking import CustomStackingRegressor, custom_rmse

from print_time import print_time, print_msg

# from set_all_seeds import set_all_seeds

__import__("warnings").filterwarnings('ignore')

# set_all_seeds(seed=RANDOM_SEED)

sub_pref = 'lam_'

start_time = print_msg('Обучение TabularAutoML ...')

train_df, test_df = read_data()

if 'VIEWS' in test_df.columns:
    test_df.drop(columns=['VIEWS'], inplace=True)

exclude_columns = [

]

cat_columns = ['CHANNEL_NAME',
               'day_type',
               'day_of_week',
               'month',
               ]
features2drop = []
numeric_columns = []

model_columns = [col for col in test_df.columns.to_list() if col not in exclude_columns]

train = train_df[model_columns + ['VIEWS']]
# ---- Лог-таргет ----
train['VIEWS'] = np.log1p(train['VIEWS'])
target = train['VIEWS']
test = test_df[model_columns].copy()

# ---- Генерация признаков ----
train, channel_stats, channel_daytype_stats = generate_features(train, fit=True)
train['VIEWS'] = target
test = generate_features(test,
                         channel_stats=channel_stats,
                         channel_daytype_stats=channel_daytype_stats,
                         fit=False)

model_columns = [col for col in test.columns.to_list() if col not in exclude_columns]
cat_columns = [col for col in cat_columns if col in model_columns + features2drop]
num_columns = [col for col in model_columns if col not in cat_columns + features2drop]

for col in cat_columns:
    train[col] = train[col].astype('category')
    test[col] = test[col].astype('category')

exclude_columns = features2drop + exclude_columns

print('Обучаюсь на колонках:', model_columns)
print('Категорийные колонки:', cat_columns)
print('Исключенные колонки:', exclude_columns)

print('train.shape', train.shape, 'пропусков:', train.isna().sum().sum())
print('test.shape', test.drop(columns=features2drop, errors='ignore').shape,
      'пропусков:', test.isna().sum().sum())

task = Task('reg', loss='rmsle', metric='rmsle')

roles = {'target': 'VIEWS'}

TIMEOUT = 600 * 3
N_FOLDS = 3
N_THREADS = 32
TARGET_NAME = 'VIEWS'

# Настройка GPU параметров для каждой модели
advanced_params = {
    "lgb_params": {
        "default_params": {
            "device": "gpu",  # Использовать GPU для LightGBM
            "gpu_platform_id": 0,
            "gpu_device_id": 0,
            "num_threads": N_THREADS,
            "random_state": RANDOM_SEED,
        }
    },
    "cb_params": {
        "default_params": {
            "task_type": "GPU",  # Использовать GPU для CatBoost
            "devices": "0",  # Использовать GPU 0
            "thread_count": N_THREADS,
            "random_seed": RANDOM_SEED,
            "verbose": 0
        }
    },
    "xgb_params": {
        "default_params": {
            "tree_method": "gpu_hist",  # Для GPU используйте 'gpu_hist'
            "n_jobs": N_THREADS,
            "random_state": RANDOM_SEED,
            "verbosity": 0
            # Для XGBoost GPU нужно установить 'tree_method': 'gpu_hist' или 'cuda'
            # Но это лучше делать через env переменные
        }
    }
}

# automl = TabularAutoML(
#     task=task,
#     timeout=TIMEOUT,
#     cpu_limit=N_THREADS,
#     memory_limit=64,
#     general_params={
#         'use_algos': [
#             [
#                 'lgb_tuned',
#                 'cb_tuned',
#                 'xgb_tuned',
#             ],
#             [
#                 'lgb_tuned',  # Финал: только LightGBM
#             ],
#         ],
#     },
#     reader_params={
#         'n_jobs': N_THREADS,
#         'cv': N_FOLDS,
#         'random_state': RANDOM_SEED
#     },
#     lgb_params=advanced_params["lgb_params"],  # GPU для LightGBM
#     cb_params=advanced_params["cb_params"],  # GPU для CatBoost
#     xgb_params=advanced_params["xgb_params"]  # Параметры XGBoost
# )

# automl = TabularAutoML(
#     task=task,
#     timeout=TIMEOUT,
#     cpu_limit=N_THREADS,
#     memory_limit=64,
#     general_params={
#         'use_algos': [[
#             # 'rf',
#             'lgb',
#             'lgb_tuned',
#             'cb_tuned',
#             'linear_l2',
#             # 'xgb_tuned',
#         ],
#             [
#                 'lgb_tuned',
#                 # 'rf',
#                 # 'linear_l2',
#             ],
#         ],
#         # 'use_algos': 'auto',
#         # 'custom_params': custom_params,
#     },
#     reader_params={'n_jobs': N_THREADS, 'cv': N_FOLDS, 'random_state': RANDOM_SEED}
# )

automl = TabularAutoML(
    task=task,
    timeout=TIMEOUT,
    cpu_limit=N_THREADS,
    memory_limit=64,
    reader_params={'n_jobs': N_THREADS, 'cv': N_FOLDS, 'random_state': RANDOM_SEED}
)

oof_predictions = automl.fit_predict(train, roles=roles, verbose=1)
predict_test = automl.predict(test)

print(f'OOF score: {mean_squared_error(train["VIEWS"], oof_predictions.data[:, 0])}')

# Сохранение предсказаний в файл
test_df['VIEWS'] = predict_test.data[:, 0]
test_df['VIEWS'] = np.expm1(test_df['VIEWS'])  # обратное преобразование!
test_df[['CPM', 'CHANNEL_NAME', 'DATE', 'VIEWS']].to_csv('../lama.csv', index=False)

print_time(start_time)
