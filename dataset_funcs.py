# https://lk.hackathon.clickise.org/personal/solution

import pandas as pd
import numpy as np
import holidays

RANDOM_SEED = 42


# Функция временного split’а по каналам
def temporal_train_val_split(df, val_ratio=0.1, time_col='DATE', group_col='CHANNEL_NAME'):
    """
    Разделяет DataFrame на train и val по временному принципу внутри каждой группы.
    Parameters:
    - df: pd.DataFrame с колонками time_col и group_col
    - val_ratio: доля последних наблюдений, отводимых под валидацию (0 < val_ratio < 1)
    - time_col: имя колонки с датой/временем
    - group_col: имя колонки с группировкой (например, канал)
    Returns:
    - train_df, val_df
    """
    train_list, val_list = [], []
    for channel, group in df.groupby(group_col):
        n = len(group)
        if n == 0:
            continue

        n_val = max(1, int(n * val_ratio))  # минимум 1 запись в val
        n_train = n - n_val

        # Гарантируем, что train не пустой
        if n_train <= 0:
            n_train = 1

        train_part = group.iloc[:n_train]
        val_part = group.iloc[n_train:]

        train_list.append(train_part)
        val_list.append(val_part)

    train_df = pd.concat(train_list, ignore_index=True)
    val_df = pd.concat(val_list, ignore_index=True)

    return train_df, val_df


def compute_days_to_nearest_holiday(date_series, holiday_dates):
    """
    Для каждой даты в date_series возвращает:
        > 0 — дней до ближайшего будущего праздника
        < 0 — дней с последнего прошедшего праздника
        = 0 — сегодня праздник
    """
    date_series = pd.to_datetime(date_series)
    days_to_holiday = []

    for dt in date_series:
        # Найти ближайший праздник ДО и ПОСЛЕ
        past_holidays = holiday_dates[holiday_dates <= dt]
        future_holidays = holiday_dates[holiday_dates > dt]

        last_holiday = past_holidays.max() if not past_holidays.empty else None
        next_holiday = future_holidays.min() if not future_holidays.empty else None

        if dt in holiday_dates.values:
            days_to_holiday.append(0)
        elif last_holiday is None:
            # Все праздники — в будущем
            days_to_holiday.append((next_holiday - dt).days)
        elif next_holiday is None:
            # Все праздники — в прошлом
            days_to_holiday.append(-(dt - last_holiday).days)
        else:
            days_after = (dt - last_holiday).days
            days_before = (next_holiday - dt).days
            if days_after <= days_before:
                days_to_holiday.append(-days_after)
            else:
                days_to_holiday.append(days_before)

    return np.array(days_to_holiday)


def add_russian_holiday_features(df):
    """
    Добавляет календарные признаки для России:
    - is_holiday: официальный выходной/праздник
    - is_pre_holiday: день перед выходным/праздником (часто высокая активность)
    - is_post_holiday: день после длинных каникул (часто низкая активность)
    - holiday_name: название праздника (опционально, можно использовать для категоризации)
    """
    df = df.copy()

    # Убедимся, что DATE — datetime
    if not pd.api.types.is_datetime64_any_dtype(df['DATE']):
        df['DATE'] = pd.to_datetime(df['DATE'])

    # Признаки
    df['is_holiday'] = df['DATE'].apply(lambda x: x in ru_holidays).astype(int)

    # День перед праздником/выходным (включая субботу-воскресенье)
    df['is_weekend'] = (df['DATE'].dt.dayofweek >= 5).astype(int)
    df['is_non_working'] = (df['is_holiday'] | df['is_weekend']).astype(int)

    # Сдвинем вперёд, чтобы отметить предпраздничный день
    df['is_pre_holiday'] = df['is_non_working'].shift(-1).fillna(0).astype(int)

    # День после длинного отдыха (например, вторник после пн-вт каникул)
    df['is_post_holiday'] = (
            (df['is_non_working'].shift(1) == 1) &
            (df['is_non_working'] == 0) &
            (df['is_non_working'].rolling(window=3, min_periods=1).sum().shift(1) >= 2)
    ).astype(int)

    # Опционально: название праздника (можно позже использовать для группировки)
    df['holiday_name'] = df['DATE'].apply(lambda x: ru_holidays.get(x, ''))

    # Пред-выходной и после-выходной
    df['is_pre_non_working'] = df['is_non_working'].shift(-1).fillna(0).astype(int)
    df['is_after_non_working'] = df['is_non_working'].shift(1).fillna(0).astype(int)

    # КАТЕГОРИАЛЬНЫЙ ПРИЗНАК (Инициализируем категорию)
    day_type = pd.Series(0, index=df.index)  # 0 = обычный_рабочий

    # 3 - не_рабочий день
    day_type[df['is_non_working'] == 1] = 3

    # 1 - пред_выходной (рабочий день перед не_рабочим)
    pre_non_working_mask = (df['is_non_working'] == 0) & (df['is_pre_non_working'] == 1)
    day_type[pre_non_working_mask] = 1

    # 2 - после_выходного (рабочий день после не_рабочего)
    # Применяем только для обычных дней (которые еще не классифицированы как пред_выходной)
    post_non_working_mask = (day_type == 0) & (df['is_after_non_working'] == 1)
    day_type[post_non_working_mask] = 2

    # Добавляем признак
    df['day_type'] = day_type

    # Преобразуем в категории с понятными названиями
    day_type_map = {
        0: 'workday',  # обычный рабочий день
        1: 'pre_holiday',  # день перед выходным
        2: 'post_holiday',  # день после выходного
        3: 'holiday'  # нерабочий день (выходной/праздник)
    }

    df['day_type'] = df['day_type'].map(day_type_map)
    df['day_type'] = pd.Categorical(
        df['day_type'],
        categories=['workday', 'pre_holiday', 'post_holiday', 'holiday'],
        ordered=True
    )

    return df


def generate_features(df, channel_stats=None, channel_daytype_stats=None, fit=False):
    df = df.copy()

    # Убедимся, что DATE — datetime
    if not pd.api.types.is_datetime64_any_dtype(df['DATE']):
        df['DATE'] = pd.to_datetime(df['DATE'])

    # === НОВЫЙ ПРИЗНАК: дистанция до ближайшего праздника ===
    df['days_to_nearest_holiday'] = compute_days_to_nearest_holiday(df['DATE'],
                                                                    RU_HOLIDAY_DATES)

    # === Остальные признаки (как раньше) ===
    df = add_russian_holiday_features(df)  # уже включает is_holiday и т.д.

    df['day_of_week'] = df['DATE'].dt.dayofweek
    df['month'] = df['DATE'].dt.month
    df['day_of_year'] = df['DATE'].dt.dayofyear

    # 3. Статистика по каналам
    if fit:
        # Обычная группировка по каналу
        agg_views = df.groupby('CHANNEL_NAME')['VIEWS'].agg(
            ['mean', 'median', 'std', 'count', 'skew']).fillna(0)
        agg_cpm = df.groupby('CHANNEL_NAME')['CPM'].agg(
            ['mean', 'median', 'std', 'skew']).fillna(0)

        # Группировка по каналу и типу дня
        agg_views_day_type = df.groupby(['CHANNEL_NAME', 'day_type'])['VIEWS'].agg(
            ['mean', 'median', 'std', 'count', 'skew'])
        agg_cpm_day_type = df.groupby(['CHANNEL_NAME', 'day_type'])['CPM'].agg(
            ['mean', 'median', 'std', 'skew'])

        # Заполняем пропуски значениями из обычной группировки
        # Создаем словари для быстрого доступа
        views_dict = agg_views.to_dict('index')
        cpm_dict = agg_cpm.to_dict('index')

        # Заполняем пропуски в day_type статистиках
        for (channel, day_type), row in agg_views_day_type.iterrows():
            for col in agg_views_day_type.columns:
                if pd.isna(row[col]) and channel in views_dict:
                    agg_views_day_type.at[(channel, day_type), col] = views_dict[channel].get(
                        col, 0)

        for (channel, day_type), row in agg_cpm_day_type.iterrows():
            for col in agg_cpm_day_type.columns:
                if pd.isna(row[col]) and channel in cpm_dict:
                    agg_cpm_day_type.at[(channel, day_type), col] = cpm_dict[channel].get(
                        col, 0)

        # Заполняем оставшиеся пропуски нулями
        agg_views_day_type = agg_views_day_type.fillna(0)
        agg_cpm_day_type = agg_cpm_day_type.fillna(0)

        # Переименовываем колонки
        agg_views.columns = [f'channel_views_{col}' for col in agg_views.columns]
        agg_cpm.columns = [f'channel_cpm_{col}' for col in agg_cpm.columns]
        agg_views_day_type.columns = [f'channel_daytype_views_{col}' for col in
                                      agg_views_day_type.columns]
        agg_cpm_day_type.columns = [f'channel_daytype_cpm_{col}' for col in
                                    agg_cpm_day_type.columns]

        # Собираем все статистики
        channel_stats_df = agg_views.join(agg_cpm, how='outer').fillna(0)
        channel_daytype_stats_df = agg_views_day_type.join(agg_cpm_day_type,
                                                           how='outer').fillna(0)

        # Преобразуем в словари для быстрого доступа
        channel_stats = channel_stats_df.to_dict('index')
        channel_daytype_stats = channel_daytype_stats_df.to_dict('index')

    # Списки колонок
    regular_stats = [
        'ch_views_mean',
        'ch_views_median',
        'ch_views_std',
        'ch_views_count',
        'ch_cpm_mean',
        'ch_cpm_std',
    ]

    daytype_stats = [
        'ch_dt_views_mean',
        'ch_dt_views_median',
        'ch_dt_views_std',
        'ch_dt_views_count',
        # 'ch_dt_cpm_mean',
        # 'ch_dt_cpm_std',
    ]

    # Инициализация колонок
    for col in regular_stats + daytype_stats:
        df[col] = 0.0

    if not fit or fit:
        def fill_stats(row):
            channel = row['CHANNEL_NAME']
            day_type_val = row['day_type']
            key = (channel, day_type_val)

            # Заполняем регулярные статистики
            if channel in channel_stats:
                for stat in regular_stats:
                    row[stat] = channel_stats[channel].get(stat, 0.0)

            # Заполняем daytype статистики
            if key in channel_daytype_stats:
                for stat in daytype_stats:
                    row[stat] = channel_daytype_stats[key].get(stat, 0.0)
            elif channel in channel_stats:
                # Маппинг при отсутствии daytype статистики
                mapping = {
                    'ch_dt_views_mean': 'ch_views_mean',
                    'ch_dt_views_median': 'ch_views_median',
                    'ch_dt_views_std': 'ch_views_std',
                    'ch_dt_views_count': 'ch_views_count',
                    'ch_dt_cpm_mean': 'ch_cpm_mean',
                    'ch_dt_cpm_std': 'ch_cpm_std',
                }
                for dt_stat, reg_stat in mapping.items():
                    row[dt_stat] = channel_stats[channel].get(reg_stat, 0.0)

            return row

        df = df.apply(fill_stats, axis=1)

    # Финальный список признаков
    feature_cols = [
        'CPM',
        'CHANNEL_NAME',
        'day_of_week',
        'month',
        'day_of_year',
        'is_holiday',
        'is_pre_holiday',
        'is_post_holiday',
        'days_to_nearest_holiday',
        'day_type',
    ]
    # feature_cols.extend(regular_stats)
    feature_cols.extend(daytype_stats)

    df_features = df[feature_cols]
    df_features.to_excel(f'df_features_fit-{fit}.xlsx')
    if fit:
        return df_features, channel_stats, channel_daytype_stats
    else:
        return df_features


def read_data():
    dtrain = pd.read_csv('../input/AllData.csv')
    dtrain.columns = ['AD_ID', 'CPM', 'VIEWS', 'CLICKS', 'ACTIONS', 'CHANNEL_NAME', 'DATE']
    dtrain = dtrain.sort_values(['CHANNEL_NAME', 'DATE']).reset_index(drop=True)

    # тестовые данные
    dtest = pd.read_csv('../input/TestDataset.csv')
    dtest = dtest.sort_values(['CHANNEL_NAME', 'DATE']).reset_index(drop=True)

    # Убедимся, что DATE в dtest — datetime
    dtrain['DATE'] = pd.to_datetime(dtrain['DATE'])
    dtest['DATE'] = pd.to_datetime(dtest['DATE'])
    return dtrain, dtest


# # 1. Сформируем список всех российских праздников на период [2023, 2028]
# # (расширьте диапазон, если ваши данные выходят за эти рамки)
# years = range(2023, 2026)
# ru_holidays_obj = holidays.RU(years=years)
# holiday_dates = pd.to_datetime(sorted(ru_holidays_obj.keys()))

# Создаём объект с праздниками России
ru_holidays = holidays.RU()
# Глобальный список праздников (вычисляется один раз)
YEARS_RANGE = range(2023, 2026)  # подстройте под ваши данные!
RU_HOLIDAY_DATES = pd.to_datetime(sorted(holidays.RU(years=YEARS_RANGE).keys()))
#

if __name__ == '__main__':
    pass
