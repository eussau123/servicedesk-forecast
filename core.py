"""Расчётная часть: данные, модели прогноза, оценка точности, расчёт операторов."""
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ---------- 1. Данные ----------
# Типичные названия колонок (сравниваются без пробелов, знаков и учёта регистра), по убыванию приоритета.
COLUMN_NAMES = {
    "created_at": ["createdat", "openedat", "openeddate", "issuecreated", "createddate", "creationdate",
                   "datecreated", "incidentcreateddate", "createtime", "created", "opened",
                   "датасоздания", "датаивремясоздания", "датаоткрытия", "датарегистрации",
                   "создан", "создано", "дата"],
    "ticket_id": ["ticketid", "ticketnumber", "incidentnumber", "incidentid", "number", "id",
                  "номертикета", "номерзаявки", "номеробращения", "номер"],
    "category": ["category", "issuetype", "incidenttype", "tickettype", "type", "queue",
                 "категория", "типзаявки", "тип"],
    "priority": ["priority", "issuepriority", "приоритет"],
    "handling_minutes": ["handlingminutes", "времяработымин", "времяработыминуты"],
}


def read_table(source, name):
    """Читает CSV (UTF-8 или Windows-1251, любой разделитель) или Excel. source: путь или байты."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if name.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(data))
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1251")
    header = text.split("\n", 1)[0]
    sep = max(",;\t|", key=header.count)
    return pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)


def guess_mapping(raw):
    """Подбирает колонки по названиям; дату, если названия незнакомы, ищет по содержимому."""
    normal = {}
    for column in raw.columns:
        normal.setdefault(re.sub(r"[\W_]+", "", str(column).lower()), column)
    mapping = {key: next((normal[n] for n in names if n in normal), None)
               for key, names in COLUMN_NAMES.items()}
    if mapping["created_at"] is None:
        for column in raw.columns:
            if pd.api.types.is_numeric_dtype(raw[column]):
                continue
            sample = raw[column].dropna().head(200)
            if len(sample) and parse_dates(sample).notna().mean() >= 0.9:
                mapping["created_at"] = column
                break
    return mapping


def dense_start(dates):
    """Начало основной части данных: отсекает редкие записи в самом начале выгрузки."""
    monthly = pd.Series(1, index=pd.DatetimeIndex(dates)).sort_index().resample("MS").sum()
    busy = monthly[monthly >= 0.5 * monthly[monthly > 0].median()]
    return max(busy.index[0], dates.min().normalize()).date()


def low_periods(y, window=14, share=0.25):
    """Длинные провалы (возможные пропуски в выгрузке): список пар (начало, конец)."""
    if len(y) < 3 * window:
        return []
    level = y.rolling(window).mean()
    low = level < share * level.median()
    spans = []
    for end in level.index[low]:
        start = end - pd.Timedelta(days=window - 1)
        if spans and start <= spans[-1][1] + pd.Timedelta(days=1):
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return [(a.date(), b.date()) for a, b in spans]


def parse_dates(s):
    """Понимает ISO (2026-03-05 14:00), 05.03.2026, 3/25/2026, «2026 Mar 05 02:00:00 PM»."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-").fillna(False).astype(bool)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if iso.any():
        # даты вида 2016-01-06 08:23:43+00:00 переводятся в UTC без отметки пояса
        parsed = pd.to_datetime(text[iso], errors="coerce", format="ISO8601", utc=True)
        out.loc[iso] = parsed.dt.tz_localize(None)
    rest = text[~iso]
    if len(rest):
        # формат выгрузок с порталов открытых данных: 2018 May 24 08:39:00 AM
        parsed = pd.to_datetime(rest, errors="coerce", format="%Y %b %d %I:%M:%S %p")
        other = parsed.isna() & rest.notna()
        if other.any():
            # порядок «месяц/день» (США) распознаётся, если где-то второе число больше 12
            second = rest[other].str.extract(r"^\d{1,2}[./-](\d{1,2})[./-]")[0].astype(float)
            parsed.loc[other] = pd.to_datetime(rest[other], errors="coerce", format="mixed",
                                               dayfirst=not (second > 12).any())
        out.loc[~iso] = parsed
    return out


def clean(raw, mapping):
    """Переименовывает колонки, убирает дубли и строки без даты. Возвращает (данные, отчёт)."""
    df = pd.DataFrame({new: raw[old] for new, old in mapping.items() if old})
    df = df.replace("?", np.nan)
    total = len(df)
    df["created_at"] = parse_dates(df["created_at"])
    bad_date = int(df["created_at"].isna().sum())
    df = df.dropna(subset=["created_at"]).sort_values("created_at")
    before = len(df)
    if "ticket_id" in df:
        df = df[~(df["ticket_id"].notna() & df.duplicated("ticket_id"))]
    else:
        df = df.drop_duplicates()
    duplicates = before - len(df)
    for col in ("category", "priority"):
        if col in df:
            df[col] = df[col].fillna("Не указано").astype(str)
        else:
            df[col] = "Не указано"
    if "handling_minutes" in df:
        df["handling_minutes"] = pd.to_numeric(df["handling_minutes"], errors="coerce")
    report = {"Строк в файле": total, "Без корректной даты": bad_date,
              "Дублей удалено": duplicates, "Тикетов для анализа": len(df)}
    return df.reset_index(drop=True), report


def daily_series(df):
    """Количество тикетов за каждый день; дни без тикетов = 0."""
    counts = df.groupby(df["created_at"].dt.normalize()).size()
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    return counts.reindex(full, fill_value=0).astype(float).rename("tickets")


def outlier_mask(y, window=9, threshold=4.0):
    """Аномалия: сильное отклонение от типичного значения того же дня недели."""
    typical = y.groupby(y.index.weekday).transform(
        lambda s: s.rolling(window, center=True, min_periods=3).median())
    resid = y - typical
    mad = 1.4826 * (resid - resid.median()).abs().median()
    return (resid.abs() > threshold * max(mad, 1.0)), typical


def smooth_outliers(y):
    mask, typical = outlier_mask(y)
    return y.where(~mask, typical).fillna(y)


# ---------- 2. Модели ----------
def naive_week(train, h):
    """Базовая модель: повторяем последнюю неделю."""
    last = train.iloc[-7:].to_numpy()
    return np.array([last[i % 7] for i in range(h)])


def holt_winters(train, h):
    fit = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=7, initialization_method="estimated").fit()
    return fit.forecast(h).to_numpy()


def sarima(train, h):
    fit = SARIMAX(train, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return fit.forecast(h).to_numpy()


def load_holidays(raw):
    """Таблица праздников: строка - дата, колонка - код страны, значение 1 или 0."""
    h = raw.assign(date=pd.to_datetime(raw["date"], errors="coerce")).dropna()
    return (pd.crosstab(h["date"], h["country"]) > 0).astype(float)


def _features(history, date, cal=None):
    """Признаки для ML: календарь и прошлые значения."""
    row = [date.weekday(), date.month, date.day,
           history[-1], history[-7], history[-14],
           np.mean(history[-7:]), np.mean(history[-28:])]
    if cal is not None:  # признаки праздников по странам на прогнозируемую дату
        row += cal.loc[date].tolist() if date in cal.index else [0.0] * cal.shape[1]
    return row


def _ml_forecast(model, train, h, cal=None):
    values, dates = list(train.to_numpy()), train.index
    X = [_features(values[:i], dates[i], cal) for i in range(28, len(values))]
    model.fit(np.array(X), np.array(values[28:]))
    out = []
    for date in pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=h):
        pred = float(model.predict(np.array([_features(values, date, cal)]))[0])
        values.append(pred)  # прогноз следующего дня опирается на предыдущие прогнозы
        out.append(pred)
    return np.array(out)


def random_forest(train, h, cal=None):
    return _ml_forecast(RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                              random_state=42, n_jobs=-1), train, h, cal)


def gradient_boosting(train, h, cal=None):
    return _ml_forecast(GradientBoostingRegressor(n_estimators=200, learning_rate=0.03,
                                                  max_depth=3, random_state=42), train, h, cal)


MODELS = {
    "Базовая (как на прошлой неделе)": naive_week,
    "Хольт-Винтерс": holt_winters,
    "SARIMA": sarima,
    "Random Forest": random_forest,
    "Gradient Boosting": gradient_boosting,
}
# модели, которые дополнительно получают календарь праздников
CALENDAR_MODELS = {
    "Random Forest + праздники": random_forest,
    "Gradient Boosting + праздники": gradient_boosting,
}
MIN_DAYS = 70


def model_names(cal=None):
    return list(MODELS) + (list(CALENDAR_MODELS) if cal is not None else [])


def forecast(name, y, h, remove_outliers=True, cal=None):
    train = smooth_outliers(y) if remove_outliers else y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in CALENDAR_MODELS:
            if cal is None:
                raise ValueError("Для этой модели нужен файл праздников.")
            pred = CALENDAR_MODELS[name](train.asfreq("D"), h, cal)
        else:
            pred = MODELS[name](train.asfreq("D"), h)
    return pd.Series(np.clip(pred, 0, None),
                     index=pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=h),
                     name="forecast")


# ---------- 3. Оценка точности ----------
def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    nz = actual > 0
    return {"MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAPE, %": np.mean(np.abs(err[nz] / actual[nz])) * 100 if nz.any() else np.nan,
            "WAPE, %": np.abs(err).sum() / actual.sum() * 100 if actual.sum() > 0 else np.nan}


def backtest(y, names, horizon=14, folds=6, remove_outliers=True, cal=None):
    """Проверка на истории: модель учится на прошлом и прогнозирует следующий отрезок."""
    folds = min(folds, (len(y) - MIN_DAYS) // horizon)
    if folds < 1:
        raise ValueError(f"Мало данных: нужно минимум {MIN_DAYS + horizon} дней.")
    rows, details = [], []
    for name in names:
        actual_all, pred_all = [], []
        for k in range(folds, 0, -1):
            cut = len(y) - k * horizon
            test = y.iloc[cut:cut + horizon]
            pred = forecast(name, y.iloc[:cut], horizon, remove_outliers, cal)
            actual_all += list(test)
            pred_all += list(pred)
            details.append(pd.DataFrame({"model": name, "date": test.index,
                                         "actual": test.to_numpy(), "forecast": pred.to_numpy()}))
        rows.append({"Модель": name, **metrics(actual_all, pred_all)})
    table = pd.DataFrame(rows).sort_values("MAE", ignore_index=True)
    return table, pd.concat(details, ignore_index=True), folds


# ---------- 4. Операторы ----------
def staffing(pred, handling_min, shift_hours, utilization, shrinkage):
    """N = V * t / (H * U * (1 - S)), округление вверх."""
    workload = pred * handling_min / 60
    need = workload / (shift_hours * utilization * (1 - shrinkage))
    return pd.DataFrame({"Дата": pred.index.date,
                         "Прогноз обращений": pred.round().astype(int).to_numpy(),
                         "Трудозатраты, ч": workload.round(1).to_numpy(),
                         "Операторов": np.ceil(need.round(6)).astype(int).to_numpy()})
