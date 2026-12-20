"""Веб-интерфейс. Запуск: streamlit run app.py"""
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="Прогноз нагрузки Service-desk", layout="wide")
st.title("Прогноз нагрузки Service-desk")

DATA = Path(__file__).parent / "data"
UPLOAD = "Загрузить другой файл"


@st.cache_data(show_spinner="Читаю данные...")
def read_file(path, modified):  # modified сбрасывает кэш, если файл заменили
    return core.read_table(path, Path(path).name)


read_upload = st.cache_data(core.read_table, show_spinner="Читаю данные...")
run_backtest = st.cache_data(core.backtest, show_spinner="Сравниваю модели, это может занять минуту...")

# ---------- Загрузка ----------
st.sidebar.header("Данные")
# Берутся все таблицы из папки data. Таблица с колонками country и date считается календарём праздников.
tables, cal = {}, None
for path in sorted(DATA.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
    if path.suffix.lower() not in (".csv", ".xlsx") or path.name.startswith("~$"):
        continue
    try:
        table_data = read_file(str(path), path.stat().st_mtime)
        if {"country", "date"} <= set(table_data.columns):
            cal = core.load_holidays(table_data)
        else:
            tables[path.name] = table_data
    except Exception as e:
        st.sidebar.warning(f"Файл {path.name} не прочитан: {e}")

source = st.sidebar.selectbox("Источник", [*tables, UPLOAD]) if tables else UPLOAD

if source == UPLOAD:
    file = st.sidebar.file_uploader("Файл с тикетами", type=["csv", "xlsx"])
    if file is None:
        st.info("Загрузите слева CSV или Excel с заявками (или положите файл в папку data и "
                "обновите страницу). Названия колонок могут быть любыми. Обязательна только "
                "колонка с датой создания заявки.")
        st.stop()
    source = file.name
    try:
        raw = read_upload(file.getvalue(), file.name)
    except Exception as e:
        st.error(f"Не удалось прочитать файл: {e}")
        st.stop()
else:
    raw = tables[source]

# набор Mendeley: для него сохраняются прежние настройки эксперимента
mendeley = {"issue_created", "issue_type", "issue_priority"} <= set(raw.columns)

guessed = core.guess_mapping(raw)
labels = {"created_at": "Дата создания *", "ticket_id": "Номер тикета", "category": "Категория",
          "priority": "Приоритет", "handling_minutes": "Время работы, мин"}
options = [None] + list(raw.columns)
mapping = {}
with st.sidebar.expander("Колонки файла", expanded=guessed["created_at"] is None):
    st.caption("Определены автоматически. Если что-то не так, поправьте.")
    for key, label in labels.items():
        mapping[key] = st.selectbox(label, options, index=options.index(guessed[key]),
                                    format_func=lambda x: "- нет -" if x is None else str(x),
                                    key=f"{source}:{key}")
if not mapping["created_at"]:
    st.warning("Выберите слева колонку с датой создания заявки.")
    st.stop()

if cal is None:
    holidays = st.sidebar.file_uploader("Праздники CSV (колонки country, date), необязательно", type=["csv"])
    if holidays is not None:
        cal = core.load_holidays(pd.read_csv(holidays))

if mendeley:
    st.info("Настоящие обезличенные заявки службы поддержки международной софтверной компании. "
            "Abdellatif M. Help Desk Tickets, version 3, Mendeley Data, CC BY 4.0.")
else:
    st.caption(f"Файл: {source}")

df, report = core.clean(raw, mapping)
if df.empty:
    st.error("Не найдено ни одной корректной даты. Проверьте выбранную колонку.")
    st.stop()

kinds = sorted(df["category"].unique())
if len(kinds) > 1:
    chosen_kinds = st.sidebar.multiselect("Категории (типы) обращений", kinds,
                                          default=["Ticket"] if mendeley and "Ticket" in kinds else kinds,
                                          key=f"{source}:{mapping['category']}:kinds")
    df = df[df["category"].isin(chosen_kinds)]
    if df.empty:
        st.warning("Выберите хотя бы одну категорию.")
        st.stop()

first, last = df["created_at"].min().date(), df["created_at"].max().date()
if mendeley:
    start = min(max(first, pd.Timestamp("2016-01-01").date()), last)
else:
    start = core.dense_start(df["created_at"])
period = st.sidebar.date_input("Период анализа", (start, last), min_value=first, max_value=last,
                               key=f"{source}:{mapping['created_at']}:{start}:{last}")
if start > first:
    st.sidebar.caption(f"Данные есть с {first:%d.%m.%Y}. Начало периода можно изменить.")
if len(period) != 2:
    st.stop()
df = df[df["created_at"].dt.date.between(*period)]
if df.empty:
    st.warning("За выбранный период тикетов нет.")
    st.stop()
y = core.daily_series(df)
if st.sidebar.checkbox("Не учитывать последний неполный день", mendeley, key=f"{source}:lastday") and len(y) > 1:
    y = y.iloc[:-1]
remove_outliers = st.sidebar.checkbox("Сглаживать аномальные пики при обучении", True)

gaps = core.low_periods(y)
if gaps:
    spans = "; ".join(f"{a:%d.%m.%Y} - {b:%d.%m.%Y}" for a, b in gaps[:5])
    st.warning(f"Заявок необычно мало: {spans}. Если это пропуск в выгрузке, а не настоящий спад, "
               "выберите слева период без него.")

tab_data, tab_an, tab_cmp, tab_fc = st.tabs(
    ["1. Данные", "2. Анализ", "3. Сравнение моделей", "4. Прогноз и операторы"])

# ---------- 1. Данные ----------
with tab_data:
    for col, (name, value) in zip(st.columns(4), report.items()):
        col.metric(name, f"{value:,}".replace(",", " "))
    st.dataframe(df.head(200), hide_index=True)
    st.caption("Показаны первые 200 строк после очистки и фильтров. Даты с часовым поясом переведены в UTC, остальные показаны как в файле.")

# ---------- 2. Анализ ----------
with tab_an:
    mask, _ = core.outlier_mask(y)
    fig = go.Figure(go.Scatter(x=y.index, y=y, name="Обращения"))
    fig.add_scatter(x=y.index[mask], y=y[mask], mode="markers", name="Аномалии",
                    marker=dict(color="red", size=8))
    fig.update_layout(title="Обращения по дням")
    st.plotly_chart(fig)
    left, right = st.columns(2)
    names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    week = y.groupby(y.index.weekday).mean()
    left.plotly_chart(px.bar(x=[names[i] for i in week.index], y=week.values,
                             title="Среднее по дням недели", labels={"x": "", "y": "Тикетов"}))
    hours = df["created_at"].dt.hour.value_counts().sort_index() / len(y)
    right.plotly_chart(px.bar(x=hours.index, y=hours.values, title="Среднее по часам",
                              labels={"x": "Час", "y": "Тикетов"}))
    month = y.resample("MS").mean()
    left.plotly_chart(px.bar(x=month.index, y=month.values, title="Среднее в день по месяцам",
                             labels={"x": "", "y": "Тикетов"}))
    cat = df["category"].value_counts().head(10)
    right.plotly_chart(px.bar(x=cat.values, y=cat.index, orientation="h", title="Категории",
                              labels={"x": "Тикетов", "y": ""}))
    prio = df["priority"].value_counts()
    left.plotly_chart(px.pie(names=prio.index, values=prio.values, title="Приоритеты"))

if len(y) < core.MIN_DAYS + 7:
    for tab in (tab_cmp, tab_fc):
        tab.warning(f"Для прогноза нужно минимум {core.MIN_DAYS + 7} дней данных, сейчас {len(y)}.")
    st.stop()

# ---------- 3. Сравнение ----------
with tab_cmp:
    st.write("Каждая модель обучается на прошлом и прогнозирует следующий отрезок, "
             "который она не видела (back-testing). Чем меньше ошибка, тем лучше.")
    c1, c2 = st.columns(2)
    horizon = c1.selectbox("Горизонт проверки, дней", [7, 14, 28], index=1)
    folds = c2.slider("Количество проверок", 1, 24, 12)
    chosen = st.multiselect("Модели", core.model_names(cal), default=core.model_names(cal))
    table = None
    if chosen:
        try:
            table, details, used = run_backtest(y, chosen, horizon, folds, remove_outliers, cal)
        except ValueError as e:
            st.warning(str(e))
    if table is not None:
        st.dataframe(table.round(2), hide_index=True)
        st.success(f"Наименьшая средняя ошибка (MAE): {table.iloc[0]['Модель']}. "
                   f"Проверок выполнено: {used}.")
        model = st.selectbox("Показать на графике", table["Модель"])
        d = details[details["model"] == model]
        fig = go.Figure()
        fig.add_scatter(x=d["date"], y=d["actual"], name="Факт")
        fig.add_scatter(x=d["date"], y=d["forecast"], name="Прогноз")
        st.plotly_chart(fig)

# ---------- 4. Прогноз и операторы ----------
with tab_fc:
    order = list(table["Модель"]) if table is not None else core.model_names(cal)
    c1, c2 = st.columns(2)
    model = c1.selectbox("Модель прогноза (первой стоит лучшая)", order)
    h = c2.slider("Прогноз на дней вперёд", 7, 28, 14)
    pred = core.forecast(model, y, h, remove_outliers, cal)

    fig = go.Figure()
    fig.add_scatter(x=y.index[-90:], y=y.iloc[-90:], name="Факт")
    fig.add_scatter(x=pred.index, y=pred, name="Прогноз", line=dict(dash="dash"))
    st.plotly_chart(fig)

    st.subheader("Сколько нужно операторов")
    default_t = 25.0
    if "handling_minutes" in df and df["handling_minutes"].notna().any():
        default_t = round(float(df["handling_minutes"].mean()), 1)
    if not ("handling_minutes" in df and df["handling_minutes"].notna().any()):
        st.caption("В наборе нет времени работы оператора над заявкой, поэтому оно задано "
                   "допущением. Укажите значение своей службы.")
    c = st.columns(4)
    t = c[0].number_input("Время работы над тикетом, мин", 1.0, 480.0,
                          min(max(default_t, 1.0), 480.0))
    shift = c[1].number_input("Длительность смены, ч", 1.0, 24.0, 8.0)
    util = c[2].slider("Целевая загрузка, %", 50, 95, 80) / 100
    shrink = c[3].slider("Отпуска, больничные, обучение, %", 0, 40, 15) / 100
    plan = core.staffing(pred, t, shift, util, shrink)
    st.dataframe(plan, hide_index=True)
    st.caption("N = V × t / (H × U × (1 - S)), округление вверх. Это число операторов на день "
               "в целом; распределение по часам и сменам в этой версии не учитывается.")

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        plan.to_excel(writer, sheet_name="План", index=False)
        if table is not None:
            table.round(2).to_excel(writer, sheet_name="Точность моделей", index=False)
        pd.DataFrame({"Параметр": ["Источник", "Модель", "Время на тикет, мин", "Смена, ч",
                                   "Загрузка", "Доля отсутствий"],
                      "Значение": [source, model, t, shift, util, shrink]}
                     ).to_excel(writer, sheet_name="Параметры", index=False)
    st.download_button("Скачать отчёт (Excel)", buf.getvalue(), "plan_servicedesk.xlsx")
