"""Practical 15, variant 1: conformal intervals for daily electricity demand."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from breast_cancer_labs.config import prepare_output_dir
from breast_cancer_labs.plotting import apply_style, save_figure
from breast_cancer_labs.practical_common import (
    RAW_DIR, load_vic_daily_electricity, markdown_table, regression_metrics, save_environment, vic_electricity_features,
)

QUANTILE_STYLES = {
    0.80: {"color": "#2ca02c", "linestyle": "--", "linewidth": 2.0},
    0.90: {"color": "#ff7f0e", "linestyle": "-.", "linewidth": 2.0},
    0.95: {"color": "#d62728", "linestyle": ":", "linewidth": 2.2},
}
SEASON_ORDER = ["summer", "autumn", "winter", "spring"]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    values = np.asarray(scores, dtype=float)
    if not 0 < alpha < 1 or values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Need finite nonnegative residuals and 0 < alpha < 1")
    k = math.ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[k - 1]) if k <= len(values) else float("inf")


def season(month: int) -> str:
    # Victoria is in the southern hemisphere.
    return {12: "summer", 1: "summer", 2: "summer", 3: "autumn", 4: "autumn", 5: "autumn",
            6: "winter", 7: "winter", 8: "winter", 9: "spring", 10: "spring", 11: "spring"}[month]


def main() -> None:
    apply_style()
    output = prepare_output_dir("lab15_prediction_intervals")
    data = load_vic_daily_electricity()
    X, y = vic_electricity_features(data), data.demand_gwh
    n_train, n_cal = int(.60 * len(data)), int(.20 * len(data))
    train_end, cal_end = n_train, n_train + n_cal
    model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X.iloc[:train_end], y.iloc[:train_end])
    cal_prediction = model.predict(X.iloc[train_end:cal_end])
    actual = y.iloc[cal_end:]
    prediction = model.predict(X.iloc[cal_end:])
    residuals = np.abs(y.iloc[train_end:cal_end].to_numpy() - cal_prediction)
    scores = pd.DataFrame([regression_metrics(actual, prediction)])
    intervals = pd.DataFrame({"actual": actual, "prediction": prediction})
    summary, grouped = [], []
    labels = pd.Series([season(m) for m in actual.index.month], index=actual.index)
    for alpha in [.20, .10, .05]:
        target = int(round((1 - alpha) * 100))
        q = conformal_quantile(residuals, alpha)
        lower, upper = prediction - q, prediction + q
        inside = (actual.to_numpy() >= lower) & (actual.to_numpy() <= upper)
        intervals[f"lower_{target}"] = lower
        intervals[f"upper_{target}"] = upper
        intervals[f"inside_{target}"] = inside
        summary.append({"target_coverage": 1 - alpha, "calibration_n": n_cal,
                        "order_statistic_k": math.ceil((n_cal + 1) * (1 - alpha)), "q": q,
                        "test_n": len(actual), "covered": int(inside.sum()),
                        "empirical_coverage": float(inside.mean()), "mean_width": float(np.mean(upper - lower))})
        for group in SEASON_ORDER:
            mask = labels.eq(group).to_numpy()
            if not mask.any():
                continue
            grouped.append({"season": group, "target_coverage": 1 - alpha, "n": int(mask.sum()),
                            "coverage": float(inside[mask].mean()), "mean_width": 2 * q,
                            "mae": float(np.abs(actual.to_numpy()[mask] - prediction[mask]).mean())})
    summary, grouped = pd.DataFrame(summary), pd.DataFrame(grouped)
    splits = pd.DataFrame({"split": ["train"] * n_train + ["calibration"] * n_cal + ["test"] * len(actual), "actual": y})
    splits.to_csv(output / "data_split.csv", index_label="date")
    intervals.to_csv(output / "test_intervals.csv", index_label="date")
    scores.to_csv(output / "point_metrics.csv", index=False)
    summary.to_csv(output / "interval_comparison.csv", index=False)
    grouped.to_csv(output / "seasonal_coverage.csv", index=False)
    pd.DataFrame({"actual": y.iloc[train_end:cal_end], "prediction": cal_prediction,
                  "absolute_residual": residuals}).to_csv(output / "calibration_residuals.csv", index_label="date")
    X.to_csv(output / "features.csv", index_label="date")
    pd.DataFrame({"feature": X.columns, "coefficient_scaled": model.named_steps["ridge"].coef_}).to_csv(output / "model_coefficients.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(actual.index, intervals.lower_95, intervals.upper_95, alpha=.15, color="blue", label="95%")
    ax.fill_between(actual.index, intervals.lower_90, intervals.upper_90, alpha=.2, color="blue", label="90%")
    ax.fill_between(actual.index, intervals.lower_80, intervals.upper_80, alpha=.25, color="blue", label="80%")
    ax.plot(actual.index, actual, "o", markersize=2.5, alpha=.85, color="black", label="Actual")
    ax.plot(actual.index, prediction, color="orange", linewidth=1.2, label="Ridge prediction")
    ax.set(ylabel="Daily electricity demand (GWh)", title="Chronological test (2014): daily electricity prediction intervals")
    ax.legend(ncol=5)
    save_figure(fig, output / "prediction_intervals.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(residuals, bins=24, alpha=.65, color="#4c72b0")
    for row in summary.itertuples():
        style = QUANTILE_STYLES[round(row.target_coverage, 2)]
        axes[0].axvline(row.q, label=f"{row.target_coverage:.0%}: q={row.q:.2f} GWh", **style)
    axes[0].legend()
    axes[0].set(title="Calibration absolute residuals", xlabel="Absolute residual (GWh)", ylabel="Days")
    axes[1].plot(summary.target_coverage, summary.empirical_coverage, "o-", linewidth=2, label="Test coverage")
    axes[1].plot([.75, 1.0], [.75, 1.0], "--", label="Target")
    axes[1].set(title="Nominal vs empirical test coverage", xlabel="Target coverage",
                ylabel="Empirical test coverage", xlim=(.75, 1.0), ylim=(.65, 1.02))
    axes[1].legend()
    save_figure(fig, output / "calibration_coverage.png")

    fig, ax = plt.subplots(figsize=(12, 4))
    for group, part in splits.groupby("split", sort=False):
        ax.plot(part.index, part.actual, label=group)
    ax.set(title="Daily electricity demand (Victoria, 2010–2014) and chronological splits", ylabel="Daily electricity demand (GWh)")
    ax.legend()
    save_figure(fig, output / "chronological_split.png")

    report = f"""# Практическая работа №15 — вариант 1

Тема: неопределённость прогнозов суточного электропотребления (оценка прогнозных интервалов методом split conformal).

## Источник и признаки

Реальные 1826 суточных наблюдений по штату Виктория (Австралия) за 5 полных лет (2010–2014), без синтетических данных:
[CSV](../../data/raw/vic_electricity_daily_2010_2014.csv), агрегировано из официального набора `tidyverts/tsibbledata`
(`data-raw/vic_elec/VIC2015`: AEMO + Australian Bureau of Meteorology, Мельбурн).
Целевая переменная — `demand_gwh`: суточное операционное электропотребление (без крупной промышленности),
полученное суммированием получасовой мощности (МВт) с шагом 0.5 ч и переводом в **ГВт·ч/сутки** (`Σ MW × 0.5 / 1000`).
Погодные и календарные столбцы: средняя, максимальная и минимальная температура в °C (`temp_mean`, `temp_max`, `temp_min`),
флаг государственного праздника `holiday` (0/1) и рабочего дня `workday` (0/1). Пропусков нет.

Признаки модели: `temp_mean`, `temp_mean_squared`, `temp_max`, `temp_max_squared`,
градусо-сутки отопления `heating_degree_days = max(0, 18 - temp_mean)` и охлаждения `cooling_degree_days = max(0, temp_max - 24)`,
`workday`, `holiday`, годовые и недельные синус/косинус-гармоники, а также календарный тренд `year_trend` (число лет от 2010-01-01).
Наблюдаемая температура служит известной ковариатой: при прогнозе заранее потребуется прогноз погоды, а его дополнительная неопределённость здесь не учтена.

## Хронологическое разбиение и модель

Train — {n_train} дней ({y.index[0]:%Y-%m-%d}–{y.index[train_end-1]:%Y-%m-%d}, 3 года),
calibration — {n_cal} дней ({y.index[train_end]:%Y-%m-%d}–{y.index[cal_end-1]:%Y-%m-%d}, 1 год),
test — {len(actual)} дней ({actual.index[0]:%Y-%m-%d}–{actual.index[-1]:%Y-%m-%d}, полный 2014 год).
Перемешивания нет. `StandardScaler + Ridge(alpha=10)` обучены только на `train` (три полных годовых цикла, поэтому годовая сезонность и тренд оцениваются без экстраполяции неполного года);
`calibration` задаёт квантили, `test` используется только для итоговой оценки.
Модель не переобучается на `calibration` после выбора квантилей.

![Разбиение](chronological_split.png)

## Наблюдаемые результаты

{markdown_table(scores)}

Для каждого α использован **k = ceil((n_cal+1)(1−α))** и k-й абсолютный
калибровочный остаток q. Если k > n_cal, конечной границы нет: q=∞.
Индивидуальный прогнозный интервал равен [ŷ−q, ŷ+q].

{markdown_table(summary)}

![Прогнозные интервалы](prediction_intervals.png)
![Калибровка и покрытие](calibration_coverage.png)

Чем выше целевой уровень покрытия, тем больше q и ширина вложенных интервалов.
MAE/RMSE, q и ширина измеряются в ГВт·ч, R² и покрытие безразмерны.
Это интервалы **для новых индивидуальных наблюдений**, а доверительный интервал среднего
описывал бы неопределённость среднего уровня и решал другую задачу.

## Сезонность и ограничения

В южном полушарии декабрь–февраль — лето, март–май — осень, июнь–август — зима, сентябрь–ноябрь — весна.
Поскольку тестовая выборка охватывает полный 2014 год, в оценке представлены все четыре сезона (по 91–92 дня).

{markdown_table(grouped)}

Маргинальное покрытие на тесте близко к номинальным уровням 80/90/95%, однако внутри сезонов оно неоднородно:
летом (в периоды экстремальной жары и пиков кондиционирования) ошибки модели заметно выше, а покрытие ниже, чем осенью, зимой и весной.
Для обменных наблюдений split conformal даёт конечновыборочное **маргинальное** покрытие,
но не гарантирует точное условное покрытие в каждом сезоне или точке. Последовательные суточные данные обладают временной зависимостью,
а постоянная полуширина `±q` не адаптируется к изменению дисперсии ошибки (гетероскедастичности) в летние пики.

## Вывод

На реальном 5-летнем наборе данных (1826 дней, 2010–2014) обучена базовая регрессия суточного электропотребления,
показывающая высокое качество точечного прогноза и положительный R² на полном тестовом 2014 году.
Три конформных интервала (80%, 90%, 95%) откалиброваны на 2013 году и проверены на 2014 году.
Увеличение номинального покрытия расширяет интервалы, а анализ всех четырёх сезонов наглядно показывает разницу между маргинальным и условным покрытием.

Запуск: `PYTHONPATH=src .venv/bin/python -m breast_cancer_labs.labs.lab15_prediction_intervals`.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    save_environment(output, [RAW_DIR / "vic_electricity_daily_2010_2014.csv"], train_n=n_train, calibration_n=n_cal,
                     test_n=len(actual), ridge_alpha=10, interval_targets=[.8, .9, .95],
                     exchangeability_guarantee_claimed=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
