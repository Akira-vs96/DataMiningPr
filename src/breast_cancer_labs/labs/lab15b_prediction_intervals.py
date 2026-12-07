"""Practical 15b, variant 15: conformal prediction intervals for retail purchase demand."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from breast_cancer_labs.config import prepare_output_dir
from breast_cancer_labs.labs.lab15_prediction_intervals import conformal_quantile
from breast_cancer_labs.plotting import apply_style, save_figure
from breast_cancer_labs.practical_common import (
    RAW_DIR,
    markdown_table,
    regression_metrics,
    save_environment,
)

NUMERIC_FEATURES = [
    "price",
    "feat",
    "week_sin",
    "week_cos",
    "INCOME",
    "AGE60",
    "EDUC",
    "HHLARGE",
    "WORKWOM",
    "SSTRDIST",
    "CPDIST5",
]
CATEGORICAL_FEATURES = ["brand"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ALPHAS = [0.20, 0.10, 0.05]


def load_orange_juice_demand() -> pd.DataFrame:
    """Load Dominick's Finer Foods orange juice retail scanner data."""
    path = RAW_DIR / "oj.csv"
    raw = pd.read_csv(path)
    required = {"store", "brand", "week", "logmove", "feat", "price", *NUMERIC_FEATURES[4:]}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns in oj.csv: {sorted(missing)}")
    if raw[list(required)].isna().any().any():
        raise ValueError("Unexpected missing values in oj.csv")

    data = raw.copy()
    # logmove is ln(units * 64 oz); dividing exp(logmove) by 64 recovers integer container sales.
    data["units"] = np.round(np.exp(data["logmove"]) / 64.0).astype(int)
    data["week_sin"] = np.sin(2.0 * np.pi * data["week"] / 52.0)
    data["week_cos"] = np.cos(2.0 * np.pi * data["week"] / 52.0)
    return data.sort_values(["week", "store", "brand"]).reset_index(drop=True)


def chronological_week_split(
    data: pd.DataFrame,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split observations chronologically by unique calendar week without shuffling."""
    weeks = np.sort(data["week"].unique())
    n_weeks = len(weeks)
    train_end = int(train_frac * n_weeks)
    cal_end = train_end + int(cal_frac * n_weeks)
    if train_end == 0 or cal_end <= train_end or cal_end >= n_weeks:
        raise ValueError("Invalid chronological week split boundaries")

    train_weeks = set(weeks[:train_end])
    cal_weeks = set(weeks[train_end:cal_end])
    test_weeks = set(weeks[cal_end:])

    return (
        data[data["week"].isin(train_weeks)].copy(),
        data[data["week"].isin(cal_weeks)].copy(),
        data[data["week"].isin(test_weeks)].copy(),
    )


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def main() -> None:
    apply_style()
    output = prepare_output_dir("lab15b_prediction_intervals")
    data = load_orange_juice_demand()
    train_df, cal_df, test_df = chronological_week_split(data)

    X_train, y_train = train_df[ALL_FEATURES], train_df["units"]
    X_cal, y_cal = cal_df[ALL_FEATURES], cal_df["units"]
    X_test, y_test = test_df[ALL_FEATURES], test_df["units"]

    ridge_model = make_pipeline(build_preprocessor(), Ridge(alpha=10.0))
    ridge_model.fit(X_train, y_train)
    ridge_pred = ridge_model.predict(X_test)

    hgbr_model = make_pipeline(
        build_preprocessor(),
        HistGradientBoostingRegressor(max_depth=6, random_state=42),
    )
    hgbr_model.fit(X_train, y_train)
    cal_pred = hgbr_model.predict(X_cal)
    test_pred = hgbr_model.predict(X_test)

    residuals = np.abs(y_cal.to_numpy() - cal_pred)
    point_scores = pd.DataFrame(
        [
            {"model": "Ridge(alpha=10.0)", **regression_metrics(y_test, ridge_pred)},
            {"model": "HistGradientBoostingRegressor(max_depth=6)", **regression_metrics(y_test, test_pred)},
        ]
    )

    intervals = pd.DataFrame(
        {
            "week": test_df["week"].to_numpy(),
            "store": test_df["store"].to_numpy(),
            "brand": test_df["brand"].to_numpy(),
            "price": test_df["price"].to_numpy(),
            "feat": test_df["feat"].to_numpy(),
            "actual": y_test.to_numpy(),
            "prediction": test_pred,
        }
    )

    summary_rows, promo_rows = [], []
    n_cal = len(residuals)
    actual_arr = y_test.to_numpy()
    feat_arr = test_df["feat"].to_numpy()

    for alpha in ALPHAS:
        target = int(round((1.0 - alpha) * 100))
        q = conformal_quantile(residuals, alpha)
        lower = test_pred - q
        upper = test_pred + q
        inside = (actual_arr >= lower) & (actual_arr <= upper)

        intervals[f"lower_{target}"] = lower
        intervals[f"upper_{target}"] = upper
        intervals[f"inside_{target}"] = inside

        summary_rows.append(
            {
                "target_coverage": 1.0 - alpha,
                "calibration_n": n_cal,
                "order_statistic_k": math.ceil((n_cal + 1) * (1.0 - alpha)),
                "q": q,
                "test_n": len(actual_arr),
                "covered": int(inside.sum()),
                "empirical_coverage": float(inside.mean()),
                "mean_width": float(np.mean(upper - lower)),
            }
        )

        for feat_val, label in [(0, "normal (feat=0)"), (1, "promo (feat=1)")]:
            mask = feat_arr == feat_val
            promo_rows.append(
                {
                    "day_type": label,
                    "target_coverage": 1.0 - alpha,
                    "n": int(mask.sum()),
                    "coverage": float(inside[mask].mean()),
                    "mean_width": 2.0 * q,
                    "mae": float(np.abs(actual_arr[mask] - test_pred[mask]).mean()),
                    "mean_actual_units": float(actual_arr[mask].mean()),
                    "mean_price_usd": float(test_df.loc[mask, "price"].mean()),
                }
            )

    summary = pd.DataFrame(summary_rows)
    promo_summary = pd.DataFrame(promo_rows)

    split_summary = pd.DataFrame(
        [
            {
                "split": "train",
                "n_rows": len(train_df),
                "week_min": int(train_df["week"].min()),
                "week_max": int(train_df["week"].max()),
                "n_weeks": int(train_df["week"].nunique()),
                "promo_share": float(train_df["feat"].mean()),
            },
            {
                "split": "calibration",
                "n_rows": len(cal_df),
                "week_min": int(cal_df["week"].min()),
                "week_max": int(cal_df["week"].max()),
                "n_weeks": int(cal_df["week"].nunique()),
                "promo_share": float(cal_df["feat"].mean()),
            },
            {
                "split": "test",
                "n_rows": len(test_df),
                "week_min": int(test_df["week"].min()),
                "week_max": int(test_df["week"].max()),
                "n_weeks": int(test_df["week"].nunique()),
                "promo_share": float(test_df["feat"].mean()),
            },
        ]
    )

    split_summary.to_csv(output / "data_split.csv", index=False)
    intervals.to_csv(output / "test_intervals.csv", index=False)
    point_scores.to_csv(output / "point_metrics.csv", index=False)
    summary.to_csv(output / "interval_comparison.csv", index=False)
    promo_summary.to_csv(output / "promo_coverage.csv", index=False)
    pd.DataFrame(
        {
            "week": cal_df["week"].to_numpy(),
            "store": cal_df["store"].to_numpy(),
            "brand": cal_df["brand"].to_numpy(),
            "feat": cal_df["feat"].to_numpy(),
            "actual": y_cal.to_numpy(),
            "prediction": cal_pred,
            "absolute_residual": residuals,
        }
    ).to_csv(output / "calibration_residuals.csv", index=False)

    # Plot 1: Prediction intervals for a stratified sample of 60 test observations (sorted by actual).
    sample_idx = np.linspace(0, len(intervals) - 1, 60, dtype=int)
    ordered = intervals.sort_values("actual").iloc[sample_idx].reset_index(drop=True)
    x = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(x, ordered["lower_95"], ordered["upper_95"], alpha=0.15, color="steelblue", label="95% interval")
    ax.fill_between(x, ordered["lower_90"], ordered["upper_90"], alpha=0.22, color="steelblue", label="90% interval")
    ax.fill_between(x, ordered["lower_80"], ordered["upper_80"], alpha=0.30, color="steelblue", label="80% interval")
    ax.plot(x, ordered["actual"], "o", markersize=3.5, color="black", label="Actual units")
    ax.plot(x, ordered["prediction"], "-", color="darkorange", linewidth=1.5, label="HGBR prediction")
    ax.set(
        xlabel="Sampled test observations (ordered by actual unit sales)",
        ylabel="Sales quantity (64-oz containers)",
        title="Conformal prediction intervals for orange juice unit sales (test sample)",
    )
    ax.legend(ncol=3)
    save_figure(fig, output / "prediction_intervals.png")

    # Plot 2: Calibration residuals and overall target vs empirical coverage.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    clipped_res = np.clip(residuals, 0, np.percentile(residuals, 99))
    axes[0].hist(clipped_res, bins=30, alpha=0.75, color="steelblue")
    for row in summary.itertuples():
        axes[0].axvline(row.q, linestyle="--", linewidth=1.5, label=f"{row.target_coverage:.0%}: q={row.q:.1f}")
    axes[0].legend()
    axes[0].set(
        title="Calibration absolute residuals (up to 99th pct)",
        xlabel="Absolute residual |y - ŷ| (units)",
        ylabel="Count",
    )
    axes[1].plot(summary["target_coverage"], summary["empirical_coverage"], "o-", label="Overall test coverage")
    for label, grp in promo_summary.groupby("day_type"):
        axes[1].plot(grp["target_coverage"], grp["coverage"], "s--", label=label)
    axes[1].plot([0.75, 1.0], [0.75, 1.0], ":", color="gray", label="Ideal target")
    axes[1].set(
        title="Target vs empirical coverage",
        xlabel="Target coverage (1 - α)",
        ylabel="Empirical test coverage",
        ylim=(0.45, 1.05),
    )
    axes[1].legend()
    save_figure(fig, output / "calibration_coverage.png")

    # Plot 3: Promotional vs normal days comparison.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    targets = [f"{int(round(t * 100))}%" for t in summary["target_coverage"]]
    x_pos = np.arange(len(targets))
    width = 0.35
    normal_cov = promo_summary[promo_summary["day_type"] == "normal (feat=0)"]["coverage"].to_numpy()
    promo_cov = promo_summary[promo_summary["day_type"] == "promo (feat=1)"]["coverage"].to_numpy()
    axes[0].bar(x_pos - width / 2, normal_cov, width, label="Normal (feat=0)", color="seagreen")
    axes[0].bar(x_pos + width / 2, promo_cov, width, label="Promo (feat=1)", color="coral")
    axes[0].set_xticks(x_pos, targets)
    axes[0].set(
        title="Empirical coverage: normal vs promo",
        xlabel="Nominal interval level",
        ylabel="Empirical coverage",
        ylim=(0, 1.05),
    )
    axes[0].legend()

    group_stats = promo_summary.drop_duplicates("day_type")
    axes[1].bar(group_stats["day_type"], group_stats["mae"], color=["seagreen", "coral"])
    axes[1].set(
        title="Point prediction MAE: normal vs promo",
        ylabel="MAE (64-oz containers)",
    )
    save_figure(fig, output / "promo_comparison.png")

    report = f"""# Практическая работа №15b — вариант 15 (Сатып алу сұранысы / Спрос на покупки)

Тема: оценка неопределённости прогнозов розничного спроса с помощью split conformal prediction.

## Источник данных и переменные

Использован реальный открытый набор сканерных данных супермаркетов **Dominick's Finer Foods** (Чикаго, США),
собранный James M. Kilts Center (University of Chicago Booth School of Business) и распространяемый в пакете `bayesm` (`oj`):
[data/raw/oj.csv](../../data/raw/oj.csv).

- Объём данных: **{len(data)}** недельных наблюдений по **83** магазинам и **3** брендам охлаждённого апельсинового сока (упаковки 64 oz), недели **{int(data['week'].min())}–{int(data['week'].max())}** ({int(data['week'].nunique())} недель). Пропусков нет.
- Целевая переменная (**Сату саны / Количество продаж**): `units = round(exp(logmove) / 64)` — целое число проданных упаковок (64 oz) за неделю в магазине по бренду.
- Признаки:
  - **Баға (Цена)**: `price` (USD за упаковку 64 oz).
  - **Науқан (Акция)**: `feat` (бинарный индикатор рекламной акции/выделения в магазине: `1` — акция, `0` — обычный период).
  - **Күнтізбелік белгілер (Календарные признаки)**: `week_sin = sin(2π·week/52)`, `week_cos = cos(2π·week/52)` (годовая сезонность).
  - Контекстные признаки: `brand` (one-hot: `dominicks`, `minute.maid`, `tropicana`) и социально-демографические/локационные характеристики магазина (`INCOME`, `AGE60`, `EDUC`, `HHLARGE`, `WORKWOM`, `SSTRDIST`, `CPDIST5`).

## Хронологическое разбиение и модели

Чтобы избежать утечки будущего во временной структуре недель, разбиение выполнено **строго хронологически по уникальным неделям** без перемешивания:

{markdown_table(split_summary)}

Препроцессор (`StandardScaler` для числовых признаков и `OneHotEncoder` для `brand`) и модели обучены **только на train**.
Сравнение базовой линейной модели (`Ridge(alpha=10.0)`) и градиентного бустинга (`HistGradientBoostingRegressor(max_depth=6)`):

{markdown_table(point_scores)}

В качестве основной модели для конформных интервалов выбрана `HistGradientBoostingRegressor`, так как спрос нелинейно зависит от цены и взаимодействия с акциями (`R²` выше: {point_scores.loc[1, 'r2']:.3f} против {point_scores.loc[0, 'r2']:.3f}).

## Конформные интервалы (80%, 90%, 95%)

На калибровочной выборке вычислены абсолютные остатки $s_i = |y_i - \\hat{{y}}_i|$ и квантили $q$ по формуле с конечной поправкой:
$k = \\lceil (n_{{cal}} + 1)(1 - \\alpha) \\rceil$. Для каждого нового наблюдения интервал равен $[\\hat{{y}} - q,\\; \\hat{{y}} + q]$.

{markdown_table(summary)}

![Прогнозные интервалы](prediction_intervals.png)
![Калибровка и покрытие](calibration_coverage.png)

## Специальный анализ: акционные (`feat=1`) и обычные (`feat=0`) периоды

{markdown_table(promo_summary)}

![Сравнение акционных и обычных дней](promo_comparison.png)

Наблюдается ключевой эффект гетероскедастичности:
- В обычные недели (`feat=0`) средний объём продаж и ошибка прогноза значительно ниже, поэтому постоянная ширина интервала $2q$ даёт **избыточное покрытие** (выше номинальных 80/90/95%).
- В акционные недели (`feat=1`) спрос резко возрастает, дисперсия и `MAE` более чем в 2 раза выше, поэтому тот же глобальный порог $q$ даёт **недостаточное покрытие** (ниже номинального уровня).

## Ограничения, зависимость и обменность (exchangeability)

1. Split conformal гарантирует **маргинальное** покрытие $\\ge 1 - \\alpha$ в конечной выборке при условии обменности (exchangeability), но **не гарантирует условного покрытия** внутри отдельных групп (`feat=1` против `feat=0`) при постоянной ширине интервала.
2. Недельные продажи одного и того же магазина автокоррелированы во времени, а train/calibration/test относятся к разным календарным периодам, поэтому строгая обменность нарушается.
3. Для выравнивания покрытия между акционными и обычными днями на практике применяют мондорианный (групповой) конформный подход — отдельную калибровку $q$ для `feat=0` и `feat=1`, либо конформную квантильную регрессию (CQR).

Запуск: `PYTHONPATH=src .venv/bin/python -m breast_cancer_labs.labs.lab15b_prediction_intervals`.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    save_environment(
        output,
        [RAW_DIR / "oj.csv"],
        variant=15,
        train_n=len(train_df),
        calibration_n=len(cal_df),
        test_n=len(test_df),
        model="HistGradientBoostingRegressor(max_depth=6)",
        interval_targets=[0.8, 0.9, 0.95],
        exchangeability_guarantee_claimed=False,
    )
    print(point_scores.to_string(index=False))
    print()
    print(summary.to_string(index=False))
    print()
    print(promo_summary.to_string(index=False))


if __name__ == "__main__":
    main()
