"""Bike sharing demand prediction pipeline.

Trains and benchmarks regression models that forecast daily bike rental
demand from the UCI Bike Sharing dataset using seasonal, calendar, and
weather features.

Usage:
    python bike_sharing_demand.py [--data-path PATH] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from sklearn.base import RegressorMixin  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path("data") / "day.csv"
DEFAULT_OUTPUT_DIR = Path("outputs")

COLUMN_RENAMES: dict[str, str] = {
    "dteday": "datetime",
    "weathersit": "weather",
    "hum": "humidity",
    "cnt": "count",
    "yr": "year",
    "mnth": "month",
}

REQUIRED_COLUMNS: tuple[str, ...] = (
    "datetime",
    "season",
    "holiday",
    "weekday",
    "workingday",
    "weather",
    "temp",
    "atemp",
    "humidity",
    "windspeed",
    "casual",
    "registered",
    "count",
)

TARGET_COLUMN = "count"

# ``casual`` and ``registered`` sum exactly to the target and would leak it;
# ``instant`` is a row index and ``day_type`` is an EDA-only string label.
NON_FEATURE_COLUMNS: tuple[str, ...] = (
    TARGET_COLUMN,
    "casual",
    "registered",
    "instant",
    "datetime",
    "day_type",
)

DATE_FORMATS: tuple[str, ...] = ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y")


@dataclass(frozen=True)
class SplitData:
    """Standardized train/test partitions ready for model fitting."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]


@dataclass(frozen=True)
class ModelResult:
    """Evaluation metrics for a single fitted regression model."""

    model_name: str
    train_rmse: float
    test_rmse: float
    train_mae: float
    test_mae: float
    train_r2: float
    test_r2: float
    training_time_s: float


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the daily bike-sharing CSV, failing fast with guidance if absent."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download the UCI Bike Sharing "
            "dataset, place day.csv there, or pass --data-path."
        )
    df = pd.read_csv(path)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse date strings, trying known day-first and ISO layouts explicitly."""
    for fmt in DATE_FORMATS:
        try:
            return pd.to_datetime(values, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(values, dayfirst=True)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, parse dates, and run basic data-quality checks."""
    df = df.rename(columns=COLUMN_RENAMES)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df = df.copy()
    df["datetime"] = _parse_dates(df["datetime"])

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        logger.warning("Dropping %d duplicate rows", duplicate_rows)
        df = df.drop_duplicates().reset_index(drop=True)

    inconsistent = int((df["casual"] + df["registered"] != df["count"]).sum())
    if inconsistent:
        logger.warning("%d rows where casual + registered != count", inconsistent)

    numeric = df.select_dtypes(include=[np.number])
    negative_rows = int((numeric < 0).any(axis=1).sum())
    if negative_rows:
        logger.warning("%d rows contain negative numeric values", negative_rows)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive temporal features from the parsed date and an EDA day-type label."""
    df = df.copy()
    date = df["datetime"].dt
    df["year"] = date.year
    df["month"] = date.month
    df["day"] = date.day
    df["weekday"] = date.weekday
    df["dayofyear"] = date.dayofyear
    df["day_type"] = np.select(
        [df["holiday"].eq(1), df["workingday"].eq(1)],
        ["Holiday", "Working Day"],
        default="Weekend",
    )
    return df


def summarize_dataset(df: pd.DataFrame) -> None:
    """Log the dataset overview and target-variable statistics."""
    logger.info("Dataset: %d rows x %d columns", df.shape[0], df.shape[1])
    logger.info("Missing values: %d", int(df.isnull().sum().sum()))

    target = df[TARGET_COLUMN]
    q1, q3 = target.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = int(((target < q1 - 1.5 * iqr) | (target > q3 + 1.5 * iqr)).sum())
    logger.info(
        "Target '%s': mean=%.1f median=%.1f std=%.1f min=%d max=%d "
        "IQR=%.1f outliers=%d",
        TARGET_COLUMN,
        target.mean(),
        target.median(),
        target.std(),
        int(target.min()),
        int(target.max()),
        iqr,
        outliers,
    )

    weather_correlations = (
        df[["temp", "atemp", "humidity", "windspeed"]].corrwith(target).round(3)
    )
    logger.info(
        "Weather correlations with demand: %s", weather_correlations.to_dict()
    )
    registered_share = df["registered"].sum() / target.sum() * 100
    logger.info("Registered users account for %.1f%% of rentals", registered_share)


def _save_figure(fig: Figure, output_dir: Path, filename: str) -> None:
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure %s", path)


def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save the exploratory analysis figures."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df[TARGET_COLUMN], bins=40, kde=True, color="royalblue", ax=ax)
    ax.set(
        title="Distribution of Daily Bike Demand",
        xlabel="Total rentals",
        ylabel="Frequency",
    )
    _save_figure(fig, output_dir, "demand_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="season",
        y=TARGET_COLUMN,
        hue="season",
        palette="Set2",
        legend=False,
        ax=ax,
    )
    ax.set(
        title="Bike Demand by Season",
        xlabel="Season (1=Spring, 2=Summer, 3=Fall, 4=Winter)",
        ylabel="Total rentals",
    )
    _save_figure(fig, output_dir, "demand_by_season.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=df,
        x="month",
        y=TARGET_COLUMN,
        hue="month",
        palette="viridis",
        errorbar=None,
        legend=False,
        ax=ax,
    )
    ax.set(
        title="Average Bike Demand by Month",
        xlabel="Month",
        ylabel="Average rentals",
    )
    _save_figure(fig, output_dir, "demand_by_month.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="weather",
        y=TARGET_COLUMN,
        hue="weather",
        palette="coolwarm",
        legend=False,
        ax=ax,
    )
    ax.set(
        title="Bike Demand by Weather Situation",
        xlabel="Weather (1=Clear, 2=Mist, 3=Light Rain/Snow)",
        ylabel="Total rentals",
    )
    _save_figure(fig, output_dir, "demand_by_weather.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="temp",
        y=TARGET_COLUMN,
        hue="season",
        palette="Set1",
        alpha=0.7,
        ax=ax,
    )
    ax.set(
        title="Bike Demand vs Temperature",
        xlabel="Temperature",
        ylabel="Total rentals",
    )
    _save_figure(fig, output_dir, "demand_vs_temperature.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="humidity",
        y=TARGET_COLUMN,
        hue="weather",
        palette="Set2",
        alpha=0.7,
        ax=ax,
    )
    ax.set(
        title="Bike Demand vs Humidity",
        xlabel="Humidity",
        ylabel="Total rentals",
    )
    _save_figure(fig, output_dir, "demand_vs_humidity.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(
        data=df,
        x="day_type",
        y=TARGET_COLUMN,
        hue="day_type",
        palette="pastel",
        legend=False,
        ax=ax,
    )
    ax.set(title="Bike Demand by Day Type", xlabel="Day type", ylabel="Total rentals")
    _save_figure(fig, output_dir, "demand_by_day_type.png")

    numeric_columns = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col != "instant"
    ]
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        df[numeric_columns].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Numeric Features")
    _save_figure(fig, output_dir, "correlation_heatmap.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df["casual"], df[TARGET_COLUMN], alpha=0.5, label="Casual", color="blue")
    ax.scatter(
        df["registered"],
        df[TARGET_COLUMN],
        alpha=0.5,
        label="Registered",
        color="red",
    )
    ax.set(
        title="Casual vs Registered User Contribution",
        xlabel="User count",
        ylabel="Total rentals",
    )
    ax.legend()
    _save_figure(fig, output_dir, "casual_vs_registered.png")


def prepare_train_test(
    df: pd.DataFrame, test_size: float, random_state: int
) -> SplitData:
    """Split the data, then standardize features with a scaler fit on train only."""
    feature_names = [
        col
        for col in df.columns
        if col not in NON_FEATURE_COLUMNS
        and pd.api.types.is_numeric_dtype(df[col])
    ]
    features = df[feature_names]
    target = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=random_state, shuffle=True
    )

    scaler = StandardScaler()
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train), columns=feature_names, index=x_train.index
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test), columns=feature_names, index=x_test.index
    )
    logger.info(
        "Split: %d train / %d test rows, %d features",
        len(x_train),
        len(x_test),
        len(feature_names),
    )
    return SplitData(x_train_scaled, x_test_scaled, y_train, y_test, feature_names)


def build_models(random_state: int) -> dict[str, RegressorMixin]:
    """Return the regression model suite to benchmark."""
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=random_state, n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100, random_state=random_state
        ),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=random_state),
        "Lasso Regression": Lasso(
            alpha=1.0, max_iter=5000, random_state=random_state
        ),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=20, random_state=random_state
        ),
    }


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_")


def _plot_model_diagnostics(
    model_name: str, y_test: pd.Series, y_pred: np.ndarray, output_dir: Path
) -> None:
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].scatter(y_test, y_pred, alpha=0.6, color="steelblue")
    limits = [
        float(min(y_test.min(), y_pred.min())),
        float(max(y_test.max(), y_pred.max())),
    ]
    axes[0].plot(limits, limits, "r--", linewidth=2)
    axes[0].set(title="Actual vs Predicted", xlabel="Actual", ylabel="Predicted")

    axes[1].scatter(y_pred, residuals, alpha=0.6, color="seagreen")
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set(title="Residuals vs Predicted", xlabel="Predicted", ylabel="Residual")

    axes[2].hist(residuals, bins=20, color="darkorange", alpha=0.8)
    axes[2].axvline(0, color="red", linestyle="--")
    axes[2].set(title="Residual Distribution", xlabel="Residual", ylabel="Frequency")

    fig.suptitle(model_name)
    fig.tight_layout()
    _save_figure(fig, output_dir, f"{_slugify(model_name)}_evaluation.png")


def _regression_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> tuple[float, float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def evaluate_model(
    model_name: str, model: RegressorMixin, data: SplitData, output_dir: Path
) -> ModelResult:
    """Fit one model and compute train/test RMSE, MAE, and R^2."""
    start = time.perf_counter()
    model.fit(data.x_train, data.y_train)
    training_time = time.perf_counter() - start

    train_pred = model.predict(data.x_train)
    test_pred = model.predict(data.x_test)
    train_rmse, train_mae, train_r2 = _regression_metrics(data.y_train, train_pred)
    test_rmse, test_mae, test_r2 = _regression_metrics(data.y_test, test_pred)

    logger.info(
        "%s: test R2=%.4f RMSE=%.2f MAE=%.2f (train R2=%.4f, %.2fs)",
        model_name,
        test_r2,
        test_rmse,
        test_mae,
        train_r2,
        training_time,
    )
    _plot_model_diagnostics(model_name, data.y_test, test_pred, output_dir)

    return ModelResult(
        model_name=model_name,
        train_rmse=train_rmse,
        test_rmse=test_rmse,
        train_mae=train_mae,
        test_mae=test_mae,
        train_r2=train_r2,
        test_r2=test_r2,
        training_time_s=training_time,
    )


def compare_models(
    results: Sequence[ModelResult], output_dir: Path
) -> pd.DataFrame:
    """Rank the models by test R^2, persist the table, and plot the comparison."""
    table = (
        pd.DataFrame([asdict(result) for result in results])
        .sort_values("test_r2", ascending=False)
        .reset_index(drop=True)
    )
    csv_path = output_dir / "model_comparison.csv"
    table.to_csv(csv_path, index=False)
    logger.info("Saved comparison table %s", csv_path)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    panels = (
        ("test_r2", "Test R²", "skyblue"),
        ("test_rmse", "Test RMSE", "lightcoral"),
        ("training_time_s", "Training Time (s)", "lightgreen"),
    )
    for ax, (column, title, color) in zip(axes, panels):
        ax.bar(table["model_name"], table[column], color=color, alpha=0.8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.tight_layout()
    _save_figure(fig, output_dir, "model_comparison.png")

    best = table.iloc[0]
    best_test_r2: float = float(best["test_r2"])
    logger.info(
        "Best model: %s (test R2=%.4f, RMSE=%.2f, MAE=%.2f); explains %.1f%% "
        "of demand variance",
        best["model_name"],
        best_test_r2,
        best["test_rmse"],
        best["test_mae"],
        best_test_r2 * 100,
    )
    return table


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the daily bike-sharing CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated figures and reports.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows held out for testing.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    sns.set_theme(style="darkgrid")
    try:
        df = load_dataset(args.data_path)
        df = clean_data(df)
        df = engineer_features(df)
        summarize_dataset(df)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_eda(df, args.output_dir)

        data = prepare_train_test(df, args.test_size, args.random_state)
        results = [
            evaluate_model(name, model, data, args.output_dir)
            for name, model in build_models(args.random_state).items()
        ]
        compare_models(results, args.output_dir)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
