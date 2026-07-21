"""Human activity recognition on the MHEALTH dataset.

Classifies 12 physical activities plus the dataset's null/transition
label from tri-axial accelerometer and gyroscope channels (left ankle
and right lower arm, 50 Hz). Each sensor sample (row) is classified
independently as one 12-dimensional feature vector. Benchmarks six
multi-class classifiers with stratified train/test evaluation.

Usage:
    python human_action_detection.py [--data-path PATH] [--output-dir DIR]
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
from sklearn.base import ClassifierMixin  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_DATA_PATH = Path("data") / "mhealth_raw_data.csv"
DEFAULT_OUTPUT_DIR = Path("outputs")

SENSOR_COLUMNS: tuple[str, ...] = (
    "alx",
    "aly",
    "alz",
    "glx",
    "gly",
    "glz",
    "arx",
    "ary",
    "arz",
    "grx",
    "gry",
    "grz",
)
LABEL_COLUMN = "Activity"
SUBJECT_COLUMN = "subject"

ANKLE_CHANNELS: tuple[str, ...] = ("alx", "aly", "alz", "glx", "gly", "glz")

ACTIVITY_NAMES: dict[int, str] = {
    # Label 0 marks periods between the annotated activities; it is the
    # majority class in the processed CSV (~72% of rows).
    0: "Null / transition",
    1: "Standing still",
    2: "Sitting and relaxing",
    3: "Lying down",
    4: "Walking",
    5: "Climbing stairs",
    6: "Waist bends forward",
    7: "Frontal elevation of arms",
    8: "Knees bending (crouching)",
    9: "Cycling",
    10: "Jogging",
    11: "Running",
    12: "Jump front and back",
}


@dataclass(frozen=True)
class SplitData:
    """Stratified, standardized train/test partitions."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    class_names: list[str]


@dataclass(frozen=True)
class ModelResult:
    """Multi-class evaluation metrics for a single fitted classifier."""

    model_name: str
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    training_time_s: float


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the MHEALTH CSV, validating that every expected column exists."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download mhealth_raw_data.csv "
            "(Kaggle 'Mobile Health' dataset), place it there, or pass "
            "--data-path."
        )
    df = pd.read_csv(path)
    expected = (*SENSOR_COLUMNS, LABEL_COLUMN, SUBJECT_COLUMN)
    missing_columns = [col for col in expected if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    logger.info(
        "Loaded %d rows, %d sensor channels, %d subjects, %d activity labels",
        len(df),
        len(SENSOR_COLUMNS),
        df[SUBJECT_COLUMN].nunique(),
        df[LABEL_COLUMN].nunique(),
    )
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing sensor values with per-channel medians, if any exist."""
    sensor_columns = list(SENSOR_COLUMNS)
    missing_total = int(df[sensor_columns].isnull().sum().sum())
    if missing_total == 0:
        logger.info("No missing sensor values found")
        return df
    logger.warning(
        "Imputing %d missing sensor values with channel medians", missing_total
    )
    df = df.copy()
    df[sensor_columns] = df[sensor_columns].fillna(df[sensor_columns].median())
    return df


def _class_display_name(label: object) -> str:
    try:
        return ACTIVITY_NAMES.get(int(label), str(label))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(label)


def encode_labels(labels: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Encode activity labels as consecutive integers with display names."""
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    class_names = [_class_display_name(cls) for cls in encoder.classes_]
    logger.info("Encoded %d activity classes", len(class_names))
    return encoded, class_names


def _save_figure(fig: Figure, output_dir: Path, filename: str) -> None:
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure %s", path)


def run_eda(
    df: pd.DataFrame, output_dir: Path, sample_size: int, random_state: int
) -> None:
    """Generate and save the exploratory analysis figures."""
    activity_counts = df[LABEL_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        activity_counts.index.astype(str),
        activity_counts.to_numpy(),
        color=sns.color_palette("viridis", len(activity_counts)),
    )
    ax.set(
        title="Distribution of Activity Labels",
        xlabel="Activity label",
        ylabel="Sample count",
    )
    _save_figure(fig, output_dir, "activity_distribution.png")

    subject_counts = df[SUBJECT_COLUMN].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(
        subject_counts.index.astype(str),
        subject_counts.to_numpy(),
        color=sns.color_palette("magma", len(subject_counts)),
    )
    ax.set(
        title="Samples per Subject",
        xlabel="Subject",
        ylabel="Sample count",
    )
    ax.tick_params(axis="x", rotation=45)
    _save_figure(fig, output_dir, "samples_per_subject.png")

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        df[list(SENSOR_COLUMNS)].corr(),
        annot=False,
        cmap="coolwarm",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Sensor Channels")
    _save_figure(fig, output_dir, "sensor_correlation_heatmap.png")

    subsample = df.sample(
        n=min(sample_size, len(df)), random_state=random_state
    )
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    for ax, channel in zip(axes.flat, SENSOR_COLUMNS):
        sns.boxplot(
            data=subsample,
            x=LABEL_COLUMN,
            y=channel,
            hue=LABEL_COLUMN,
            palette="Set2",
            legend=False,
            ax=ax,
        )
        ax.set(title=channel, xlabel="Activity", ylabel="")
    fig.suptitle("Sensor Channel Distributions by Activity (subsampled)", y=1.0)
    fig.tight_layout()
    _save_figure(fig, output_dir, "channel_boxplots_by_activity.png")

    window = df.iloc[: min(sample_size, len(df))]
    fig, axes = plt.subplots(
        len(ANKLE_CHANNELS), 1, figsize=(14, 12), sharex=True
    )
    for ax, channel in zip(axes, ANKLE_CHANNELS):
        ax.plot(window.index, window[channel], linewidth=0.5, color="steelblue")
        ax.set_ylabel(channel)
    axes[-1].set_xlabel("Sample index (contiguous recording)")
    fig.suptitle("Left-Ankle Sensor Traces (start of recording)")
    _save_figure(fig, output_dir, "ankle_sensor_timeseries.png")


def split_and_scale(
    features: pd.DataFrame,
    labels: np.ndarray,
    class_names: list[str],
    test_size: float,
    random_state: int,
) -> SplitData:
    """Stratified split first, then standardize with a scaler fit on train only.

    Fitting the scaler exclusively on the training partition prevents test-set
    statistics from leaking into preprocessing.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    scaler = StandardScaler()
    feature_names = list(features.columns)
    x_train_scaled = pd.DataFrame(
        scaler.fit_transform(x_train), columns=feature_names, index=x_train.index
    )
    x_test_scaled = pd.DataFrame(
        scaler.transform(x_test), columns=feature_names, index=x_test.index
    )

    train_share = pd.Series(y_train).value_counts(normalize=True).sort_index()
    test_share = pd.Series(y_test).value_counts(normalize=True).sort_index()
    max_deviation = float((train_share - test_share).abs().max())
    logger.info(
        "Stratified split: %d train / %d test rows; max class-share "
        "deviation between partitions: %.4f",
        len(x_train),
        len(x_test),
        max_deviation,
    )
    return SplitData(x_train_scaled, x_test_scaled, y_train, y_test, class_names)


def build_models(random_state: int) -> dict[str, ClassifierMixin]:
    """Return the classifier suite to benchmark.

    Kernel SVM and KNN are excluded deliberately: their quadratic-or-worse
    scaling is impractical on this dataset (~1.2 M samples).
    """
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=100, random_state=random_state
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        ),
        "SGD Classifier": SGDClassifier(
            class_weight="balanced",
            max_iter=1000,
            alpha=1e-4,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=20, random_state=random_state
        ),
        "Naive Bayes": GaussianNB(),
    }


def _slugify(name: str) -> str:
    return name.lower().replace(" ", "_")


def _plot_confusion_matrix(
    model_name: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=np.arange(len(class_names)),
        display_labels=class_names,
        xticks_rotation=45,
        values_format="d",
        cmap="Blues",
        colorbar=True,
        ax=ax,
    )
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.set_title(f"Confusion Matrix: {model_name}")
    fig.tight_layout()
    _save_figure(fig, output_dir, f"{_slugify(model_name)}_confusion_matrix.png")


def evaluate_model(
    model_name: str, model: ClassifierMixin, data: SplitData, output_dir: Path
) -> ModelResult:
    """Fit one classifier and compute weighted and macro multi-class metrics."""
    start = time.perf_counter()
    model.fit(data.x_train, data.y_train)
    training_time = time.perf_counter() - start

    y_pred = model.predict(data.x_test)

    accuracy = float(accuracy_score(data.y_test, y_pred))
    precision_weighted = float(
        precision_score(data.y_test, y_pred, average="weighted", zero_division=0)
    )
    recall_weighted = float(
        recall_score(data.y_test, y_pred, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(data.y_test, y_pred, average="weighted", zero_division=0)
    )
    precision_macro = float(
        precision_score(data.y_test, y_pred, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(data.y_test, y_pred, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(data.y_test, y_pred, average="macro", zero_division=0)
    )

    logger.info(
        "%s: accuracy=%.4f weighted F1=%.4f macro F1=%.4f (%.2fs)",
        model_name,
        accuracy,
        f1_weighted,
        f1_macro,
        training_time,
    )

    report = classification_report(
        data.y_test,
        y_pred,
        labels=np.arange(len(data.class_names)),
        target_names=data.class_names,
        zero_division=0,
    )
    report_path = output_dir / f"{_slugify(model_name)}_classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Saved classification report %s", report_path)

    _plot_confusion_matrix(
        model_name, data.y_test, y_pred, data.class_names, output_dir
    )

    return ModelResult(
        model_name=model_name,
        accuracy=accuracy,
        precision_weighted=precision_weighted,
        recall_weighted=recall_weighted,
        f1_weighted=f1_weighted,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=f1_macro,
        training_time_s=training_time,
    )


def compare_models(
    results: Sequence[ModelResult], output_dir: Path
) -> pd.DataFrame:
    """Rank models by weighted F1, persist the table, and plot the comparison."""
    table = (
        pd.DataFrame([asdict(result) for result in results])
        .sort_values("f1_weighted", ascending=False)
        .reset_index(drop=True)
    )
    csv_path = output_dir / "model_comparison.csv"
    table.to_csv(csv_path, index=False)
    logger.info("Saved comparison table %s", csv_path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = (
        ("accuracy", "Accuracy", "steelblue"),
        ("f1_weighted", "Weighted F1", "seagreen"),
        ("f1_macro", "Macro F1", "darkorange"),
        ("training_time_s", "Training Time (s)", "indianred"),
    )
    for ax, (column, title, color) in zip(axes.flat, panels):
        ax.bar(table["model_name"], table[column], color=color, alpha=0.8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    fig.tight_layout()
    _save_figure(fig, output_dir, "model_comparison.png")

    best = table.iloc[0]
    logger.info(
        "Best model: %s (accuracy=%.4f, weighted F1=%.4f, macro F1=%.4f)",
        best["model_name"],
        best["accuracy"],
        best["f1_weighted"],
        best["f1_macro"],
    )
    return table


def report_feature_importance(
    model: ClassifierMixin, model_name: str, output_dir: Path
) -> None:
    """Log and plot per-channel importances when the model exposes them."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        logger.info("Feature importances not available for %s", model_name)
        return
    ranking = pd.Series(importances, index=list(SENSOR_COLUMNS)).sort_values(
        ascending=False
    )
    logger.info(
        "Top sensor channels for %s: %s",
        model_name,
        ranking.head(5).round(4).to_dict(),
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        ranking.index[::-1],
        ranking.to_numpy()[::-1],
        color=sns.color_palette("viridis", len(ranking)),
    )
    ax.set(
        title=f"Sensor Channel Importances: {model_name}",
        xlabel="Importance",
        ylabel="Channel",
    )
    _save_figure(fig, output_dir, "feature_importances.png")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the MHEALTH CSV file.",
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
    parser.add_argument(
        "--eda-sample-size",
        type=int,
        default=5000,
        help="Rows subsampled for the heavier EDA figures.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    sns.set_theme(style="whitegrid")
    try:
        df = load_dataset(args.data_path)
        df = impute_missing(df)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        run_eda(df, args.output_dir, args.eda_sample_size, args.random_state)

        labels, class_names = encode_labels(df[LABEL_COLUMN])
        data = split_and_scale(
            df[list(SENSOR_COLUMNS)],
            labels,
            class_names,
            args.test_size,
            args.random_state,
        )

        models = build_models(args.random_state)
        results = [
            evaluate_model(name, model, data, args.output_dir)
            for name, model in models.items()
        ]
        table = compare_models(results, args.output_dir)

        best_name = str(table.iloc[0]["model_name"])
        report_feature_importance(models[best_name], best_name, args.output_dir)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        logger.error("Pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
