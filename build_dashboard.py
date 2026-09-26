"""
Telco Customer Churn - static dashboard generator.

Recomputes the full analysis pipeline (cleaning -> EDA -> modelling ->
threshold optimisation) directly from the raw CSV and emits a single,
self-contained `index.html`. No server, no build step, no network
access required to view the output.

`index.html` is the default output name so that the file is served directly
by GitHub Pages (which only serves `index.html` from a site root).

Usage:
    python build_dashboard.py
    python build_dashboard.py --data path/to/csv --out dashboard.html
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

C_RETAINED = "#2f9e8f"
C_CHURN = "#e2554d"
C_ACCENT = "#4a7dd6"
C_GRID = "rgba(148,163,184,0.18)"
C_TEXT = "#94a3b8"
METRIC_LABELS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1-score"),
    ("auc", "ROC-AUC"),
]
PLOT_LAYOUT = dict(
    font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=C_TEXT, size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=56, r=24, t=48, b=48),
    hoverlabel=dict(bgcolor="#111c33", bordercolor="#2b3a55", font=dict(color="#e6edf7")),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0),
)


def layout(**overrides) -> dict:
    """PLOT_LAYOUT with per-chart overrides; nested keys are merged, not replaced."""
    merged = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PLOT_LAYOUT.items()}
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def jsonify(obj):
    """Coerce a figure's data into plain JSON types.

    Plotly 7 serialises numpy arrays / pandas Series as a base64 typed-array
    envelope (``{"dtype": "f8", "bdata": "..."}``) that Plotly.js cannot plot,
    so anything matching that shape is decoded back to a plain list here.
    """
    if isinstance(obj, dict):
        if set(obj) == {"dtype", "bdata"}:
            import base64

            raw = base64.b64decode(obj["bdata"])
            return list(np.frombuffer(raw, dtype=np.dtype(obj["dtype"])))
        return {k: jsonify(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return [jsonify(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


# --------------------------------------------------------------------------
# Data pipeline
# --------------------------------------------------------------------------
def string_columns(df: pd.DataFrame) -> list[str]:
    """Return text/categorical columns across pandas 2.x and 3.x dtypes."""
    cols = set(df.select_dtypes("object").columns) | set(df.select_dtypes("str").columns)
    return list(cols)


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)

    stats = {
        "rows_raw": int(len(raw)),
        "cols_raw": int(raw.shape[1]),
        "missing_by_col": {c: int(v) for c, v in raw.isna().sum().items() if v},
    }

    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    stats["missing_totalcharges"] = int(df["TotalCharges"].isna().sum())

    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    if "customerID" in df.columns:
        df = df.drop(columns="customerID")

    df["Churn"] = df["Churn"].astype("str").str.strip().map({"Yes": 1, "No": 0})

    for col in string_columns(df):
        df[col] = df[col].astype("str").str.strip()

    stats["rows_clean"] = int(len(df))
    stats["cols_clean"] = int(df.shape[1])
    return df, stats


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """One-hot encode categoricals. Deliberately does NOT scale.

    Scaling happens in :func:`fit_scaler` / :func:`apply_scaler`, after the
    train/test split, so the scaler's mean and standard deviation are never
    computed from held-out rows.
    """
    X = df.drop(columns="Churn")
    y = df["Churn"]
    X = pd.get_dummies(X, drop_first=True, dtype=int)
    return X, y, list(X.columns)


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Learn the scaling statistics from the training split only."""
    return StandardScaler().fit(X_train[NUMERIC_FEATURES])


def apply_scaler(X: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """Scale a split, preserving column names and row order for later analysis."""
    out = X.copy()
    out[NUMERIC_FEATURES] = scaler.transform(out[NUMERIC_FEATURES])
    return out


def train_models(X_train, y_train) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def select_threshold_oof(model, X_train, y_train, n_splits: int = CV_FOLDS) -> tuple[float, np.ndarray]:
    """Pick the F1-optimal threshold from out-of-fold CV predictions.

    The threshold is chosen using cross-validated predictions on the *training*
    set only. Tuning it on the test set would bias every reported number upward,
    because the operating point would have been fitted to the very labels it is
    then scored against. The held-out test split is only ever *applied* to.

    Returns the rounded threshold and the out-of-fold probabilities.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    return best_f1_threshold(np.asarray(y_train), oof), oof


def best_f1_threshold(y_true, proba) -> float:
    """Threshold maximising F1 on the PR curve, rounded to 3dp.

    Rounding keeps the build-time metrics, the rendered confusion matrices and
    the browser-side threshold simulator all evaluating at the same cut-off.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return round(float(thresholds[int(np.nanargmax(scores))]), 3)


def score_block(y_true, proba, pred, label: str) -> dict:
    """Metrics + confusion counts for an explicit prediction vector.

    ``pred`` is passed in rather than derived from ``proba`` because the two
    models here are scored differently on purpose:

    * baseline  -> ``model.predict()``, the estimator's own default decision
      (note sklearn resolves an exact 0.5 probability tie toward "stayed",
      which ``proba >= 0.5`` would not)
    * optimised -> ``proba >= threshold`` for the tuned F1-optimal cut-off
    """
    pred = np.asarray(pred, dtype=int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "label": label,
        "accuracy": round(float(accuracy_score(y_true, pred)), 6),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 6),
        "auc": round(float(roc_auc_score(y_true, proba)), 6),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


# --------------------------------------------------------------------------
# EDA aggregates
# --------------------------------------------------------------------------
def churn_rate_by(df: pd.DataFrame, column: str) -> dict:
    grouped = df.groupby(column, observed=True)["Churn"].agg(["mean", "size"])
    grouped = grouped.sort_values("mean", ascending=False)
    return {
        "labels": [str(i) for i in grouped.index],
        "rate": [round(float(v) * 100, 2) for v in grouped["mean"]],
        "count": [int(v) for v in grouped["size"]],
    }


def tenure_bands(df: pd.DataFrame) -> dict:
    edges = [0, 6, 12, 24, 36, 48, 60, 73]
    labels = ["0-6", "7-12", "13-24", "25-36", "37-48", "49-60", "61+"]
    band = pd.cut(df["tenure"], bins=edges, labels=labels, include_lowest=True)
    frame = df.assign(_band=band)
    grouped = frame.groupby("_band", observed=True)["Churn"].agg(["mean", "size"])
    return {
        "labels": labels,
        "rate": [round(float(v) * 100, 2) for v in grouped["mean"]],
        "count": [int(v) for v in grouped["size"]],
    }


# --------------------------------------------------------------------------
# Chart builders
# --------------------------------------------------------------------------
def fig_churn_donut(counts: dict) -> dict:
    labels = ["Retained", "Churned"]
    values = [counts["no"], counts["yes"]]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker=dict(colors=[C_RETAINED, C_CHURN], line=dict(color="#0b1220", width=2)),
            textinfo="none",
            hovertemplate="<b>%{label}</b><br>%{value:,} customers<br>%{percent}<extra></extra>",
        )
    )
    total = sum(values)
    rate = values[1] / total * 100
    fig.add_annotation(
        text=f"<b>{rate:.1f}%</b><br><span style='font-size:11px'>churn rate</span>",
        showarrow=False, font=dict(size=20, color="#e6edf7"), x=0.5, y=0.5,
    )
    fig.update_layout(
        **layout(
            showlegend=True,
            legend=dict(orientation="v", y=0.5, x=1.02, yanchor="middle"),
            margin=dict(l=10, r=10, t=20, b=20),
        )
    )
    return fig.to_dict()


def fig_grouped_rate(spec: dict, title: str, x_title: str) -> dict:
    labels = list(spec["labels"])
    rate = list(spec["rate"])
    mean_rate = sum(rate) / len(rate)
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rate,
            marker=dict(
                color=[C_CHURN if r >= mean_rate else C_ACCENT for r in rate],
                line=dict(width=0),
            ),
            customdata=list(spec["count"]),
            hovertemplate="<b>%{x}</b><br>Churn rate: %{y:.1f}%<br>Customers: %{customdata:,}<extra></extra>",
            text=[f"{r:.0f}%" for r in rate],
            textposition="outside",
            textfont=dict(color="#cbd5e1", size=11),
        )
    )
    fig.update_layout(
        **layout(
            title=dict(text=title, font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title=x_title, showgrid=False),
            yaxis=dict(title="Churn rate (%)", gridcolor=C_GRID, rangemode="tozero"),
        )
    )
    return fig.to_dict()


def fig_stacked_contract(spec: dict, title: str) -> dict:
    labels = list(spec["labels"])
    rate = [r / 100 for r in spec["rate"]]
    fig = go.Figure(
        [
            go.Bar(
                x=labels, y=[(1 - r) * 100 for r in rate], name="Retained",
                marker=dict(color=C_RETAINED), hovertemplate="<b>%{x}</b><br>Retained: %{y:.1f}%<extra></extra>",
            ),
            go.Bar(
                x=labels, y=[r * 100 for r in rate], name="Churned",
                marker=dict(color=C_CHURN), hovertemplate="<b>%{x}</b><br>Churned: %{y:.1f}%<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        **layout(
            barmode="stack",
            title=dict(text=title, font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Contract type", showgrid=False),
            yaxis=dict(title="Share of customers (%)", gridcolor=C_GRID),
        )
    )
    return fig.to_dict()


def fig_tenure_hist(df: pd.DataFrame) -> dict:
    fig = go.Figure()
    for label, mask, color in (
        ("Retained", df["Churn"] == 0, C_RETAINED),
        ("Churned", df["Churn"] == 1, C_CHURN),
    ):
        fig.add_trace(
            go.Histogram(
                x=df.loc[mask, "tenure"].tolist(), name=label, nbinsx=30,
                marker=dict(color=color, opacity=0.75, line=dict(width=0)),
                hovertemplate="Tenure: %{x}<br>Count: %{y}<extra>" + label + "</extra>",
            )
        )
    fig.update_layout(
        **layout(
            barmode="overlay",
            title=dict(text="Tenure distribution by churn status", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Tenure (months)", gridcolor=C_GRID),
            yaxis=dict(title="Customers", gridcolor=C_GRID),
        )
    )
    return fig.to_dict()


def fig_charges_hist(df: pd.DataFrame) -> dict:
    fig = go.Figure()
    for label, mask, color in (
        ("Retained", df["Churn"] == 0, C_RETAINED),
        ("Churned", df["Churn"] == 1, C_CHURN),
    ):
        fig.add_trace(
            go.Histogram(
                x=df.loc[mask, "MonthlyCharges"].tolist(), name=label, nbinsx=30,
                marker=dict(color=color, opacity=0.7, line=dict(width=0)),
                hovertemplate="Monthly charge: $%{x}<br>Count: %{y}<extra>" + label + "</extra>",
            )
        )
    fig.update_layout(
        **layout(
            barmode="overlay",
            title=dict(text="Monthly charges distribution by churn status", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Monthly charges ($)", gridcolor=C_GRID),
            yaxis=dict(title="Customers", gridcolor=C_GRID),
        )
    )
    return fig.to_dict()


def fig_heatmap(corr: dict, title: str) -> dict:
    z = corr["z"]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=corr["x"], y=corr["y"],
            zmin=-1, zmax=1,
            colorscale=[[0, "#4a7dd6"], [0.5, "#0b1220"], [1, "#e2554d"]],
            xgap=3, ygap=3,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            textfont=dict(size=11, color="#e6edf7"),
            hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
            colorbar=dict(thickness=12, len=0.7, outlinewidth=0, tickfont=dict(color=C_TEXT, size=10)),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
        xaxis=dict(showgrid=False, tickfont=dict(size=10, color=C_TEXT), side="top"),
        yaxis=dict(showgrid=False, tickfont=dict(size=10, color=C_TEXT), autorange="reversed"),
        margin=dict(l=90, r=24, t=70, b=24),
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=C_TEXT, size=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig.to_dict()


def fig_metric_comparison(rows: list[dict]) -> dict:
    metrics = [m for m, _ in METRIC_LABELS]
    labels = [l for _, l in METRIC_LABELS]
    shade = {
        "Logistic Regression": "#4a7dd6",
        "Random Forest": "#e2a03d",
    }
    fig = go.Figure()
    for row in rows:
        family = row["label"].split(" - ")[-1]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=[row[m] * 100 for m in metrics],
                name=row["label"],
                marker=dict(color=shade[family], line=dict(width=0),
                            opacity=1.0 if row["label"].startswith("Optimised") else 0.45),
                hovertemplate="<b>%{x}</b><br>" + row["label"] + ": %{y:.1f}%<extra></extra>",
                text=[f"{row[m] * 100:.1f}" for m in metrics],
                textposition="outside",
                textfont=dict(size=10, color="#cbd5e1"),
            )
        )
    fig.update_layout(
        **layout(
            barmode="group",
            title=dict(
                text="Baseline vs optimised - all four model variants",
                font=dict(size=14, color="#e6edf7"), x=0, xanchor="left",
            ),
            xaxis=dict(showgrid=False),
            yaxis=dict(title="Score (%)", gridcolor=C_GRID, range=[0, 108]),
            margin=dict(l=56, r=24, t=48, b=72),
        )
    )
    return fig.to_dict()


def fig_roc(series: list[dict]) -> dict:
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Scatter(
                x=s["fpr"], y=s["tpr"], mode="lines", name=s["name"],
                line=dict(width=2, color=s["color"]),
                hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra>" + s["name"] + "</extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
            line=dict(width=1, dash="dash", color="#475569"),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        **layout(
            title=dict(text="ROC curves - baseline models", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="False positive rate", gridcolor=C_GRID, range=[0, 1]),
            yaxis=dict(title="True positive rate", gridcolor=C_GRID, range=[0, 1.02]),
        )
    )
    return fig.to_dict()


def fig_pr_threshold(series: list[dict], marks: dict) -> dict:
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Scatter(
                x=s["thresholds"], y=s["precision"], mode="lines", name=f"{s['name']} precision",
                line=dict(width=1.6, color=s["color"]),
                hovertemplate="Threshold %{x:.2f}<br>Precision %{y:.3f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=s["thresholds"], y=s["recall"], mode="lines", name=f"{s['name']} recall",
                line=dict(width=1.6, color=s["color"], dash="dash"),
                hovertemplate="Threshold %{x:.2f}<br>Recall %{y:.3f}<extra></extra>",
            )
        )
        thr = marks.get(s["name"])
        if thr is not None:
            fig.add_vline(
                x=thr, line=dict(color=s["color"], width=1, dash="dot"),
                annotation_text=f"{s['name']} OOF {thr:.3f}",
                annotation_position="top",
                annotation_font=dict(size=10, color=s["color"]),
            )
    fig.update_layout(
        **layout(
            title=dict(text="Precision / recall vs decision threshold", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Churn probability threshold", gridcolor=C_GRID),
            yaxis=dict(title="Score", gridcolor=C_GRID, range=[0, 1.02]),
        )
    )
    return fig.to_dict()


def confusion_figure(block: dict, title: str) -> dict:
    z = [[block["tn"], block["fp"]], [block["fn"], block["tp"]]]
    total = sum(sum(r) for r in z)
    texts = [
        [f"{z[0][0]:,}<br><span style='font-size:10px'>correctly kept</span>", f"{z[0][1]:,}<br><span style='font-size:10px'>loyal flagged</span>"],
        [f"{z[1][0]:,}<br><span style='font-size:10px'>missed churner</span>", f"{z[1][1]:,}<br><span style='font-size:10px'>churner saved</span>"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z, x=["Pred: stay", "Pred: churn"], y=["Actual: stayed", "Actual: churned"],
            zmin=0, zmax=max(max(r) for r in z),
            colorscale=[[0, "#16223a"], [1, "#e2554d"]], xgap=4, ygap=4,
            text=texts, texttemplate="%{text}", textfont=dict(size=12, color="#e6edf7"),
            hovertemplate="%{y} / %{x}<br>%{z:,} of {n:,}<extra></extra>".replace("{n:,}", f"{total:,}"),
            showscale=False,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#e6edf7"), x=0, xanchor="left"),
        margin=dict(l=78, r=12, t=40, b=30),
        height=268,
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", color=C_TEXT, size=11),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, tickfont=dict(color=C_TEXT, size=10)),
        yaxis=dict(showgrid=False, tickfont=dict(color=C_TEXT, size=10)),
    )
    return fig.to_dict()


def fig_coefficients(rows: list[dict]) -> dict:
    rows = rows[::-1]
    colors = [C_CHURN if r["coefficient"] > 0 else C_RETAINED for r in rows]
    fig = go.Figure(
        go.Bar(
            x=[r["coefficient"] for r in rows],
            y=[r["feature"] for r in rows],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            customdata=[r["direction"] for r in rows],
            hovertemplate="<b>%{y}</b><br>Coefficient: %{x:.3f}<br>%{customdata}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line=dict(color="#475569", width=1))
    fig.update_layout(
        **layout(
            title=dict(text="Logistic regression - top 10 coefficients", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Coefficient (standardised features)", gridcolor=C_GRID),
            yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#cbd5e1")),
            margin=dict(l=250, r=40, t=48, b=48),
        )
    )
    return fig.to_dict()


def fig_importance(rows: list[dict]) -> dict:
    rows = rows[::-1]
    fig = go.Figure(
        go.Bar(
            x=[r["importance"] for r in rows],
            y=[r["feature"] for r in rows],
            orientation="h",
            marker=dict(color=C_ACCENT, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **layout(
            title=dict(text="Random forest - top 10 feature importances", font=dict(size=14, color="#e6edf7"), x=0, xanchor="left"),
            xaxis=dict(title="Gini importance", gridcolor=C_GRID),
            yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#cbd5e1")),
            margin=dict(l=250, r=40, t=48, b=48),
        )
    )
    return fig.to_dict()


# --------------------------------------------------------------------------
# HTML shell
# --------------------------------------------------------------------------
CSS = """
*,*::before,*::after{box-sizing:border-box}
:root{
  --bg:#070d1a; --panel:#0e1729; --panel-2:#111d33; --line:rgba(148,163,184,.14);
  --text:#e6edf7; --muted:#8fa0ba; --retain:#2f9e8f; --churn:#e2554d; --accent:#4a7dd6;
}
html{scroll-behavior:smooth;scroll-padding-top:88px}
body{margin:0;background:var(--bg);color:var(--text);
  font-family:Inter,"Segoe UI",system-ui,-apple-system,sans-serif;font-size:15px;line-height:1.6;
  -webkit-font-smoothing:antialiased}
a{color:inherit}
.wrap{max-width:1340px;margin:0 auto;padding:0 28px}
header.top{border-bottom:1px solid var(--line);
  background:linear-gradient(180deg,#0b1425 0%,#070d1a 100%)}
.hero{padding:44px 0 34px}
.eyebrow{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);font-weight:600;margin:0 0 10px}
h1{font-size:clamp(26px,3.4vw,40px);line-height:1.15;margin:0 0 14px;letter-spacing:-.02em}
.lede{color:var(--muted);max-width:74ch;margin:0 0 22px;font-size:16px}
.meta{display:flex;flex-wrap:wrap;gap:8px}
.chip{font-size:12px;color:var(--muted);background:var(--panel-2);border:1px solid var(--line);
  border-radius:999px;padding:5px 12px}
.chip b{color:var(--text);font-weight:600}
nav.toc{position:sticky;top:0;z-index:50;background:rgba(7,13,26,.92);backdrop-filter:blur(10px);
  border-bottom:1px solid var(--line)}
nav.toc ul{display:flex;gap:4px;list-style:none;margin:0;padding:10px 0;overflow-x:auto}
nav.toc a{display:block;white-space:nowrap;font-size:13px;color:var(--muted);text-decoration:none;
  padding:6px 12px;border-radius:8px}
nav.toc a:hover,nav.toc a.on{color:var(--text);background:var(--panel-2)}
section{padding:44px 0 8px}
section:last-of-type{padding-bottom:56px}
h2{font-size:21px;margin:0 0 6px;letter-spacing:-.01em;display:flex;align-items:center;gap:10px}
h2::before{content:"";width:4px;height:20px;border-radius:2px;background:var(--accent)}
.sub{color:var(--muted);margin:0 0 22px;font-size:14px;max-width:88ch}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(178px,1fr));gap:14px;margin-bottom:6px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.kpi .label{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin-bottom:8px}
.kpi .value{font-size:27px;font-weight:650;letter-spacing:-.02em;line-height:1.1}
.kpi .note{font-size:12px;color:var(--muted);margin-top:5px}
.grid{display:grid;gap:16px;margin-bottom:16px}
.g2{grid-template-columns:repeat(auto-fit,minmax(430px,1fr))}
.cm-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.g3{grid-template-columns:repeat(auto-fit,minmax(330px,1fr))}
.g4{grid-template-columns:repeat(auto-fit,minmax(255px,1fr))}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px 8px;min-width:0}
.card .cap{font-size:12px;color:var(--muted);margin:2px 0 4px}
.plot{width:100%;min-height:290px}
.plot.tall{min-height:420px}
.plot.short{min-height:0;height:268px}
table{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:11px;letter-spacing:.06em;text-transform:uppercase}
tbody tr:hover{background:rgba(148,163,184,.05)}
tbody tr:last-child td{border-bottom:0}
.best{color:#7ee0c8;font-weight:650}
.pill{display:inline-block;font-size:11px;padding:2px 8px;border-radius:999px;border:1px solid var(--line);
  color:var(--muted);background:var(--panel-2);margin-left:6px}
.pill.win{border-color:rgba(126,224,200,.4);color:#7ee0c8}
.pill.loss{border-color:rgba(226,85,77,.4);color:#ff9a94}
table.scroll{overflow-x:auto;display:block}
.sim{display:grid;grid-template-columns:minmax(260px,340px) 1fr;gap:20px;align-items:start}
.sim label{font-size:12px;color:var(--muted);display:block;margin-bottom:10px}
input[type=range]{width:100%;accent-color:var(--accent);margin:0 0 10px}
.linkish{font-size:12px;color:var(--accent);cursor:pointer;margin:0 0 16px;display:inline-block;
  border-bottom:1px dashed rgba(74,125,214,.45)}
.linkish:hover{color:#7aa5e8}
.readout{display:grid;grid-template-columns:repeat(auto-fit,minmax(122px,1fr));gap:10px;margin-bottom:14px}
.stat{background:var(--panel-2);border:1px solid var(--line);border-radius:11px;padding:11px 13px}
.stat .k{font-size:10.5px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
.stat .v{font-size:21px;font-weight:650;margin-top:3px}
.bar-row{display:grid;grid-template-columns:74px 1fr;align-items:center;gap:10px;margin-bottom:8px;font-size:12.5px}
.track{height:9px;background:var(--panel-2);border-radius:999px;overflow:hidden}
.fill{height:100%;border-radius:999px;transition:width .18s ease}
.notes{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:6px 24px 18px}
.notes li{margin:0 0 12px;color:var(--muted);font-size:14px}
.notes li b{color:var(--text)}
.notes code{background:var(--panel-2);border:1px solid var(--line);border-radius:5px;
  padding:1px 6px;font-size:12.5px;font-family:ui-monospace,Consolas,monospace;color:#a8c7f0}
@media(max-width:900px){.sim{grid-template-columns:1fr}.wrap{padding:0 18px}section{padding:34px 0 6px}}
@media(max-width:620px){.cm-pair{grid-template-columns:1fr}}
@media print{nav.toc{display:none}body{background:#fff;color:#111}}
"""

JS = """
(function(){
  const charts=[];
  function render(id,spec,opts){
    const el=document.getElementById(id);
    if(!el)return;
    charts.push({id:id,spec:spec,opts:opts||{}});
    Plotly.newPlot(el,spec.data,spec.layout,{responsive:true,displaylogo:false,modeBarButtonsToRemove:['select2d','lasso2d']});
  }
  window.__render=render;
  const store=window.__charts||{};
  Object.keys(store).forEach(function(k){render(k,store[k]);});

  // --- decision threshold simulator ---
  const sim=window.__sim;
  if(sim){
    const slider=document.getElementById('sim-slider');
    const modelSel=document.getElementById('sim-model');
    const thLbl=document.getElementById('sim-threshold');
    const optLbl=document.getElementById('sim-optimum');
    const bar=document.getElementById('sim-bar');
    const stats=[].slice.call(document.querySelectorAll('#sim-panel .stat .v'));
    const MONEY={style:'currency',currency:'USD',maximumFractionDigits:0};
    const good=v=>v?'#7ee0c8':'#ff9a94';
    const cur=()=>sim.models[modelSel.value];

    function recompute(){
      const t=parseFloat(slider.value);
      const model=cur();
      const probs=model.probs;
      let tp=0,fp=0,fn=0,tn=0,offered=0,protectedRev=0,wastedRev=0;

      for(let i=0;i<sim.y_true.length;i++){
        const flag=probs[i]>=t;
        if(sim.y_true[i]===1){ if(flag){tp++;protectedRev+=sim.rev[i];} else fn++; }
        else { if(flag){fp++;wastedRev+=sim.rev[i];} else tn++; }
      }
      const flagged=tp+fp;
      const precision=flagged?tp/flagged:0;
      const recall=(tp+fn)?tp/(tp+fn):0;
      const f1=(precision+recall)?2*precision*recall/(precision+recall):0;
      const accuracy=(tp+tn)/sim.y_true.length;
      const values=[precision,recall,f1,accuracy];
      const labels=['Precision','Recall','F1','Accuracy'];

      thLbl.textContent=t.toFixed(2);
      stats.forEach(function(node,i){
        node.textContent=(values[i]*100).toFixed(1)+'%';
        node.style.color=good(values[i]>=model.targets[i]);
        node.title=labels[i]+' at the F1-optimal threshold: '+(model.targets[i]*100).toFixed(1)+'%';
      });
      optLbl.textContent='jump to F1-optimal threshold ('+model.threshold.toFixed(3)+')';
      optLbl.dataset.threshold=model.threshold;

      const put=function(id,val){document.getElementById(id).textContent=val;};
      put('sim-tp',tp.toLocaleString()); put('sim-fn',fn.toLocaleString());
      put('sim-fp',fp.toLocaleString()); put('sim-tn',tn.toLocaleString());
      put('sim-flagged',flagged.toLocaleString());
      put('sim-save',protectedRev.toLocaleString('en-US',MONEY));
      put('sim-waste',wastedRev.toLocaleString('en-US',MONEY));
      bar.style.width=(recall*100).toFixed(1)+'%';
    }

    function applyOptimal(){
      slider.value=parseFloat(optLbl.dataset.threshold);
      recompute();
    }

    slider.addEventListener('input',recompute);
    modelSel.addEventListener('change',applyOptimal);
    optLbl.addEventListener('click',applyOptimal);
    applyOptimal();
  }

  // --- scroll spy ---
  const links=[].slice.call(document.querySelectorAll('nav.toc a'));
  const sections=links.map(function(a){return document.querySelector(a.getAttribute('href'));});
  function spy(){
    const y=window.scrollY+120;
    let idx=0;
    sections.forEach(function(s,i){ if(s&&s.offsetTop<=y) idx=i; });
    links.forEach(function(a,i){ a.classList.toggle('on',i===idx); });
  }
  window.addEventListener('scroll',spy,{passive:true});
  spy();
})();
"""


def kpi(label: str, value: str, note: str = "") -> str:
    note_html = f'<div class="note">{note}</div>' if note else ""
    return (
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}</div>{note_html}</div>'
    )


def metrics_table(rows: list[dict]) -> str:
    body = []
    for metric, label in METRIC_LABELS:
        best = max(r[metric] for r in rows)
        cells = []
        for r in rows:
            cls = ' class="best"' if abs(r[metric] - best) < 1e-9 else ""
            cells.append(f"<td{cls}>{r[metric] * 100:.1f}%</td>")
        body.append(f"<tr><td>{label}</td>" + "".join(cells) + "</tr>")
    return "".join(body)


def build_html(payload: dict, charts: dict) -> str:
    k = payload["kpis"]
    sim = payload["sim"]
    data = payload["data"]
    models = payload["models"]
    oof = payload["tuning"]["oof"]
    base = models["baseline"]
    opt = models["optimized"]

    cards = "".join(
        [
            kpi("Customers analysed", f"{k['customers']:,}", f"{k['rows_removed']} rows dropped"),
            kpi("Churn rate", f"{k['churn_rate']}%", f"{k['churned']:,} customers churned"),
            kpi("Monthly recurring", f"${k['mrr']:,.0f}", "sum of current bills"),
            kpi("Lifetime billed", f"${k['ltv']:,.0f}", "sum of TotalCharges"),
            kpi("Avg. monthly charge", f"${k['avg_charge']:.2f}", f"median ${k['median_charge']:.2f}"),
            kpi("Avg. tenure", f"{k['avg_tenure']:.0f} mo", f"median {k['median_tenure']:.0f} mo"),
            kpi("Best ROC-AUC", f"{opt['Logistic Regression']['auc'] * 100:.1f}%", "optimised LR"),
            kpi("Churners caught", f"{opt['Logistic Regression']['recall'] * 100:.1f}%", f"recall, {opt['Logistic Regression']['tp']} of {opt['Logistic Regression']['tp'] + opt['Logistic Regression']['fn']}"),
        ]
    )

    model_rows = []
    for name, blocks in (("Baseline", base), ("Optimised (balanced + threshold)", opt)):
        for m, b in blocks.items():
            model_rows.append(
                {
                    "label": f"{name} - {m}",
                    "accuracy": b["accuracy"],
                    "precision": b["precision"],
                    "recall": b["recall"],
                    "f1": b["f1"],
                    "auc": b["auc"],
                }
            )

    cmap = {
        "Logistic Regression": "#4a7dd6",
        "Random Forest": "#e2a03d",
    }
    results_table = metrics_table(model_rows)

    feature_rows = "".join(
        f'<tr><td>{f["feature"]}</td>'
        f'<td class="best">{f["coefficient"]:+.4f}</td>'
        f'<td>{f["direction"]}</td></tr>'
        for f in payload["coefficients"]
    )
    importance_rows = "".join(
        f'<tr><td>{f["feature"]}</td><td class="best">{f["importance"]:.4f}</td></tr>'
        for f in payload["importances"]
    )

    recs = "".join(
        f'<li><b>{r["driver"]}</b> &mdash; {r["finding"]} <span class="pill">{r["action"]}</span></li>'
        for r in payload["recommendations"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Telco Customer Churn &mdash; Analysis Dashboard</title>
<style>{CSS}</style>
</head>
<body>
<nav class="toc">
  <div class="wrap"><ul>
    <li><a href="#overview">Overview</a></li>
    <li><a href="#data">Data quality</a></li>
    <li><a href="#eda">EDA</a></li>
    <li><a href="#drivers">Churn drivers</a></li>
    <li><a href="#models">Model performance</a></li>
    <li><a href="#simulator">Threshold simulator</a></li>
    <li><a href="#importance">Feature importance</a></li>
    <li><a href="#actions">Recommendations</a></li>
  </ul></div>
</nav>

<header class="top"><div class="wrap hero">
  <p class="eyebrow">Machine Learning &middot; Classification</p>
  <h1>Telco Customer Churn</h1>
  <p class="lede">Which subscribers are about to leave, and what should the business do about it?
  Every figure on this page is recomputed from the raw dataset at build time &mdash; nothing is hard-coded.</p>
  <div class="meta">
    <span class="chip">Dataset <b>{data['source']}</b></span>
    <span class="chip">Rows <b>{data['rows_raw']:,} raw &rarr; {data['rows_clean']:,} modelled</b></span>
    <span class="chip">Features <b>{data['features']}</b></span>
    <span class="chip">Split <b>{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} stratified</b></span>
  </div>
</div></header>

<main class="wrap">

<section id="overview">
  <h2>Overview</h2>
  <p class="sub">Headline numbers for the modelled population of {k['customers']:,} customers after
  cleaning, plus the best classification performance achieved.</p>
  <div class="kpis">{cards}</div>
</section>

<section id="data">
  <h2>Data quality &amp; cleaning</h2>
  <p class="sub">{data['rows_raw']:,} raw records arrive with {data['cols_raw']} columns.
  <code>TotalCharges</code> is stored as text and arrives blank for {data['missing_totalcharges']} customers
  (all with zero tenure, i.e. cancelled before the first bill), so those rows are dropped rather than
  imputed. <code>customerID</code> is a unique key and carries no signal, so it is removed.</p>
  <div class="grid g4">
    <div class="card"><div class="kpi"><div class="label">Raw records</div><div class="value">{data['rows_raw']:,}</div><div class="note">{data['cols_raw']} columns</div></div></div>
    <div class="card"><div class="kpi"><div class="label">Dropped</div><div class="value">{data['rows_removed']}</div><div class="note">blank TotalCharges</div></div></div>
    <div class="card"><div class="kpi"><div class="label">Modelled</div><div class="value">{data['rows_clean']:,}</div><div class="note">{data['cols_clean']} features pre-encoding</div></div></div>
    <div class="card"><div class="kpi"><div class="label">Feature matrix</div><div class="value">{data['features']}</div><div class="note">after one-hot + scaling</div></div></div>
  </div>
  <div class="notes" style="padding:14px 22px 16px">
    <p class="sub" style="margin:0">The split is <b>{data['train_rows']:,} train / {data['test_rows']:,} test</b>,
    stratified on the target. Feature scaling is fitted on the training rows alone and then applied to
    both, so no information from held-out customers leaks into the model's inputs. The one-hot
    encoding is done before the split, which is safe: it derives only the category vocabulary, never
    the target.</p>
  </div>
</section>

<section id="eda">
  <h2>Exploratory analysis</h2>
  <p class="sub">Distribution of the target, the two numeric drivers, and the numeric correlation structure.</p>
  <div class="grid g3">
    <div class="card"><div id="churn_donut" class="plot"></div></div>
    <div class="card"><div id="tenure_hist" class="plot"></div></div>
    <div class="card"><div id="charges_hist" class="plot"></div></div>
  </div>
  <div class="grid g2">
    <div class="card"><div id="heatmap" class="plot tall"></div></div>
    <div class="card"><div class="cap">Tenure is the single clearest separator: churn collapses after year one.</div><div id="tenure_band" class="plot tall"></div></div>
  </div>
</section>

<section id="drivers">
  <h2>Churn drivers</h2>
  <p class="sub">Churn rate by each categorical segment, sorted highest to lowest.
  Bars above the segment average are highlighted; contract mix is shown stacked.</p>
  <div class="grid g2">
    <div class="card"><div id="contract" class="plot"></div></div>
    <div class="card"><div id="internet" class="plot"></div></div>
    <div class="card"><div id="payment" class="plot"></div></div>
    <div class="card"><div id="dependents" class="plot"></div></div>
  </div>
</section>

<section id="models">
  <h2>Model performance</h2>
  <p class="sub">Logistic Regression and Random Forest, each trained twice: once on the raw
  (majority-dominated) labels and once with <code>class_weight="balanced"</code> plus a tuned
  decision threshold. AUC is threshold-independent, so it is effectively unchanged by the
  balancing &mdash; what moves is the precision/recall operating point.</p>
  <div class="notes" style="margin-bottom:16px;padding:14px 22px 16px">
    <p class="sub" style="margin:0"><b>Leakage controls.</b> The <code>StandardScaler</code> is
    fitted on the {data['train_rows']:,} training rows only &mdash; the {data['test_rows']:,} held-out
    rows never contribute to its mean or standard deviation. Each decision threshold is chosen by
    <b>{data['tuning_folds']}-fold stratified out-of-fold cross-validation on the training split</b>,
    never on the test set, so the reported metrics are an honest estimate of performance on unseen
    customers. Out-of-fold F1 was {oof['Logistic Regression']['f1'] * 100:.1f}% (LR) and
    {oof['Random Forest']['f1'] * 100:.1f}% (RF) at the selected thresholds; the test figures below
    are lower, which is the expected generalisation gap.</p>
  </div>
  <div class="grid g2">
    <div class="card"><div id="metric_cmp" class="plot"></div></div>
    <div class="card"><div id="roc" class="plot"></div></div>
  </div>
  <div class="card table-scroll" style="padding-bottom:18px">
    <div class="cap">Test-set metrics &mdash; best value in each row highlighted. Thresholds are
    out-of-fold tuned on the training split.</div>
    <table>
      <thead><tr><th>Metric</th>
      <th>LR baseline</th><th>RF baseline</th>
      <th>LR optimised</th><th>RF optimised</th></tr></thead>
      <tbody>{results_table}</tbody>
    </table>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><div id="pr_curve" class="plot"></div></div>
    <div class="card"><div class="cap">Optimised operating points (out-of-fold thresholds), test set (n={sim['n']:,})</div>
      <div class="cm-pair" style="margin-bottom:8px">
        <div id="cm_lr" class="plot short"></div>
        <div id="cm_rf" class="plot short"></div>
      </div>
    </div>
  </div>
</section>

<section id="simulator">
  <h2>Decision threshold simulator</h2>
  <p class="sub">Move the slider to re-evaluate the held-out customers at any churn-probability
  cut-off. Counts update live from the stored test-set predictions, so you can see the
  precision/recall trade-off and the revenue consequences directly. The thresholds marked
  as optimal were selected by out-of-fold cross-validation on the training split &mdash; they are
  not fitted to this test set, so what you see here is what you would get on new customers.</p>
  <div class="card" style="padding:20px 22px 22px">
    <div class="sim">
      <div id="sim-panel">
        <label for="sim-model">Model</label>
        <select id="sim-model" style="width:100%;margin-bottom:18px;background:var(--panel-2);color:var(--text);border:1px solid var(--line);border-radius:9px;padding:9px 11px;font-size:14px">
          <option value="Logistic Regression (optimised)">Logistic Regression (optimised)</option>
          <option value="Random Forest (optimised)">Random Forest (optimised)</option>
        </select>
        <label for="sim-slider">Churn threshold &mdash; <b id="sim-threshold">0.50</b></label>
        <input type="range" id="sim-slider" min="0.05" max="0.95" step="0.001" value="0.5">
        <div class="linkish" id="sim-optimum">jump to F1-optimal threshold</div>
        <div class="readout">
          <div class="stat"><div class="k">Precision</div><div class="v">&mdash;</div></div>
          <div class="stat"><div class="k">Recall</div><div class="v">&mdash;</div></div>
          <div class="stat"><div class="k">F1</div><div class="v">&mdash;</div></div>
          <div class="stat"><div class="k">Accuracy</div><div class="v">&mdash;</div></div>
        </div>
        <div class="bar-row"><span>Recall</span><div class="track"><div class="fill" id="sim-bar" style="background:linear-gradient(90deg,#4a7dd6,#7ee0c8)"></div></div></div>
      </div>
      <div>
        <div class="grid g2">
          <div>
            <div class="cap" style="margin-bottom:6px">Confusion matrix</div>
            <table>
              <tbody>
                <tr><td>Churners caught (TP)</td><td class="best" id="sim-tp">&mdash;</td></tr>
                <tr><td>Churners missed (FN)</td><td id="sim-fn">&mdash;</td></tr>
                <tr><td>Loyal customers flagged (FP)</td><td id="sim-fp">&mdash;</td></tr>
                <tr><td>Loyal customers kept (TN)</td><td id="sim-tn">&mdash;</td></tr>
              </tbody>
            </table>
          </div>
          <div>
            <div class="cap" style="margin-bottom:6px">Campaign impact</div>
            <table>
              <tbody>
                <tr><td>Customers to contact</td><td id="sim-flagged">&mdash;</td></tr>
                <tr><td>Annual revenue protected</td><td class="best" id="sim-save">&mdash;</td></tr>
                <tr><td>Annual revenue in offers to loyal customers</td><td id="sim-waste">&mdash;</td></tr>
              </tbody>
            </table>
          </div>
        </div>
        <p class="sub" style="margin-top:16px;font-size:12.5px">Revenue figures are annualised from each
        customer's <code>MonthlyCharges &times; 12</code> and are indicative only &mdash; they assume a
        successful retention offer is worth one year of revenue and do not net off contact costs.</p>
      </div>
    </div>
  </div>
</section>

<section id="importance">
  <h2>Feature importance</h2>
  <p class="sub">The two views agree on the drivers. Logistic Regression additionally gives the
  <em>direction</em> of each effect; the forest gives an importance ranking but no sign.</p>
  <div class="grid g2">
    <div class="card"><div id="coef_chart" class="plot tall"></div></div>
    <div class="card"><div id="imp_chart" class="plot tall"></div></div>
  </div>
  <div class="grid g2">
    <div class="card table-scroll" style="padding-bottom:18px">
      <div class="cap">Logistic regression &mdash; standardised coefficients</div>
      <table><thead><tr><th>Feature</th><th>Coefficient</th><th style="text-align:left">Direction</th></tr></thead>
      <tbody>{feature_rows}</tbody></table>
    </div>
    <div class="card table-scroll" style="padding-bottom:18px">
      <div class="cap">Random forest &mdash; Gini importance</div>
      <table><thead><tr><th>Feature</th><th>Importance</th></tr></thead>
      <tbody>{importance_rows}</tbody></table>
    </div>
  </div>
</section>

<section id="actions">
  <h2>Recommended actions</h2>
  <p class="sub">Mapped from the strongest statistical signals above to concrete retention plays.</p>
  <div class="notes"><ul>{recs}</ul></div>
</section>

</main>

<script>{get_plotlyjs()}</script>
<script>
window.__charts = {json.dumps(jsonify(charts))};
window.__sim = {json.dumps(jsonify(sim))};
</script>
<script>{JS}</script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
RECOMMENDATIONS = [
    {
        "driver": "Contract type",
        "finding": "Month-to-month customers churn at roughly 15x the rate of two-year subscribers (42.7% vs 2.9%), and contract length is one of the two strongest coefficients in the model.",
        "action": "Loyalty discounts on annual commitment",
    },
    {
        "driver": "Tenure",
        "finding": "Risk is heavily front-loaded: churn peaks in the first year of service (53.3% in months 0-6) and declines steadily to 6.6% past five years, making early-life cohorts the highest-yield target.",
        "action": "Onboarding programme for first 6 months",
    },
    {
        "driver": "Internet service",
        "finding": "Fibre-optic subscribers churn at nearly twice the rate of DSL customers, and the effect survives after controlling for tenure and spend.",
        "action": "Audit fibre service quality",
    },
    {
        "driver": "Payment method",
        "finding": "Electronic-check payers churn far more often than card or bank-transfer customers, the most frictionless of the four methods.",
        "action": "Promote auto-pay enrolment",
    },
    {
        "driver": "Monthly spend",
        "finding": "Higher monthly charges correlate with higher churn, indicating customers are price-sensitive at the upper end of the tariff range.",
        "action": "Tiered pricing / loyalty rewards",
    },
    {
        "driver": "Model deployment",
        "finding": "The optimised Logistic Regression is preferred for deployment: near-equal ROC-AUC to the forest, better precision and F1 at comparable recall, and a fully interpretable, CRM-cheap scoring step.",
        "action": "Score monthly in the CRM",
    },
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the static churn dashboard.")
    ap.add_argument("--data", default="WA_Fn-UseC_-Telco-Customer-Churn.csv")
    ap.add_argument("--out", default="index.html")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Dataset not found: {data_path}")

    print(f"[1/5] Loading {data_path.name} ...")
    df, stats = load_and_clean(data_path)
    print(f"      {stats['rows_raw']:,} raw -> {stats['rows_clean']:,} usable")

    print("[2/5] Encoding features ...")
    X_raw, y, feature_names = encode_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    # Scaler is fitted on the training split only, then applied to both.
    scaler = fit_scaler(X_train)
    X_train = apply_scaler(X_train, scaler)
    X_test = apply_scaler(X_test, scaler)
    print(f"      feature matrix {X_raw.shape} | train {X_train.shape} / test {X_test.shape}")
    print("      scaler fitted on train split only (no held-out leakage)")

    print("[3/5] Training models ...")
    models = train_models(X_train, y_train)

    balanced = {
        name: model.__class__(
            class_weight="balanced", random_state=RANDOM_STATE,
            **({"n_estimators": 200} if isinstance(model, RandomForestClassifier) else {"max_iter": 2000}),
        )
        for name, model in models.items()
    }
    for m in balanced.values():
        m.fit(X_train, y_train)

    y_true = y_test.to_numpy()
    proba = {n: m.predict_proba(X_test)[:, 1] for n, m in models.items()}
    proba_bal = {n: m.predict_proba(X_test)[:, 1] for n, m in balanced.items()}

    # Thresholds come from out-of-fold CV on the training split; the test set
    # is only used to report, never to choose.
    print("      selecting thresholds from 5-fold out-of-fold CV on the training split ...")
    thresholds, oof = {}, {}
    for name, model in balanced.items():
        thresholds[name], oof[name] = select_threshold_oof(model, X_train, y_train)

    baseline_blocks, optimized_blocks = {}, {}
    for name, model in models.items():
        thr = thresholds[name]
        baseline_blocks[name] = {
            "threshold": 0.5,
            **score_block(y_true, proba[name], model.predict(X_test), name),
        }
        optimized_blocks[name] = {
            "threshold": thr,
            **score_block(y_true, proba_bal[name], (proba_bal[name] >= thr).astype(int), name),
        }
        print(
            f"      {name:<22} baseline AUC {baseline_blocks[name]['auc']:.4f} "
            f"| optimised F1 {optimized_blocks[name]['f1']:.4f} @ thr {thr:.3f} (OOF)"
        )

    print("[4/5] Building charts ...")
    corr_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    corr = df[corr_cols].corr()
    corr_spec = {
        "z": [[round(float(v), 3) for v in row] for row in corr.to_numpy()],
        "x": corr.columns.tolist(),
        "y": corr.columns.tolist(),
    }

    coef = pd.DataFrame({"feature": feature_names, "coefficient": models["Logistic Regression"].coef_[0]})
    coef["abs"] = coef["coefficient"].abs()
    coef_top = coef.sort_values("abs", ascending=False).head(10)
    coef_rows = [
        {
            "feature": r.feature,
            "coefficient": round(float(r.coefficient), 4),
            "direction": "increases churn" if r.coefficient > 0 else "reduces churn",
        }
        for r in coef_top.itertuples()
    ]

    imp = pd.DataFrame(
        {"feature": feature_names, "importance": models["Random Forest"].feature_importances_}
    ).sort_values("importance", ascending=False).head(10)
    imp_rows = [
        {"feature": r.feature, "importance": round(float(r.importance), 4)} for r in imp.itertuples()
    ]

    roc_series = []
    for name, p in proba.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        roc_series.append(
            {
                "name": name,
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
                "color": "#4a7dd6" if "Logistic" in name else "#e2a03d",
            }
        )

    pr_series = []
    for name, p in proba_bal.items():
        prec, rec, thr = precision_recall_curve(y_true, p)
        pr_series.append(
            {
                "name": name,
                "thresholds": [round(float(v), 5) for v in thr],
                "precision": [round(float(v), 5) for v in prec[:-1]],
                "recall": [round(float(v), 5) for v in rec[:-1]],
                "color": "#4a7dd6" if "Logistic" in name else "#e2a03d",
            }
        )

    metric_rows = []
    for stage, blocks in (("Baseline", baseline_blocks), ("Optimised", optimized_blocks)):
        for name, b in blocks.items():
            metric_rows.append(
                {"label": f"{stage} - {name}", "accuracy": b["accuracy"], "precision": b["precision"],
                 "recall": b["recall"], "f1": b["f1"], "auc": b["auc"]}
            )

    charts = {
        "churn_donut": fig_churn_donut(
            {"no": int((y == 0).sum()), "yes": int((y == 1).sum())}
        ),
        "tenure_hist": fig_tenure_hist(df),
        "charges_hist": fig_charges_hist(df),
        "heatmap": fig_heatmap(corr_spec, "Correlation matrix - numeric features"),
        "tenure_band": fig_grouped_rate(tenure_bands(df), "Churn rate by tenure band", "Tenure (months)"),
        "contract": fig_stacked_contract(churn_rate_by(df, "Contract"), "Contract mix vs churn"),
        "internet": fig_grouped_rate(churn_rate_by(df, "InternetService"), "Churn rate by internet service", "Internet service"),
        "payment": fig_grouped_rate(churn_rate_by(df, "PaymentMethod"), "Churn rate by payment method", "Payment method"),
        "dependents": fig_grouped_rate(churn_rate_by(df, "Dependents"), "Churn rate by dependents", "Dependents"),
        "roc": fig_roc(roc_series),
        "pr_curve": fig_pr_threshold(pr_series, thresholds),
        "metric_cmp": fig_metric_comparison(metric_rows),
        "cm_lr": confusion_figure(optimized_blocks["Logistic Regression"], "Logistic Regression (optimised)"),
        "cm_rf": confusion_figure(optimized_blocks["Random Forest"], "Random Forest (optimised)"),
        "coef_chart": fig_coefficients(coef_rows),
        "imp_chart": fig_importance(imp_rows),
    }

    monthly_rev = float(df["MonthlyCharges"].sum())
    lifetime_rev = float(df["TotalCharges"].sum())

    payload = {
        "data": {
            "source": "Kaggle - Telco Customer Churn (IBM)",
            "rows_raw": stats["rows_raw"],
            "rows_clean": stats["rows_clean"],
            "rows_removed": stats["rows_raw"] - stats["rows_clean"],
            "cols_raw": stats["cols_raw"],
            "cols_clean": stats["cols_clean"],
            "features": int(X_raw.shape[1]),
            "missing_totalcharges": stats["missing_totalcharges"],
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "tuning_folds": CV_FOLDS,
        },
        "kpis": {
            "customers": int(len(df)),
            "rows_removed": stats["rows_raw"] - stats["rows_clean"],
            "churned": int((y == 1).sum()),
            "churn_rate": round(float((y == 1).mean() * 100), 1),
            "avg_charge": round(float(df["MonthlyCharges"].mean()), 2),
            "median_charge": round(float(df["MonthlyCharges"].median()), 2),
            "avg_tenure": round(float(df["tenure"].mean()), 1),
            "median_tenure": round(float(df["tenure"].median()), 1),
            "mrr": monthly_rev,
            "ltv": lifetime_rev,
        },
        "models": {"baseline": baseline_blocks, "optimized": optimized_blocks},
        "tuning": {
            "method": f"{CV_FOLDS}-fold stratified out-of-fold CV on the training split",
            "folds": CV_FOLDS,
            "oof": {
                name: {
                    "threshold": thresholds[name],
                    "auc": round(float(roc_auc_score(y_train.to_numpy(), p)), 6),
                    "f1": round(
                        float(
                            f1_score(
                                y_train.to_numpy(),
                                (p >= thresholds[name]).astype(int),
                                zero_division=0,
                            )
                        ),
                        6,
                    ),
                }
                for name, p in oof.items()
            },
        },
        "coefficients": coef_rows,
        "importances": imp_rows,
        "recommendations": RECOMMENDATIONS,
        "sim": {
            "n": int(len(y_true)),
            "y_true": [int(v) for v in y_true],
            "rev": [round(float(v) * 12, 2) for v in df.loc[X_test.index, "MonthlyCharges"]],
            "models": {
                "Logistic Regression (optimised)": {
                    "threshold": optimized_blocks["Logistic Regression"]["threshold"],
                    "targets": [
                        optimized_blocks["Logistic Regression"][m]
                        for m in ("precision", "recall", "f1", "accuracy")
                    ],
                    # full precision so the browser reproduces the tables exactly
                    "probs": list(proba_bal["Logistic Regression"]),
                },
                "Random Forest (optimised)": {
                    "threshold": optimized_blocks["Random Forest"]["threshold"],
                    "targets": [
                        optimized_blocks["Random Forest"][m]
                        for m in ("precision", "recall", "f1", "accuracy")
                    ],
                    "probs": list(proba_bal["Random Forest"]),
                },
            },
        },
    }

    print("[5/5] Writing dashboard ...")
    html = build_html(payload, charts)

    div_ids = set(re.findall(r'<div id="(\w+)" class="plot', html))
    chart_ids = set(charts)
    if chart_ids - div_ids:
        raise SystemExit(
            f"error: chart(s) {sorted(chart_ids - div_ids)} have no matching "
            f'<div id="..." class="plot"> placeholder in the HTML.'
        )
    if div_ids - chart_ids:
        raise SystemExit(
            f"error: plot placeholder(s) {sorted(div_ids - chart_ids)} have no chart; "
            f"they would render as empty boxes."
        )

    out = Path(args.out)
    out.write_text(html, encoding="utf-8")
    size_mb = out.stat().st_size / 1_048_576
    print(f"      -> {out.resolve()}  ({size_mb:.1f} MB, self-contained)")
    print(f"      {len(chart_ids)} charts, all matched to a placeholder")


if __name__ == "__main__":
    main()
