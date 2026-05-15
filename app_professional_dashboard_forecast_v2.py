from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.ensemble import IsolationForest, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# CONFIG
# ============================================================

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Astana Real Estate Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISTRICT_CANDIDATES = [
    "astana_district_model_table_v3_from_v10_asof_2026_05_01.csv",
    "astana_district_model_table_v2_from_v10.csv",
    "astana_district_model_table_v2_from_v9.csv",
]

OBJECT_CANDIDATES = [
    "astana_v10_combined_real_plus_synthetic_2026_04_asof_2026_05_01.csv",
    "astana_v9_combined_real_plus_synthetic_2026_03.csv",
]

MARKET_CANDIDATES = [
    "astana_v10_market_extension_summary_asof_2026_05_01.csv",
    "astana_v9_market_extension_summary.csv",
]


# ============================================================
# STYLE
# ============================================================

def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #0f172a;
            --bg-card: rgba(15, 23, 42, 0.88);
            --bg-soft: rgba(30, 41, 59, 0.72);
            --border-soft: rgba(148, 163, 184, 0.22);
            --text-main: #e5e7eb;
            --text-muted: #94a3b8;
            --accent: #38bdf8;
            --accent-2: #22c55e;
            --warn: #f59e0b;
            --danger: #ef4444;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(56, 189, 248, 0.12), transparent 34%),
                radial-gradient(circle at top right, rgba(34, 197, 94, 0.10), transparent 26%),
                linear-gradient(135deg, #020617 0%, #0f172a 45%, #111827 100%);
            color: var(--text-main);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(15,23,42,0.96), rgba(2,6,23,0.96));
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }

        div[data-testid="stSidebarContent"] {
            padding-top: 1.5rem;
        }

        .hero {
            padding: 1.6rem 1.8rem;
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 24px;
            background:
                linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(30, 41, 59, 0.76)),
                radial-gradient(circle at top right, rgba(56,189,248,0.20), transparent 38%);
            box-shadow: 0 24px 80px rgba(0,0,0,0.30);
            margin-bottom: 1.2rem;
        }

        .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.35rem;
            color: #f8fafc;
        }

        .hero-subtitle {
            color: #cbd5e1;
            font-size: 1.02rem;
            line-height: 1.55;
            max-width: 980px;
        }

        .badge-row {
            margin-top: 1rem;
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
        }

        .badge {
            padding: 0.38rem 0.68rem;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.11);
            border: 1px solid rgba(56, 189, 248, 0.22);
            color: #bae6fd;
            font-size: 0.78rem;
            font-weight: 650;
        }

        .section-title {
            font-size: 1.24rem;
            font-weight: 750;
            color: #f8fafc;
            margin: 1.0rem 0 0.5rem 0;
            letter-spacing: -0.02em;
        }

        .section-note {
            color: #94a3b8;
            font-size: 0.92rem;
            margin-bottom: 0.7rem;
        }

        .metric-card {
            padding: 1.05rem 1.1rem;
            border-radius: 20px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: linear-gradient(180deg, rgba(30, 41, 59, 0.74), rgba(15, 23, 42, 0.82));
            box-shadow: 0 12px 30px rgba(0,0,0,0.18);
            min-height: 112px;
        }

        .metric-label {
            color: #94a3b8;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
        }

        .metric-value {
            color: #f8fafc;
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin-bottom: 0.2rem;
        }

        .metric-caption {
            color: #cbd5e1;
            font-size: 0.82rem;
        }

        .soft-card {
            padding: 1.1rem 1.2rem;
            border-radius: 22px;
            border: 1px solid rgba(148, 163, 184, 0.17);
            background: rgba(15, 23, 42, 0.66);
            box-shadow: 0 14px 36px rgba(0,0,0,0.18);
            margin-bottom: 1rem;
        }

        .status-ok {
            color: #86efac;
            font-weight: 700;
        }

        .status-warn {
            color: #fbbf24;
            font-weight: 700;
        }

        .small-muted {
            color: #94a3b8;
            font-size: 0.86rem;
        }

        .dataframe {
            border-radius: 14px;
        }

        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.56);
            border: 1px solid rgba(148, 163, 184, 0.16);
            padding: 1rem;
            border-radius: 18px;
        }

        div[data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 800;
        }

        div[data-testid="stMetricLabel"] {
            color: #94a3b8;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.4rem 0.9rem;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.16);
        }

        hr {
            border: none;
            border-top: 1px solid rgba(148, 163, 184, 0.15);
            margin: 1.2rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(title: str, subtitle: str, badges=None):
    badges = badges or []
    badge_html = "".join([f'<span class="badge">{b}</span>' for b in badges])
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            <div class="badge-row">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, note: str | None = None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def metric_card(label: str, value, caption: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def soft_card(html: str):
    st.markdown(f'<div class="soft-card">{html}</div>', unsafe_allow_html=True)


def fmt_int(x):
    try:
        if pd.isna(x):
            return "—"
        return f"{int(round(float(x))):,}".replace(",", " ")
    except Exception:
        return "—"


def fmt_pct(x, digits=2):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{digits}f}%"
    except Exception:
        return "—"


def fmt_float(x, digits=3):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{digits}f}"
    except Exception:
        return "—"

def safe_dense_rank(series: pd.Series, ascending: bool = False) -> pd.Series:
    """
    Dense rank with protection against NaN/inf.
    Returns pandas nullable integer Int64, so missing ranks do not crash the app.
    """
    s = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if s.notna().sum() == 0:
        return pd.Series(pd.array([pd.NA] * len(s), dtype="Int64"), index=s.index)
    ranks = s.rank(ascending=ascending, method="dense")
    return ranks.astype("Int64")



def status_badge(ok: bool, label: str):
    cls = "status-ok" if ok else "status-warn"
    text = "loaded" if ok else "missing"
    return f'<span class="{cls}">{label}: {text}</span>'


def apply_plotly_theme(fig, height=430):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)",
        font=dict(color="#e5e7eb", family="Arial"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
    )
    return fig


def plot_line(df, x, y, title, labels=None, markers=True, height=430):
    fig = px.line(df, x=x, y=y, markers=markers, title=title, labels=labels or {})
    return apply_plotly_theme(fig, height=height)


def plot_bar(df, x, y, title, labels=None, orientation="v", height=430):
    fig = px.bar(df, x=x, y=y, title=title, labels=labels or {}, orientation=orientation)
    return apply_plotly_theme(fig, height=height)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_csv_any(candidates):
    for name in candidates:
        path = BASE / name
        if path.exists():
            df = pd.read_csv(path)
            df.attrs["source_name"] = name
            return df
    return None


@st.cache_data(show_spinner=False)
def load_json(name: str):
    path = BASE / name
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data(show_spinner=False)
def load_all_data():
    district_df = load_csv_any(DISTRICT_CANDIDATES)
    object_df = load_csv_any(OBJECT_CANDIDATES)
    market_df = load_csv_any(MARKET_CANDIDATES)
    return district_df, object_df, market_df


# ============================================================
# ML HELPERS
# ============================================================

def coerce_datetime_and_expand(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt_cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_datetime64tz_dtype(s):
            dt_cols.append(c)
            continue

        if s.dtype == "object":
            sample = s.dropna().astype(str).head(20)
            if len(sample) > 0:
                parsed = pd.to_datetime(sample, errors="coerce")
                if parsed.notna().mean() >= 0.8:
                    df[c] = pd.to_datetime(df[c], errors="coerce")
                    dt_cols.append(c)

    for c in dt_cols:
        df[c] = pd.to_datetime(df[c], errors="coerce")
        df[c + "_year"] = df[c].dt.year
        df[c + "_month"] = df[c].dt.month
        df[c + "_quarter"] = df[c].dt.quarter
        df[c + "_ordinal"] = df[c].map(lambda v: v.toordinal() if pd.notnull(v) else np.nan)

    df = df.drop(columns=dt_cols, errors="ignore")
    return df


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def prepare_catboost_xy(df: pd.DataFrame, target: str, drop_cols=None):
    drop_cols = drop_cols or []
    work = df.copy()
    work = coerce_datetime_and_expand(work)

    drop_all = [target] + [c for c in drop_cols if c in work.columns]
    X = work.drop(columns=[c for c in drop_all if c in work.columns], errors="ignore").copy()
    y = work[target].copy()

    cat_cols = [c for c in X.columns if str(X[c].dtype) in ("object", "category", "bool")]
    for c in cat_cols:
        X[c] = X[c].astype(str).fillna("NA")

    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    return X, y, cat_cols


def align_to_model_features(X: pd.DataFrame, model):
    try:
        names = list(model.feature_names_)
        if names:
            return X.reindex(columns=names)
    except Exception:
        return X
    return X


def prepare_object_work(df: pd.DataFrame):
    work = df.copy()

    if "district" not in work.columns and "district_std" in work.columns:
        work["district"] = work["district_std"]

    if "price_per_m2_kzt" not in work.columns and "synthetic_price_per_m2_kzt" in work.columns:
        work["price_per_m2_kzt"] = work["synthetic_price_per_m2_kzt"]

    if "price_kzt" not in work.columns and "synthetic_price_kzt" in work.columns:
        work["price_kzt"] = work["synthetic_price_kzt"]

    return work


@st.cache_resource(show_spinner=False)
def train_district_regressor_cached(df: pd.DataFrame, horizon_col: str):
    return train_district_regressor(df, horizon_col)


def train_district_regressor(df: pd.DataFrame, horizon_col: str):
    work = df.copy()
    work["month"] = pd.to_datetime(work["month"], errors="coerce")
    work = work.dropna(subset=["month", horizon_col]).sort_values(["month", "district"]).reset_index(drop=True)

    unique_months = sorted(work["month"].dropna().unique())
    if len(unique_months) >= 4:
        split_date = unique_months[-4]
        train = work[work["month"] < split_date].copy()
        test = work[work["month"] >= split_date].copy()
    else:
        split_date = work["month"].quantile(0.8)
        train = work[work["month"] <= split_date].copy()
        test = work[work["month"] > split_date].copy()

    drop_extra = ["target_growth_1m", "target_growth_3m", "target_growth_6m", "target_up_3m"]
    X_train, y_train, cat_cols = prepare_catboost_xy(train, horizon_col, drop_cols=drop_extra)
    X_test, y_test, _ = prepare_catboost_xy(test, horizon_col, drop_cols=drop_extra)
    X_test = X_test.reindex(columns=X_train.columns)

    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols if c in X_train.columns]

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=42,
        verbose=False,
    )
    model.fit(X_train, y_train, cat_features=cat_idx)

    pred = model.predict(X_test)

    metrics = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_start": str(train["month"].min().date()) if len(train) else None,
        "train_end": str(train["month"].max().date()) if len(train) else None,
        "test_start": str(test["month"].min().date()) if len(test) else None,
        "test_end": str(test["month"].max().date()) if len(test) else None,
        "rmse": rmse(y_test, pred),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)) if len(test) > 1 else np.nan,
        "directional_accuracy": float(np.mean((pred > 0) == (y_test.values > 0))) if len(test) else np.nan,
    }

    out = test[["district", "month", "district_price_per_m2", horizon_col]].copy()
    out["pred_log_growth"] = pred
    out["actual_growth_pct"] = (np.exp(out[horizon_col]) - 1.0) * 100.0
    out["pred_growth_pct"] = (np.exp(out["pred_log_growth"]) - 1.0) * 100.0

    return model, metrics, out, train, test, cat_cols


@st.cache_resource(show_spinner=False)
def train_district_classifier_cached(df: pd.DataFrame):
    return train_district_classifier(df)


def train_district_classifier(df: pd.DataFrame):
    work = df.copy()
    work["month"] = pd.to_datetime(work["month"], errors="coerce")
    work = work.dropna(subset=["month", "target_up_3m"]).sort_values(["month", "district"]).reset_index(drop=True)

    unique_months = sorted(work["month"].dropna().unique())
    if len(unique_months) >= 4:
        split_date = unique_months[-4]
        train = work[work["month"] < split_date].copy()
        test = work[work["month"] >= split_date].copy()
    else:
        split_date = work["month"].quantile(0.8)
        train = work[work["month"] <= split_date].copy()
        test = work[work["month"] > split_date].copy()

    drop_extra = ["target_growth_1m", "target_growth_3m", "target_growth_6m", "target_up_3m"]
    X_train, y_train, cat_cols = prepare_catboost_xy(train, "target_up_3m", drop_cols=drop_extra)
    X_test, y_test, _ = prepare_catboost_xy(test, "target_up_3m", drop_cols=drop_extra)
    X_test = X_test.reindex(columns=X_train.columns)

    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols if c in X_train.columns]

    model = CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        verbose=False,
    )
    model.fit(X_train, y_train, cat_features=cat_idx)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, proba)) if len(np.unique(y_test)) > 1 else np.nan,
        "test_rows": int(len(test)),
    }

    out = test[["district", "month"]].copy()
    out["actual_up_3m"] = y_test.values
    out["prob_up_3m"] = proba
    out["pred_up_3m"] = pred

    return model, metrics, out


def make_district_forecast(df: pd.DataFrame, reg_model, clf_model, horizon_col: str, months_ahead: int):
    work = df.copy()
    work["month"] = pd.to_datetime(work["month"], errors="coerce")
    latest = work["month"].max()
    current = work[work["month"] == latest].copy()

    drop_extra = ["target_growth_1m", "target_growth_3m", "target_growth_6m", "target_up_3m"]
    X_current, _, _ = prepare_catboost_xy(current.assign(dummy=0), "dummy", drop_cols=drop_extra + ["dummy"])
    X_current_reg = align_to_model_features(X_current, reg_model)
    X_current_clf = align_to_model_features(X_current, clf_model)

    pred_log = reg_model.predict(X_current_reg)
    prob_up = clf_model.predict_proba(X_current_clf)[:, 1]

    current["pred_growth_log"] = pred_log
    current["pred_growth_pct"] = (np.exp(pred_log) - 1.0) * 100.0
    current["pred_price_per_m2"] = current["district_price_per_m2"] * np.exp(pred_log)
    current["prob_up_3m"] = prob_up
    current["relative_strength"] = current["pred_growth_pct"] - current["pred_growth_pct"].mean()

    if "district_roll_std_3" in current.columns:
        current["risk_score"] = current["district_roll_std_3"].fillna(current["district_roll_std_3"].median()).fillna(0)
    else:
        current["risk_score"] = 0.0

    current["investment_score"] = (
        0.45 * current["pred_growth_pct"]
        + 20.0 * current["prob_up_3m"]
        + 0.20 * current["relative_strength"]
        - 0.15 * current["risk_score"]
    )
    current["rank"] = safe_dense_rank(current["investment_score"], ascending=False)
    current["forecast_month"] = current["month"] + pd.DateOffset(months=months_ahead)

    return current[
        [
            "district",
            "month",
            "forecast_month",
            "district_price_per_m2",
            "pred_growth_pct",
            "pred_price_per_m2",
            "prob_up_3m",
            "relative_strength",
            "investment_score",
            "rank",
        ]
    ].sort_values("rank")


@st.cache_resource(show_spinner=False)
def train_object_valuation_model_cached(df: pd.DataFrame):
    return train_object_valuation_model(df)


def train_object_valuation_model(df: pd.DataFrame):
    work = prepare_object_work(df)
    target = "price_per_m2_kzt"

    keep = [
        "listing_id",
        "district_std",
        "district",
        "rooms",
        "area_m2",
        "living_area_m2",
        "kitchen_area_m2",
        "floor",
        "total_floors",
        "floor_ratio",
        "house_type",
        "year_built",
        "ceiling_height",
        "condition",
        "bathroom",
        "parking",
        "furniture",
        "has_residential_complex",
        "is_penthouse_or_top",
        "is_newer_2020_plus",
        "quality_flag_any",
        "snapshot_date",
        "month",
        "data_layer",
        target,
        "price_kzt",
    ]
    keep = [c for c in keep if c in work.columns]
    work = work[keep].dropna(subset=[target]).copy()

    if "data_layer" in work.columns:
        real_mask = work["data_layer"].astype(str).str.contains("REAL", case=False, na=False)
        train = work.copy()
        test = work[real_mask].copy()
        if len(test) < 500:
            train, test = train_test_split(work, test_size=0.2, random_state=42)
    else:
        train, test = train_test_split(work, test_size=0.2, random_state=42)

    X_train, y_train, cat_cols = prepare_catboost_xy(train, target, drop_cols=["price_kzt"])
    X_test, y_test, _ = prepare_catboost_xy(test, target, drop_cols=["price_kzt"])
    X_test = X_test.reindex(columns=X_train.columns)

    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols if c in X_train.columns]

    model = CatBoostRegressor(
        iterations=700,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=42,
        verbose=False,
    )
    model.fit(X_train, y_train, cat_features=cat_idx)

    pred = model.predict(X_test)

    metrics = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "rmse": rmse(y_test, pred),
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)) if len(test) > 1 else np.nan,
        "mape_pct": float(np.mean(np.abs((y_test - pred) / y_test)) * 100.0),
    }

    test_out = test.copy()
    test_out["pred_price_per_m2_kzt"] = pred

    if "price_kzt" in test_out.columns and "area_m2" in test_out.columns:
        test_out["pred_price_kzt"] = test_out["pred_price_per_m2_kzt"] * test_out["area_m2"]
        test_out["undervaluation_pct"] = (
            (test_out["pred_price_per_m2_kzt"] - test_out["price_per_m2_kzt"])
            / test_out["pred_price_per_m2_kzt"]
            * 100.0
        )

    return model, metrics, test_out, list(X_train.columns)


@st.cache_resource(show_spinner=False)
def fit_anomaly_detector_cached(df: pd.DataFrame):
    return fit_anomaly_detector(df)


def fit_anomaly_detector(df: pd.DataFrame):
    work = prepare_object_work(df)
    cols = [c for c in ["price_per_m2_kzt", "area_m2", "rooms", "floor_ratio", "year_built"] if c in work.columns]

    sub = work[cols].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.fillna(sub.median(numeric_only=True))

    model = IsolationForest(
        n_estimators=300,
        contamination=0.03,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(sub)

    score = model.decision_function(sub)
    pred = model.predict(sub)

    out = work.copy()
    out["anomaly_score"] = score
    out["anomaly_flag"] = (pred == -1).astype(int)

    return model, out




# ============================================================
# FORECAST ENGINE V2: panel time-series features + model comparison
# ============================================================

def _safe_log_price(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    values = values.where(values > 0)
    return np.log(values)


def build_district_panel_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds leakage-safe panel time-series features for district-level forecasting.
    Features use only current and past information; targets use future log growth.
    """
    required = {"month", "district", "district_price_per_m2"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"District dataset is missing required columns: {sorted(missing)}")

    work = df.copy()
    work["month"] = pd.to_datetime(work["month"], errors="coerce")
    work["district"] = work["district"].astype(str)
    work["district_price_per_m2"] = pd.to_numeric(work["district_price_per_m2"], errors="coerce")

    work = (
        work.dropna(subset=["month", "district", "district_price_per_m2"])
        .sort_values(["district", "month"])
        .reset_index(drop=True)
    )

    work["price_log"] = _safe_log_price(work["district_price_per_m2"])

    g = work.groupby("district", group_keys=False)

    # Calendar features
    work["month_num"] = work["month"].dt.month
    work["quarter"] = work["month"].dt.quarter
    work["year"] = work["month"].dt.year
    work["month_ordinal"] = work["month"].map(lambda v: v.toordinal() if pd.notnull(v) else np.nan)

    # District time index
    work["district_time_idx"] = g.cumcount()

    # Lagged price and log-price features
    for lag in [1, 2, 3, 6, 12]:
        work[f"price_lag_{lag}"] = g["district_price_per_m2"].shift(lag)
        work[f"log_price_lag_{lag}"] = g["price_log"].shift(lag)

    # Growth features
    work["growth_1m"] = g["price_log"].diff(1)
    for lag in [1, 2, 3, 6, 12]:
        work[f"growth_lag_{lag}"] = g["growth_1m"].shift(lag)

    # Rolling statistics. Shift(1) prevents using the current observation twice.
    for win in [3, 6, 12]:
        work[f"rolling_price_mean_{win}"] = g["district_price_per_m2"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=2).mean()
        )
        work[f"rolling_price_std_{win}"] = g["district_price_per_m2"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=2).std()
        )
        work[f"rolling_growth_mean_{win}"] = g["growth_1m"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=2).mean()
        )
        work[f"rolling_growth_std_{win}"] = g["growth_1m"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=2).std()
        )

    # Momentum and acceleration
    work["momentum_3m"] = work["price_log"] - work["log_price_lag_3"]
    work["momentum_6m"] = work["price_log"] - work["log_price_lag_6"]
    work["momentum_12m"] = work["price_log"] - work["log_price_lag_12"]
    work["growth_acceleration"] = work["growth_lag_1"] - work["growth_lag_3"]

    # Market-relative features
    market = (
        work.groupby("month", as_index=False)
        .agg(
            market_price_mean=("district_price_per_m2", "mean"),
            market_price_median=("district_price_per_m2", "median"),
            market_price_std=("district_price_per_m2", "std"),
            market_district_count=("district", "nunique"),
        )
        .sort_values("month")
    )
    market["market_log_price"] = _safe_log_price(market["market_price_mean"])
    market["market_growth_1m"] = market["market_log_price"].diff(1)

    work = work.merge(market, on="month", how="left")
    work["relative_price_to_market"] = work["district_price_per_m2"] / work["market_price_mean"] - 1.0
    work["relative_growth_to_market"] = work["growth_1m"] - work["market_growth_1m"]

    # Future targets. Existing target columns are respected if present, but coerced to numeric.
    for h in [1, 3, 6]:
        col = f"target_growth_{h}m"
        calculated = g["price_log"].shift(-h) - work["price_log"]
        if col not in work.columns:
            work[col] = calculated
        else:
            work[col] = pd.to_numeric(work[col], errors="coerce")
            work[col] = work[col].fillna(calculated)

    if "target_up_3m" not in work.columns:
        work["target_up_3m"] = (work["target_growth_3m"] > 0).astype(int)
    else:
        work["target_up_3m"] = pd.to_numeric(work["target_up_3m"], errors="coerce")

    return work


def district_v2_feature_columns(panel: pd.DataFrame) -> list[str]:
    excluded = {
        "month",
        "forecast_month",
        "target_growth_1m",
        "target_growth_3m",
        "target_growth_6m",
        "target_up_3m",
    }

    features = []
    for c in panel.columns:
        if c in excluded:
            continue
        if c.startswith("target_"):
            continue
        if pd.api.types.is_datetime64_any_dtype(panel[c]):
            continue
        features.append(c)

    return features


def _catboost_matrix(df: pd.DataFrame, feature_cols: list[str]):
    X = df[feature_cols].copy()
    cat_cols = [c for c in X.columns if str(X[c].dtype) in ("object", "category", "bool")]
    for c in cat_cols:
        X[c] = X[c].astype(str).fillna("NA")
    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    cat_idx = [X.columns.get_loc(c) for c in cat_cols if c in X.columns]
    return X, cat_idx


def _make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _make_sklearn_pipeline(model, X: pd.DataFrame):
    cat_cols = [c for c in X.columns if str(X[c].dtype) in ("object", "category", "bool")]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def _regression_metrics(y_true, pred_log):
    y_true = np.asarray(y_true, dtype=float)
    pred_log = np.asarray(pred_log, dtype=float)

    out = {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred_log))),
        "MAE": float(mean_absolute_error(y_true, pred_log)),
        "R2": float(r2_score(y_true, pred_log)) if len(y_true) > 1 else np.nan,
        "Direction": float(np.mean((pred_log > 0) == (y_true > 0))) if len(y_true) else np.nan,
    }
    return out


def _baseline_predictions(frame: pd.DataFrame, months_ahead: int):
    zero = np.zeros(len(frame), dtype=float)

    rolling = pd.to_numeric(frame.get("rolling_growth_mean_3", 0), errors="coerce").fillna(0).values
    lag1 = pd.to_numeric(frame.get("growth_lag_1", 0), errors="coerce").fillna(0).values
    mom3 = pd.to_numeric(frame.get("momentum_3m", 0), errors="coerce").fillna(0).values

    return {
        "Naive flat": zero,
        "Rolling mean": rolling * months_ahead,
        "Last momentum": lag1 * months_ahead,
        "3M momentum": mom3 / max(3, 1) * months_ahead,
    }


def _finite_log_preds_array(x) -> np.ndarray:
    """Tree/sklearn models can emit +/-inf on tiny panels; drop those from averaging."""
    a = np.asarray(x, dtype=float)
    a[~np.isfinite(a)] = np.nan
    return a


def _ensemble_log_mean(stack: np.ndarray) -> np.ndarray:
    stack = _finite_log_preds_array(stack)
    out = np.nanmean(stack, axis=1)
    return out


def _clip_log_for_exp(log_growth: np.ndarray, limit: float = 12.0) -> np.ndarray:
    """exp(12) ~ 1.6e5; keeps pct/price columns finite for UI."""
    x = np.asarray(log_growth, dtype=float)
    x = np.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)
    return np.clip(x, -limit, limit)


def train_forecast_engine_v2(df: pd.DataFrame, target_col: str, months_ahead: int):
    panel = build_district_panel_features(df)
    feature_cols = district_v2_feature_columns(panel)

    usable = panel.dropna(subset=[target_col]).copy()
    usable = usable.sort_values(["month", "district"]).reset_index(drop=True)

    unique_months = sorted(usable["month"].dropna().unique())
    if len(unique_months) >= 10:
        test_month_count = min(6, max(3, months_ahead + 1))
        split_date = unique_months[-test_month_count]
        train = usable[usable["month"] < split_date].copy()
        test = usable[usable["month"] >= split_date].copy()
    elif len(unique_months) >= 4:
        split_date = unique_months[-3]
        train = usable[usable["month"] < split_date].copy()
        test = usable[usable["month"] >= split_date].copy()
    else:
        split_date = usable["month"].quantile(0.8)
        train = usable[usable["month"] <= split_date].copy()
        test = usable[usable["month"] > split_date].copy()

    if train.empty or test.empty:
        raise ValueError("Not enough district history for Forecast Engine v2 train/test split.")

    y_train = pd.to_numeric(train[target_col], errors="coerce")
    y_test = pd.to_numeric(test[target_col], errors="coerce")

    train = train.loc[y_train.notna()].copy()
    y_train = y_train.loc[y_train.notna()]
    test = test.loc[y_test.notna()].copy()
    y_test = y_test.loc[y_test.notna()]

    X_train_cb, cat_idx = _catboost_matrix(train, feature_cols)
    X_test_cb, _ = _catboost_matrix(test, feature_cols)
    X_test_cb = X_test_cb.reindex(columns=X_train_cb.columns)

    models = {}
    predictions = {}

    cat_model = CatBoostRegressor(
        iterations=900,
        depth=6,
        learning_rate=0.035,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=42,
        verbose=False,
    )
    cat_model.fit(X_train_cb, y_train, cat_features=cat_idx)
    models["CatBoost TS"] = {"kind": "catboost", "model": cat_model, "feature_cols": feature_cols}
    predictions["CatBoost TS"] = cat_model.predict(X_test_cb)

    X_train = train[feature_cols].copy()
    X_test = test[feature_cols].copy()

    sklearn_candidates = {
        "ExtraTrees TS": ExtraTreesRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "RandomForest TS": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Ridge TS": Ridge(alpha=3.0),
    }

    for name, base_model in sklearn_candidates.items():
        try:
            pipe = _make_sklearn_pipeline(base_model, X_train)
            pipe.fit(X_train, y_train)
            models[name] = {"kind": "sklearn", "model": pipe, "feature_cols": feature_cols}
            predictions[name] = pipe.predict(X_test)
        except Exception:
            # Keep dashboard robust even if a candidate model fails on a local sklearn version.
            pass

    baselines = _baseline_predictions(test, months_ahead)
    all_eval_preds = {**baselines, **predictions}

    ml_pred_stack = np.column_stack([v for v in predictions.values()]) if predictions else None
    if ml_pred_stack is not None:
        all_eval_preds["ML Ensemble"] = _ensemble_log_mean(ml_pred_stack)

    rows = []
    for name, pred in all_eval_preds.items():
        m = _regression_metrics(y_test, pred)
        rows.append(
            {
                "model": name,
                "type": "baseline" if name in baselines else ("ensemble" if name == "ML Ensemble" else "ml"),
                **m,
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)

    # Use the ensemble as final model if available. Otherwise use the best ML model.
    if "ML Ensemble" in all_eval_preds:
        final_name = "ML Ensemble"
        final_test_pred = all_eval_preds["ML Ensemble"]
    else:
        ml_names = [name for name in predictions.keys()]
        if ml_names:
            best_ml = metrics_df[metrics_df["model"].isin(ml_names)].iloc[0]["model"]
            final_name = best_ml
            final_test_pred = predictions[best_ml]
        else:
            final_name = metrics_df.iloc[0]["model"]
            final_test_pred = all_eval_preds[final_name]

    residuals = np.asarray(y_test, dtype=float) - np.asarray(final_test_pred, dtype=float)
    residual_std = float(np.nanstd(residuals)) if len(residuals) else 0.0
    if not np.isfinite(residual_std) or residual_std <= 0:
        residual_std = float(metrics_df.iloc[0]["RMSE"]) if not metrics_df.empty else 0.0

    test_out = test[["district", "month", "district_price_per_m2", target_col]].copy()
    test_out["actual_growth_pct"] = (np.exp(test_out[target_col]) - 1.0) * 100.0
    for name, pred in all_eval_preds.items():
        safe_name = name.replace(" ", "_").replace("-", "_")
        test_out[f"{safe_name}_growth_pct"] = (np.exp(pred) - 1.0) * 100.0

    latest_month = panel["month"].max()
    current = panel[panel["month"] == latest_month].copy().sort_values("district")

    current_predictions = {}
    current_baselines = _baseline_predictions(current, months_ahead)
    for name, pred in current_baselines.items():
        current_predictions[name] = pred

    X_current_cb, _ = _catboost_matrix(current, feature_cols)
    X_current_cb = X_current_cb.reindex(columns=X_train_cb.columns)

    for name, bundle in models.items():
        try:
            if bundle["kind"] == "catboost":
                current_predictions[name] = bundle["model"].predict(X_current_cb)
            else:
                current_predictions[name] = bundle["model"].predict(current[feature_cols])
        except Exception:
            pass

    ml_current_names = [name for name in predictions.keys() if name in current_predictions]
    if ml_current_names:
        current_predictions["ML Ensemble"] = _ensemble_log_mean(
            np.column_stack([current_predictions[name] for name in ml_current_names]),
        )

    if final_name in current_predictions:
        final_current_pred = current_predictions[final_name]
    elif "ML Ensemble" in current_predictions:
        final_current_pred = current_predictions["ML Ensemble"]
        final_name = "ML Ensemble"
    else:
        final_current_pred = next(iter(current_predictions.values()))

    final_current_pred = np.asarray(final_current_pred, dtype=float)
    if not np.all(np.isfinite(final_current_pred)) and "CatBoost TS" in current_predictions:
        cb = np.asarray(current_predictions["CatBoost TS"], dtype=float)
        mask = ~np.isfinite(final_current_pred)
        final_current_pred = np.where(mask, cb, final_current_pred)

    forecast = current[["district", "month", "district_price_per_m2"]].copy()
    forecast["forecast_month"] = forecast["month"] + pd.DateOffset(months=months_ahead)
    forecast["final_model"] = final_name
    forecast["pred_log_growth"] = final_current_pred
    pred_log_ui = _clip_log_for_exp(final_current_pred)
    forecast["pred_growth_pct"] = (np.exp(pred_log_ui) - 1.0) * 100.0
    forecast["pred_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(pred_log_ui)

    z = 1.64
    forecast["lower_growth_pct"] = (np.exp(pred_log_ui - z * residual_std) - 1.0) * 100.0
    forecast["upper_growth_pct"] = (np.exp(pred_log_ui + z * residual_std) - 1.0) * 100.0
    forecast["lower_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(pred_log_ui - z * residual_std)
    forecast["upper_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(pred_log_ui + z * residual_std)

    for name, pred in current_predictions.items():
        safe_name = name.replace(" ", "_").replace("-", "_")
        forecast[f"{safe_name}_growth_pct"] = (np.exp(_clip_log_for_exp(pred)) - 1.0) * 100.0

    # Ranking: use forecast return, probability proxy and uncertainty penalty.
    uncertainty_penalty = (forecast["upper_growth_pct"] - forecast["lower_growth_pct"]).abs()
    forecast["confidence_width_pct"] = uncertainty_penalty
    forecast["investment_score"] = (
        0.70 * forecast["pred_growth_pct"]
        + 0.20 * forecast["pred_growth_pct"].rank(pct=True) * 100.0
        - 0.10 * uncertainty_penalty
    )
    forecast["rank"] = safe_dense_rank(forecast["investment_score"], ascending=False)
    forecast = forecast.sort_values("rank").reset_index(drop=True)

    split_info = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_start": str(train["month"].min().date()) if len(train) else None,
        "train_end": str(train["month"].max().date()) if len(train) else None,
        "test_start": str(test["month"].min().date()) if len(test) else None,
        "test_end": str(test["month"].max().date()) if len(test) else None,
        "target_col": target_col,
        "months_ahead": months_ahead,
        "final_model": final_name,
        "residual_std_log": residual_std,
        "feature_count": len(feature_cols),
    }

    return {
        "panel": panel,
        "train": train,
        "test": test,
        "feature_cols": feature_cols,
        "models": models,
        "metrics": metrics_df,
        "forecast": forecast,
        "test_out": test_out,
        "split_info": split_info,
    }


@st.cache_resource(show_spinner=False)
def train_forecast_engine_v2_cached(df: pd.DataFrame, target_col: str, months_ahead: int):
    return train_forecast_engine_v2(df, target_col, months_ahead)


# ============================================================
# PAGES
# ============================================================

def page_overview(district_df, object_df, market_df):
    hero(
        "Astana Real Estate Intelligence",
        "Профессиональный аналитический дашборд для оценки объектов, прогноза районов, поиска недооценённых квартир, контроля аномалий и мониторинга рыночного слоя.",
        badges=[
            "CatBoost",
            "District Forecast",
            "Object Valuation",
            "Anomaly Detection",
            "Investment Ranking",
        ],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("District rows", fmt_int(0 if district_df is None else len(district_df)), "Районный слой")
    with c2:
        metric_card("Object rows", fmt_int(0 if object_df is None else len(object_df)), "Объектный слой")
    with c3:
        metric_card("Market rows", fmt_int(0 if market_df is None else len(market_df)), "Рыночный слой")
    with c4:
        loaded = sum([district_df is not None, object_df is not None, market_df is not None])
        metric_card("Data coverage", f"{loaded}/3", "Загруженные источники")

    section("Executive snapshot", "Краткая сводка по текущему состоянию приложения и доступным аналитическим модулям.")

    soft_card(
        f"""
        <b>Статус источников:</b><br>
        {status_badge(district_df is not None, "District dataset")}<br>
        {status_badge(object_df is not None, "Object layer")}<br>
        {status_badge(market_df is not None, "Market layer")}<br><br>
        <span class="small-muted">
        Папка приложения: {BASE}
        </span>
        """
    )

    if district_df is not None:
        section("Быстрый рыночный срез по районам")
        work = district_df.copy()
        if "month" in work.columns:
            work["month"] = pd.to_datetime(work["month"], errors="coerce")
            latest = work["month"].max()
            latest_df = work[work["month"] == latest].copy()
            if "district_price_per_m2" in latest_df.columns and "district" in latest_df.columns:
                top = latest_df.sort_values("district_price_per_m2", ascending=False).head(12)
                fig = plot_bar(
                    top,
                    x="district",
                    y="district_price_per_m2",
                    title=f"Текущая цена за м² по районам: {latest.date() if pd.notna(latest) else ''}",
                    labels={"district": "Район", "district_price_per_m2": "KZT/м²"},
                    height=420,
                )
                st.plotly_chart(fig, use_container_width=True)

    if object_df is not None:
        section("Структура объектного слоя")
        work = prepare_object_work(object_df)
        cols = st.columns(3)
        with cols[0]:
            if "price_per_m2_kzt" in work.columns:
                st.metric("Median price per m²", f"{fmt_int(work['price_per_m2_kzt'].median())} KZT")
        with cols[1]:
            if "area_m2" in work.columns:
                st.metric("Median area", f"{fmt_float(work['area_m2'].median(), 1)} м²")
        with cols[2]:
            if "district" in work.columns:
                st.metric("Districts", fmt_int(work["district"].nunique()))

        if "district" in work.columns and "price_per_m2_kzt" in work.columns:
            summary = (
                work.groupby("district", as_index=False)
                .agg(
                    objects=("district", "size"),
                    median_ppm2=("price_per_m2_kzt", "median"),
                )
                .sort_values("median_ppm2", ascending=False)
                .head(15)
            )
            fig = px.scatter(
                summary,
                x="objects",
                y="median_ppm2",
                size="objects",
                hover_name="district",
                title="Районы: количество объектов и медианная цена за м²",
                labels={"objects": "Количество объектов", "median_ppm2": "Медианная цена, KZT/м²"},
            )
            st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)


def page_status(district_df, object_df, market_df):
    hero(
        "Data Control Center",
        "Проверка доступности CSV-файлов, источников данных и текущей рабочей папки.",
        badges=["Data Status", "Files", "Diagnostics"],
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("District rows", fmt_int(0 if district_df is None else len(district_df)), "district model table")
    with c2:
        metric_card("Object rows", fmt_int(0 if object_df is None else len(object_df)), "object valuation layer")
    with c3:
        metric_card("Market rows", fmt_int(0 if market_df is None else len(market_df)), "market time series")

    section("Loaded sources")
    source_rows = [
        {
            "layer": "District",
            "status": "loaded" if district_df is not None else "missing",
            "rows": 0 if district_df is None else len(district_df),
            "file": "" if district_df is None else district_df.attrs.get("source_name", "unknown"),
        },
        {
            "layer": "Object",
            "status": "loaded" if object_df is not None else "missing",
            "rows": 0 if object_df is None else len(object_df),
            "file": "" if object_df is None else object_df.attrs.get("source_name", "unknown"),
        },
        {
            "layer": "Market",
            "status": "loaded" if market_df is not None else "missing",
            "rows": 0 if market_df is None else len(market_df),
            "file": "" if market_df is None else market_df.attrs.get("source_name", "unknown"),
        },
    ]
    st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)

    section("Application folder")
    st.code(str(BASE), language="text")

    with st.expander("Файлы в папке приложения", expanded=False):
        rows = []
        for p in sorted(BASE.iterdir()):
            rows.append(
                {
                    "name": p.name,
                    "type": "folder" if p.is_dir() else "file",
                    "size_kb": "" if p.is_dir() else round(p.stat().st_size / 1024, 1),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    section("Implemented modules")
    st.markdown(
        """
        - **District forecast engine**: CatBoost Regressor for forecasted district growth.
        - **Growth probability engine**: CatBoost Classifier for probability of 3-month upward movement.
        - **Object valuation engine**: fair price per m² and undervaluation score.
        - **Anomaly detector**: Isolation Forest for abnormal listings.
        - **Investment ranking**: combined score by expected growth, probability and relative strength.
        """
    )


def page_district_forecast(district_df):
    hero(
        "Forecast Engine v2",
        "Усиленный прогноз по районам: временные лаги, rolling-признаки, рыночные относительные факторы, несколько моделей, baseline-контроль и доверительный коридор.",
        badges=["Panel Time-Series", "CatBoost TS", "ExtraTrees", "RandomForest", "Ridge", "Ensemble"],
    )

    if district_df is None:
        st.error("Районный датасет не найден. Помести CSV-файл районного слоя в папку приложения.")
        return

    horizon_map = {
        "1 месяц": ("target_growth_1m", 1),
        "3 месяца": ("target_growth_3m", 3),
        "6 месяцев": ("target_growth_6m", 6),
    }

    control_col, main_col = st.columns([1.05, 3.0])

    with control_col:
        st.markdown("#### Настройки")
        horizon_name = st.selectbox("Горизонт прогноза", list(horizon_map.keys()), index=1)
        top_n = st.slider("Топ районов", 5, 30, 15)
        show_all_models = st.checkbox("Показать линии всех моделей", value=False)

    target_col, months_ahead = horizon_map[horizon_name]

    with st.spinner("Forecast Engine v2: строю лаги, обучаю модели и сравниваю качество..."):
        engine = train_forecast_engine_v2_cached(district_df, target_col, months_ahead)

    metrics_df = engine["metrics"]
    forecast = engine["forecast"]
    test_out = engine["test_out"]
    split_info = engine["split_info"]

    final_row = metrics_df[metrics_df["model"] == split_info["final_model"]]
    if final_row.empty:
        final_row = metrics_df.iloc[[0]]

    with main_col:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Final model", split_info["final_model"])
        k2.metric("RMSE", fmt_float(final_row.iloc[0]["RMSE"], 4))
        k3.metric("MAE", fmt_float(final_row.iloc[0]["MAE"], 4))
        k4.metric("Direction", fmt_pct(final_row.iloc[0]["Direction"] * 100.0, 2))

        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Train rows", fmt_int(split_info["train_rows"]))
        k6.metric("Test rows", fmt_int(split_info["test_rows"]))
        k7.metric("Features", fmt_int(split_info["feature_count"]))
        k8.metric("Residual σ", fmt_float(split_info["residual_std_log"], 4))

    section("Model comparison", "Новая версия сравнивает ML-модели с простыми baseline-моделями. Если ML не лучше baseline, прогнозу нельзя доверять без дополнительной калибровки.")

    st.dataframe(
        metrics_df.style.format(
            {
                "RMSE": "{:.5f}",
                "MAE": "{:.5f}",
                "R2": "{:.3f}",
                "Direction": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    fig_cmp = px.bar(
        metrics_df.sort_values("RMSE", ascending=False),
        x="RMSE",
        y="model",
        color="type",
        orientation="h",
        title="Backtest quality: lower RMSE is better",
        labels={"RMSE": "RMSE по log-growth", "model": "Модель", "type": "Тип"},
    )
    st.plotly_chart(apply_plotly_theme(fig_cmp, height=460), use_container_width=True)

    section("Investment ranking v2", "Рейтинг учитывает ожидаемый рост, относительную позицию района и штраф за ширину доверительного коридора.")

    ranking = forecast[
        [
            "rank",
            "district",
            "month",
            "forecast_month",
            "district_price_per_m2",
            "pred_growth_pct",
            "lower_growth_pct",
            "upper_growth_pct",
            "pred_price_per_m2",
            "lower_price_per_m2",
            "upper_price_per_m2",
            "confidence_width_pct",
            "investment_score",
            "final_model",
        ]
    ].sort_values("rank").head(top_n)

    st.dataframe(
        ranking.style.format(
            {
                "district_price_per_m2": "{:,.0f}",
                "pred_growth_pct": "{:.2f}",
                "lower_growth_pct": "{:.2f}",
                "upper_growth_pct": "{:.2f}",
                "pred_price_per_m2": "{:,.0f}",
                "lower_price_per_m2": "{:,.0f}",
                "upper_price_per_m2": "{:,.0f}",
                "confidence_width_pct": "{:.2f}",
                "investment_score": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    fig_rank = px.bar(
        ranking.sort_values("investment_score", ascending=True),
        x="investment_score",
        y="district",
        orientation="h",
        title="Investment score v2 by district",
        labels={"investment_score": "Investment score", "district": "Район"},
        hover_data=["pred_growth_pct", "lower_growth_pct", "upper_growth_pct", "confidence_width_pct"],
    )
    st.plotly_chart(apply_plotly_theme(fig_rank, height=540), use_container_width=True)

    section("Forecast line with confidence band", "Факт показан исторической линией; прогноз уходит вперёд от последней фактической точки. Коридор построен по ошибке backtest.")

    district_pick = st.selectbox("Район для графика", sorted(forecast["district"].unique()))
    panel = engine["panel"].copy()
    hist = panel[panel["district"] == district_pick].sort_values("month")
    frow = forecast[forecast["district"] == district_pick].iloc[0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["month"],
            y=hist["district_price_per_m2"],
            mode="lines+markers",
            name="Факт",
            line=dict(width=3),
        )
    )

    x_forecast = [pd.to_datetime(frow["month"]), pd.to_datetime(frow["forecast_month"])]
    y_forecast = [frow["district_price_per_m2"], frow["pred_price_per_m2"]]
    y_lower = [frow["district_price_per_m2"], frow["lower_price_per_m2"]]
    y_upper = [frow["district_price_per_m2"], frow["upper_price_per_m2"]]

    fig.add_trace(
        go.Scatter(
            x=x_forecast,
            y=y_upper,
            mode="lines",
            name="Верхний коридор",
            line=dict(width=0),
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_forecast,
            y=y_lower,
            mode="lines",
            name="Нижний коридор",
            fill="tonexty",
            line=dict(width=0),
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_forecast,
            y=y_forecast,
            mode="lines+markers",
            name=f"Прогноз: {split_info['final_model']}",
            line=dict(width=4, dash="dash"),
            marker=dict(size=10),
        )
    )

    if show_all_models:
        model_cols = [
            c for c in forecast.columns
            if c.endswith("_growth_pct")
            and c not in {"pred_growth_pct", "lower_growth_pct", "upper_growth_pct"}
        ]
        for col in model_cols:
            model_growth = frow[col]
            model_price = frow["district_price_per_m2"] * (1.0 + model_growth / 100.0)
            fig.add_trace(
                go.Scatter(
                    x=x_forecast,
                    y=[frow["district_price_per_m2"], model_price],
                    mode="lines",
                    name=col.replace("_growth_pct", "").replace("_", " "),
                    line=dict(width=2, dash="dot"),
                    opacity=0.65,
                )
            )

    fig.update_layout(
        title=f"Цена за м²: факт → прогноз v2 — {district_pick}",
        xaxis_title="Месяц",
        yaxis_title="KZT/м²",
    )
    st.plotly_chart(apply_plotly_theme(fig, height=540), use_container_width=True)

    section("Growth forecast")
    actual_growth = hist[["month", "district_price_per_m2"]].sort_values("month").copy()
    actual_growth["Факт_рост_%"] = actual_growth["district_price_per_m2"].pct_change() * 100.0

    fig_growth = go.Figure()
    fig_growth.add_trace(
        go.Scatter(
            x=actual_growth["month"],
            y=actual_growth["Факт_рост_%"],
            mode="lines+markers",
            name="Факт: месячный рост",
            line=dict(width=3),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_forecast,
            y=[0.0, frow["pred_growth_pct"]],
            mode="lines+markers",
            name=f"Прогноз роста: {horizon_name}",
            line=dict(width=4, dash="dash"),
            marker=dict(size=10),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_forecast,
            y=[0.0, frow["upper_growth_pct"]],
            mode="lines",
            name="Верхний коридор",
            line=dict(width=1, dash="dot"),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_forecast,
            y=[0.0, frow["lower_growth_pct"]],
            mode="lines",
            name="Нижний коридор",
            line=dict(width=1, dash="dot"),
        )
    )
    fig_growth.update_layout(
        title=f"Рост цены: факт и прогноз v2 — {district_pick}",
        xaxis_title="Месяц",
        yaxis_title="Рост, %",
    )
    st.plotly_chart(apply_plotly_theme(fig_growth, height=480), use_container_width=True)

    section("Backtest by district", "Проверка: как модель вела себя на последнем тестовом периоде.")

    available_test_districts = sorted(test_out["district"].dropna().unique())
    test_pick = st.selectbox("Район для backtest", available_test_districts, key="test_pick_v2")
    test_plot = test_out[test_out["district"] == test_pick].sort_values("month")

    if not test_plot.empty:
        fig_test = go.Figure()
        fig_test.add_trace(
            go.Scatter(
                x=test_plot["month"],
                y=test_plot["actual_growth_pct"],
                mode="lines+markers",
                name="Факт",
                line=dict(width=3),
            )
        )

        final_col = split_info["final_model"].replace(" ", "_").replace("-", "_") + "_growth_pct"
        if final_col in test_plot.columns:
            fig_test.add_trace(
                go.Scatter(
                    x=test_plot["month"],
                    y=test_plot[final_col],
                    mode="lines+markers",
                    name=split_info["final_model"],
                    line=dict(width=3, dash="dash"),
                )
            )

        baseline_col = "Rolling_mean_growth_pct"
        if baseline_col in test_plot.columns:
            fig_test.add_trace(
                go.Scatter(
                    x=test_plot["month"],
                    y=test_plot[baseline_col],
                    mode="lines+markers",
                    name="Rolling mean baseline",
                    line=dict(width=2, dash="dot"),
                )
            )

        fig_test.update_layout(
            title=f"Backtest: actual vs forecast — {test_pick}",
            xaxis_title="Месяц",
            yaxis_title="Рост, %",
        )
        st.plotly_chart(apply_plotly_theme(fig_test, height=500), use_container_width=True)

    with st.expander("Train/test split and feature engineering details", expanded=False):
        split_table = pd.DataFrame(
            [
                {"field": k, "value": v}
                for k, v in split_info.items()
            ]
        )
        st.dataframe(split_table, use_container_width=True, hide_index=True)

        st.markdown("**Feature columns used by Forecast Engine v2**")
        st.dataframe(pd.DataFrame({"feature": engine["feature_cols"]}), use_container_width=True, hide_index=True)


def page_object_valuation(object_df):
    hero(
        "Object Valuation Studio",
        "Оценка справедливой цены квартиры, поиск недооценённых объектов и контроль качества модели оценки.",
        badges=["Fair Value", "Undervaluation", "Object Layer", "CatBoost"],
    )

    if object_df is None:
        st.error("Object-layer не найден. Помести объектный CSV-файл в папку приложения.")
        return

    with st.spinner("Обучение модели оценки объектов..."):
        model, metrics, scored, feature_cols = train_object_valuation_model_cached(object_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{fmt_int(metrics['rmse'])} KZT/м²")
    c2.metric("MAE", f"{fmt_int(metrics['mae'])} KZT/м²")
    c3.metric("R²", fmt_float(metrics["r2"], 3))
    c4.metric("MAPE", fmt_pct(metrics["mape_pct"], 2))

    tab1, tab2, tab3 = st.tabs(["Undervalued objects", "Manual valuation", "Model diagnostics"])

    with tab1:
        section("Top undervalued listings")
        if "undervaluation_pct" in scored.columns:
            undervalued = scored.sort_values("undervaluation_pct", ascending=False).head(50)
            keep = [
                c
                for c in [
                    "listing_id",
                    "district_std",
                    "district",
                    "rooms",
                    "area_m2",
                    "price_per_m2_kzt",
                    "pred_price_per_m2_kzt",
                    "undervaluation_pct",
                    "price_kzt",
                    "pred_price_kzt",
                ]
                if c in undervalued.columns
            ]

            st.dataframe(
                undervalued[keep].style.format(
                    {
                        "area_m2": "{:.1f}",
                        "price_per_m2_kzt": "{:,.0f}",
                        "pred_price_per_m2_kzt": "{:,.0f}",
                        "undervaluation_pct": "{:.2f}",
                        "price_kzt": "{:,.0f}",
                        "pred_price_kzt": "{:,.0f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            top_chart = undervalued.head(20).copy()
            label_col = "listing_id" if "listing_id" in top_chart.columns else top_chart.index.astype(str)
            top_chart["label"] = top_chart[label_col].astype(str)
            fig = px.bar(
                top_chart.sort_values("undervaluation_pct", ascending=True),
                x="undervaluation_pct",
                y="label",
                orientation="h",
                title="Top undervaluation score",
                labels={"undervaluation_pct": "Недооценка, %", "label": "Объект"},
                hover_data=[c for c in ["district", "rooms", "area_m2", "price_per_m2_kzt", "pred_price_per_m2_kzt"] if c in top_chart.columns],
            )
            st.plotly_chart(apply_plotly_theme(fig, height=560), use_container_width=True)
        else:
            st.warning("В данных недостаточно колонок для расчёта undervaluation score.")

    with tab2:
        section("Manual object valuation", "Заполни параметры квартиры — модель рассчитает справедливую цену за м² и полную цену.")

        work = prepare_object_work(object_df)
        district_col = "district_std" if "district_std" in work.columns else ("district" if "district" in work.columns else None)
        districts = sorted(work[district_col].dropna().astype(str).unique().tolist()) if district_col else []
        house_types = sorted(work["house_type"].dropna().astype(str).unique().tolist()) if "house_type" in work.columns else []
        conditions = sorted(work["condition"].dropna().astype(str).unique().tolist()) if "condition" in work.columns else []

        with st.form("valuation_form_professional"):
            c1, c2, c3 = st.columns(3)
            district = c1.selectbox("Район", districts) if districts else c1.text_input("Район")
            rooms = c2.number_input("Комнаты", 1, 10, 2)
            area = c3.number_input("Площадь, м²", 10.0, 500.0, 60.0)

            c4, c5, c6 = st.columns(3)
            floor = c4.number_input("Этаж", 1, 60, 5)
            total_floors = c5.number_input("Этажность", 1, 60, 12)
            year_built = c6.number_input("Год постройки", 1950, 2035, 2018)

            c7, c8, c9 = st.columns(3)
            house_type = c7.selectbox("Тип дома", house_types) if house_types else c7.text_input("Тип дома")
            condition = c8.selectbox("Состояние", conditions) if conditions else c8.text_input("Состояние")
            asking_price_per_m2 = c9.number_input("Цена объявления, KZT/м²", min_value=0.0, value=0.0, step=1000.0)

            submitted = st.form_submit_button("Оценить объект")

        if submitted:
            row = pd.DataFrame(
                [
                    {
                        "listing_id": "manual_input",
                        "district_std": district,
                        "district": district,
                        "rooms": rooms,
                        "area_m2": area,
                        "living_area_m2": np.nan,
                        "kitchen_area_m2": np.nan,
                        "floor": floor,
                        "total_floors": total_floors,
                        "floor_ratio": floor / total_floors if total_floors else np.nan,
                        "house_type": house_type if house_type != "" else np.nan,
                        "year_built": year_built,
                        "ceiling_height": np.nan,
                        "condition": condition if condition != "" else np.nan,
                        "bathroom": np.nan,
                        "parking": np.nan,
                        "furniture": np.nan,
                        "has_residential_complex": np.nan,
                        "is_penthouse_or_top": int(floor == total_floors),
                        "is_newer_2020_plus": int(year_built >= 2020),
                        "quality_flag_any": 0,
                        "snapshot_date": pd.Timestamp.today(),
                        "month": pd.Timestamp.today().to_period("M").to_timestamp(),
                        "data_layer": "MANUAL",
                    }
                ]
            )

            X_pred, _, _ = prepare_catboost_xy(row.assign(dummy=0), "dummy", drop_cols=["dummy"])
            X_pred = X_pred.reindex(columns=feature_cols)
            fair_ppm2 = float(model.predict(X_pred)[0])
            fair_price = fair_ppm2 * area

            m1, m2, m3 = st.columns(3)
            m1.metric("Fair price", f"{fmt_int(fair_ppm2)} KZT/м²")
            m2.metric("Fair total price", f"{fmt_int(fair_price)} KZT")
            if asking_price_per_m2 > 0:
                undervaluation_pct = (fair_ppm2 - asking_price_per_m2) / fair_ppm2 * 100.0
                m3.metric("Undervaluation", fmt_pct(undervaluation_pct, 2))
                if undervaluation_pct > 0:
                    st.success("Объект дешевле оценки модели.")
                else:
                    st.warning("Объект дороже оценки модели.")
            else:
                m3.metric("Undervaluation", "—")

    with tab3:
        section("Actual vs predicted price per m²")
        if "pred_price_per_m2_kzt" in scored.columns and "price_per_m2_kzt" in scored.columns:
            sample = scored.sample(min(len(scored), 1500), random_state=42) if len(scored) > 1500 else scored.copy()
            fig = px.scatter(
                sample,
                x="price_per_m2_kzt",
                y="pred_price_per_m2_kzt",
                hover_data=[c for c in ["district", "rooms", "area_m2"] if c in sample.columns],
                title="Model diagnostics: actual vs predicted",
                labels={"price_per_m2_kzt": "Actual KZT/м²", "pred_price_per_m2_kzt": "Predicted KZT/м²"},
            )
            min_v = float(np.nanmin([sample["price_per_m2_kzt"].min(), sample["pred_price_per_m2_kzt"].min()]))
            max_v = float(np.nanmax([sample["price_per_m2_kzt"].max(), sample["pred_price_per_m2_kzt"].max()]))
            fig.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    name="Ideal line",
                    line=dict(dash="dash", width=2),
                )
            )
            st.plotly_chart(apply_plotly_theme(fig, height=560), use_container_width=True)


def page_anomalies(object_df):
    hero(
        "Anomaly Control",
        "Поиск необычных объявлений: слишком странная цена, площадь, этажность или комбинация параметров.",
        badges=["Isolation Forest", "Risk Control", "Listing Quality"],
    )

    if object_df is None:
        st.error("Object-layer не найден.")
        return

    with st.spinner("Запуск anomaly detector..."):
        _, out = fit_anomaly_detector_cached(object_df)

    anomaly_count = int(out["anomaly_flag"].sum()) if "anomaly_flag" in out.columns else 0
    anomaly_share = anomaly_count / max(len(out), 1) * 100.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Anomalies", fmt_int(anomaly_count))
    c2.metric("Anomaly share", fmt_pct(anomaly_share, 2))
    c3.metric("Total objects", fmt_int(len(out)))

    section("Flagged objects")
    flagged = out[out["anomaly_flag"] == 1].copy().sort_values("anomaly_score").head(200)
    keep = [
        c
        for c in [
            "listing_id",
            "district_std",
            "district",
            "rooms",
            "area_m2",
            "price_per_m2_kzt",
            "price_kzt",
            "anomaly_score",
        ]
        if c in flagged.columns
    ]
    st.dataframe(
        flagged[keep].style.format(
            {
                "area_m2": "{:.1f}",
                "price_per_m2_kzt": "{:,.0f}",
                "price_kzt": "{:,.0f}",
                "anomaly_score": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    section("Anomaly distribution by district")
    district_col = "district_std" if "district_std" in out.columns else ("district" if "district" in out.columns else None)
    if district_col and "anomaly_flag" in out.columns:
        temp = out.copy()
        temp["district_name"] = temp[district_col].fillna("Unknown").astype(str)
        summary = (
            temp.groupby("district_name", as_index=False)
            .agg(
                objects=("anomaly_flag", "size"),
                anomalies=("anomaly_flag", "sum"),
                anomaly_share=("anomaly_flag", "mean"),
            )
            .sort_values("anomaly_share", ascending=False)
        )
        summary["anomaly_share_pct"] = summary["anomaly_share"] * 100.0

        fig = px.bar(
            summary.head(25).sort_values("anomaly_share_pct", ascending=True),
            x="anomaly_share_pct",
            y="district_name",
            orientation="h",
            title="Anomaly share by district",
            labels={"anomaly_share_pct": "Доля аномалий, %", "district_name": "Район"},
            hover_data=["objects", "anomalies"],
        )
        st.plotly_chart(apply_plotly_theme(fig, height=620), use_container_width=True)

        st.dataframe(
            summary[["district_name", "objects", "anomalies", "anomaly_share_pct"]].style.format(
                {"anomaly_share_pct": "{:.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )


def page_market(market_df):
    hero(
        "Market Layer",
        "Мониторинг агрегированных рыночных индикаторов, временных рядов и общей динамики рынка.",
        badges=["Market Time Series", "Macro View", "Trend Control"],
    )

    if market_df is None:
        st.warning("Market-layer не найден.")
        return

    work = market_df.copy()
    if "month" in work.columns:
        work["month"] = pd.to_datetime(work["month"], errors="coerce")
        work = work.sort_values("month")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", fmt_int(len(work)))
    c2.metric("Numeric fields", fmt_int(len(work.select_dtypes(include=[np.number]).columns)))
    c3.metric("Period", f"{work['month'].min().date()} → {work['month'].max().date()}" if "month" in work.columns else "—")

    section("Market indicators")
    numeric_cols = work.select_dtypes(include=[np.number]).columns.tolist()

    if "month" in work.columns and numeric_cols:
        default_cols = numeric_cols[: min(3, len(numeric_cols))]
        selected = st.multiselect("Показатели для графика", numeric_cols, default=default_cols)

        if selected:
            fig = go.Figure()
            for col in selected:
                fig.add_trace(
                    go.Scatter(
                        x=work["month"],
                        y=work[col],
                        mode="lines+markers",
                        name=col,
                    )
                )
            fig.update_layout(title="Market indicators over time", xaxis_title="Месяц", yaxis_title="Значение")
            st.plotly_chart(apply_plotly_theme(fig, height=520), use_container_width=True)

    section("Market table")
    st.dataframe(work, use_container_width=True, hide_index=True)


def page_downloads():
    hero(
        "Downloads",
        "Скачивание исходных CSV-файлов, которые используются в текущем аналитическом приложении.",
        badges=["CSV", "Export", "Data Room"],
    )

    files = [
        "astana_district_model_table_v3_from_v10_asof_2026_05_01.csv",
        "astana_v10_combined_real_plus_synthetic_2026_04_asof_2026_05_01.csv",
        "astana_v10_market_extension_summary_asof_2026_05_01.csv",
        "astana_district_model_table_v2_from_v10.csv",
        "astana_district_model_table_v2_from_v9.csv",
        "astana_v9_combined_real_plus_synthetic_2026_03.csv",
        "astana_v9_market_extension_summary.csv",
    ]

    available = []
    for fn in files:
        path = BASE / fn
        if path.exists():
            available.append(
                {
                    "file": fn,
                    "size_kb": round(path.stat().st_size / 1024, 1),
                    "path": path,
                }
            )

    if not available:
        st.warning("Файлы для скачивания не найдены.")
        return

    st.dataframe(
        pd.DataFrame([{k: v for k, v in row.items() if k != "path"} for row in available]),
        use_container_width=True,
        hide_index=True,
    )

    for row in available:
        with open(row["path"], "rb") as f:
            st.download_button(
                f"Скачать {row['file']}",
                data=f.read(),
                file_name=row["file"],
                mime="text/csv",
                key=f"download_{row['file']}",
            )


# ============================================================
# MAIN
# ============================================================

def main():
    inject_css()

    district_df, object_df, market_df = load_all_data()

    with st.sidebar:
        st.markdown("## 🏙️ Astana Intelligence")
        st.caption("Real Estate ML Dashboard")
        st.divider()

        page = st.radio(
            "Раздел",
            [
                "Overview",
                "Data Status",
                "Forecast Engine v2",
                "Object Valuation",
                "Anomaly Control",
                "Market Layer",
                "Downloads",
            ],
            index=0,
        )

        st.divider()
        st.markdown("### Data")
        st.markdown(
            f"""
            {status_badge(district_df is not None, "District")}<br>
            {status_badge(object_df is not None, "Object")}<br>
            {status_badge(market_df is not None, "Market")}
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("Models: CatBoost + Isolation Forest")
        st.caption("UI: Streamlit + Plotly")

    if page == "Overview":
        page_overview(district_df, object_df, market_df)
    elif page == "Data Status":
        page_status(district_df, object_df, market_df)
    elif page == "Forecast Engine v2":
        page_district_forecast(district_df)
    elif page == "Object Valuation":
        page_object_valuation(object_df)
    elif page == "Anomaly Control":
        page_anomalies(object_df)
    elif page == "Market Layer":
        page_market(market_df)
    elif page == "Downloads":
        page_downloads()


if __name__ == "__main__":
    main()
