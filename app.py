from pathlib import Path
import json
import os
import re
import urllib.parse
import zipfile
from datetime import datetime, timezone
from io import BytesIO, StringIO

import streamlit as st

try:
    from catboost import CatBoostRegressor, CatBoostClassifier
except ModuleNotFoundError:
    st.set_page_config(page_title="Зависимости", layout="centered")
    st.error(
        "Не установлен пакет **catboost**. Чтобы приложение заработало на Streamlit Cloud, "
        "в репозитории должен быть файл **requirements.txt** (в корне репозитория или в той же папке, "
        "что и `app.py`) со строкой `catboost`, изменения нужно закоммитить и запушить, затем перезапустить "
        "приложение (Manage app → Reboot). Если в репозитории есть другой файл зависимостей "
        "(`pyproject.toml`, `environment.yml` и т.д.), Cloud может игнорировать `requirements.txt` — "
        "тогда добавьте `catboost` в тот файл, который реально используется при сборке."
    )
    st.code("catboost>=1.2.5", language="text")
    st.stop()

import numpy as np
import pandas as pd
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

try:
    from lightgbm import LGBMRegressor
except Exception:
    LGBMRegressor = None


# ============================================================
# CONFIG
# ============================================================

BASE = Path(__file__).resolve().parent

_APP_PATH = Path(__file__).resolve()
try:
    _APP_MTIME_UTC = datetime.fromtimestamp(_APP_PATH.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
except OSError:
    _APP_MTIME_UTC = "?"


def _git_commit_hint() -> str:
    return (
        os.environ.get("COMMIT_SHA")
        or os.environ.get("SOURCE_COMMIT")
        or os.environ.get("GIT_COMMIT")
        or os.environ.get("VERCEL_GIT_COMMIT_SHA")
        or ""
    ).strip()


st.set_page_config(
    page_title="Аналитика недвижимости Астаны",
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

_OBJECT_LAYER_STEMS = frozenset(Path(x).stem for x in OBJECT_CANDIDATES)

# Объектный слой: по умолчанию **всегда сначала** Google Drive (см. load_object_layer_df).
# Файл на Drive — доступ «Всем, у кого есть ссылка» (чтение). ID из ссылки /file/d/ID/view
OBJECT_LAYER_DRIVE_DEFAULT_FILE_ID = "15JpnE_b3RCOv3K05D8n6WOkPqvJnKaRO"
OBJECT_LAYER_DRIVE_DEFAULT_FILENAME = "astana_v10_combined_real_plus_synthetic_2026_04_asof_2026_05_01.csv"

MARKET_CANDIDATES = [
    "astana_v10_market_extension_summary_asof_2026_05_01.csv",
    "astana_v9_market_extension_summary.csv",
]

# CSV / Parquet рядом с app.py, в подпапках на 1 уровень, или в каталоге из env ASTANA_ZIP_SEARCH_ROOT / secrets.
# Parquet: зависимость `pyarrow` в requirements.txt. Учитываются .parquet и .pq.


# ============================================================
# STYLE
# ============================================================

def inject_css():
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #f3f6fb;
            --bg-card: rgba(255, 255, 255, 0.92);
            --bg-soft: rgba(248, 250, 252, 0.90);
            --border-soft: rgba(100, 116, 139, 0.22);
            --text-main: #0f172a;
            --text-muted: #475569;
            --accent: #0284c7;
            --accent-2: #16a34a;
            --warn: #d97706;
            --danger: #dc2626;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(14, 165, 233, 0.10), transparent 36%),
                radial-gradient(circle at top right, rgba(34, 197, 94, 0.08), transparent 28%),
                linear-gradient(135deg, #f8fafc 0%, #eef2ff 45%, #f1f5f9 100%);
            color: var(--text-main);
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(248,250,252,0.98), rgba(241,245,249,0.98));
            border-right: 1px solid rgba(148, 163, 184, 0.28);
        }

        div[data-testid="stSidebarContent"] {
            padding-top: 1.5rem;
        }

        .hero {
            padding: 1.6rem 1.8rem;
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 24px;
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.95), rgba(241, 245, 249, 0.92)),
                radial-gradient(circle at top right, rgba(14,165,233,0.16), transparent 42%);
            box-shadow: 0 14px 40px rgba(15, 23, 42, 0.10);
            margin-bottom: 1.2rem;
        }

        .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.04em;
            margin-bottom: 0.35rem;
            color: #0f172a;
        }

        .hero-subtitle {
            color: #334155;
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
            background: rgba(14, 165, 233, 0.10);
            border: 1px solid rgba(14, 165, 233, 0.24);
            color: #075985;
            font-size: 0.78rem;
            font-weight: 650;
        }

        .section-title {
            font-size: 1.24rem;
            font-weight: 750;
            color: #0f172a;
            margin: 1.0rem 0 0.5rem 0;
            letter-spacing: -0.02em;
        }

        .section-note {
            color: #475569;
            font-size: 0.92rem;
            margin-bottom: 0.7rem;
        }

        .metric-card {
            padding: 1.05rem 1.1rem;
            border-radius: 20px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.96), rgba(248, 250, 252, 0.92));
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
            min-height: 112px;
        }

        .metric-label {
            color: #64748b;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
        }

        .metric-value {
            color: #0f172a;
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            margin-bottom: 0.2rem;
        }

        .metric-caption {
            color: #475569;
            font-size: 0.82rem;
        }

        .soft-card {
            padding: 1.1rem 1.2rem;
            border-radius: 22px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(255, 255, 255, 0.88);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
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
            color: #64748b;
            font-size: 0.86rem;
        }

        .dataframe {
            border-radius: 14px;
        }

        div[data-testid="stMetric"] {
            background: rgba(255, 255, 255, 0.90);
            border: 1px solid rgba(148, 163, 184, 0.24);
            padding: 1rem;
            border-radius: 18px;
        }

        div[data-testid="stMetricValue"] {
            color: #0f172a;
            font-weight: 800;
        }

        div[data-testid="stMetricLabel"] {
            color: #64748b;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.4rem 0.9rem;
            background: rgba(255, 255, 255, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.24);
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


def build_short_investment_report(
    ranking: pd.DataFrame,
    split_info: dict,
    horizon_name: str,
    top_n: int = 5,
) -> str:
    """
    Короткий управленческий отчет по прогнозу и рекомендациям.
    """
    if ranking is None or ranking.empty:
        return "Короткий отчет недоступен: нет данных прогноза."

    top = ranking.head(max(1, int(top_n))).copy()
    top_districts = ", ".join(top["district"].astype(str).tolist()) if "district" in top.columns else "—"

    mean_prob = pd.to_numeric(top.get("prob_up_directional"), errors="coerce").mean() if "prob_up_directional" in top.columns else np.nan
    mean_base = pd.to_numeric(top.get("base_growth_pct"), errors="coerce").mean() if "base_growth_pct" in top.columns else (
        pd.to_numeric(top.get("pred_growth_pct"), errors="coerce").mean() if "pred_growth_pct" in top.columns else np.nan
    )
    mean_cons = pd.to_numeric(top.get("conservative_growth_pct"), errors="coerce").mean() if "conservative_growth_pct" in top.columns else np.nan
    mean_up = pd.to_numeric(top.get("upside_growth_pct"), errors="coerce").mean() if "upside_growth_pct" in top.columns else np.nan
    mean_unc = pd.to_numeric(top.get("confidence_width_pct"), errors="coerce").mean() if "confidence_width_pct" in top.columns else np.nan

    quality = str(split_info.get("forecast_quality", "unknown"))
    mode = str(split_info.get("forecast_mode", "—"))
    rel_w = split_info.get("reliability_weight", np.nan)

    recommendation = (
        "Приоритет: умеренно-агрессивная аллокация в топ-районы из рейтинга с контролем риска по ширине интервала."
        if pd.notna(mean_prob) and mean_prob >= 0.65
        else "Приоритет: селективная аллокация в отдельные районы, без концентрации, с акцентом на риск-контроль."
    )
    if quality in {"weak", "low"}:
        recommendation = (
            "Используйте прогноз как инструмент ранжирования районов. "
            "Не используйте точный % роста как единственный критерий сделки."
        )

    lines = [
        f"Короткий отчет по прогнозу ({horizon_name})",
        "",
        f"1) Рыночный сигнал: {quality}, режим прогноза: {mode}, вес надежности: {fmt_float(rel_w, 2)}.",
        f"2) Приоритетные районы: {top_districts}.",
        f"3) Вероятность роста (средняя по топ-{len(top)}): {fmt_pct(mean_prob * 100.0, 1) if pd.notna(mean_prob) else '—'}.",
        f"4) Сценарий роста для топ-{len(top)}: консервативный {fmt_pct(mean_cons, 2)}, базовый {fmt_pct(mean_base, 2)}, оптимистичный {fmt_pct(mean_up, 2)}.",
        f"5) Неопределенность: средняя ширина коридора {fmt_pct(mean_unc, 2)}.",
        "",
        f"Рекомендация: {recommendation}",
    ]
    return "\n".join(lines)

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
    text = "загружен" if ok else "отсутствует"
    return f'<span class="{cls}">{label}: {text}</span>'

def build_quick_market_slice(district_df: pd.DataFrame | None, object_df: pd.DataFrame | None, min_objects: int = 5):
    """
    Builds a robust district-level market snapshot for the Overview page.

    Priority:
    1. Object layer median price per m² by district, preferably REAL listings if available.
    2. District layer latest month price, grouped by district.

    This avoids a misleading chart when the district-level table contains the same
    market-wide average copied into every district.
    """
    # Prefer object-level prices because they usually contain real cross-sectional variation.
    if object_df is not None:
        work = prepare_object_work(object_df)

        district_col = None
        if "district_std" in work.columns:
            district_col = "district_std"
        elif "district" in work.columns:
            district_col = "district"

        price_col = "price_per_m2_kzt" if "price_per_m2_kzt" in work.columns else None

        if district_col and price_col:
            obj = work.copy()
            obj[district_col] = obj[district_col].astype(str).replace({"nan": np.nan, "None": np.nan})
            obj[price_col] = pd.to_numeric(obj[price_col], errors="coerce")
            obj = obj.dropna(subset=[district_col, price_col])
            obj = obj[obj[price_col] > 0]

            # If possible, use real listings rather than synthetic rows.
            if "data_layer" in obj.columns:
                real_mask = obj["data_layer"].astype(str).str.contains("REAL", case=False, na=False)
                real_obj = obj[real_mask].copy()
                if len(real_obj) >= max(30, min_objects * 3) and real_obj[district_col].nunique() >= 3:
                    obj = real_obj
                    source = "object layer median, REAL listings"
                else:
                    source = "object layer median, all listings"
            else:
                source = "object layer median"

            if not obj.empty and obj[district_col].nunique() >= 2:
                summary = (
                    obj.groupby(district_col, as_index=False)
                    .agg(
                        objects=(price_col, "size"),
                        median_ppm2=(price_col, "median"),
                        mean_ppm2=(price_col, "mean"),
                        q25_ppm2=(price_col, lambda s: s.quantile(0.25)),
                        q75_ppm2=(price_col, lambda s: s.quantile(0.75)),
                    )
                    .rename(columns={district_col: "district"})
                )
                summary = summary[summary["objects"] >= min_objects].copy()

                if len(summary) >= 2:
                    summary = summary.sort_values("median_ppm2", ascending=False).reset_index(drop=True)
                    spread = summary["median_ppm2"].max() - summary["median_ppm2"].min()
                    base = summary["median_ppm2"].median()
                    spread_pct = float(spread / base * 100.0) if base and np.isfinite(base) else np.nan
                    note = (
                        f"Источник: {source}. Показана медианная цена по объектам; "
                        f"минимум {min_objects} объектов на район. Разброс между районами: {spread_pct:.2f}%."
                    )
                    return summary, source, note

    # Fallback: district-level latest month.
    if district_df is not None and {"month", "district", "district_price_per_m2"}.issubset(set(district_df.columns)):
        work = district_df.copy()
        work["month"] = pd.to_datetime(work["month"], errors="coerce")
        work["district"] = work["district"].astype(str).replace({"nan": np.nan, "None": np.nan})
        work["district_price_per_m2"] = pd.to_numeric(work["district_price_per_m2"], errors="coerce")
        work = work.dropna(subset=["month", "district", "district_price_per_m2"])
        work = work[work["district_price_per_m2"] > 0]

        if not work.empty:
            latest = work["month"].max()
            latest_df = work[work["month"] == latest].copy()
            summary = (
                latest_df.groupby("district", as_index=False)
                .agg(
                    objects=("district_price_per_m2", "size"),
                    median_ppm2=("district_price_per_m2", "median"),
                    mean_ppm2=("district_price_per_m2", "mean"),
                    q25_ppm2=("district_price_per_m2", lambda s: s.quantile(0.25)),
                    q75_ppm2=("district_price_per_m2", lambda s: s.quantile(0.75)),
                )
                .sort_values("median_ppm2", ascending=False)
                .reset_index(drop=True)
            )

            spread = summary["median_ppm2"].max() - summary["median_ppm2"].min()
            base = summary["median_ppm2"].median()
            spread_pct = float(spread / base * 100.0) if base and np.isfinite(base) else np.nan

            if pd.notna(spread_pct) and spread_pct < 1.0:
                note = (
                    f"Источник: district layer, latest month {latest.date()}. "
                    f"Внимание: разброс всего {spread_pct:.2f}%, поэтому график может выглядеть как одинаковые цены. "
                    f"Вероятно, в районном датасете записан общий рыночный индекс, а не настоящие районные медианы."
                )
            else:
                note = f"Источник: district layer, latest month {latest.date()}. Разброс между районами: {spread_pct:.2f}%."

            return summary, "district layer latest month", note

    return pd.DataFrame(), "unavailable", "Не удалось построить быстрый рыночный срез: нет подходящих колонок."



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


def _plot_month(ts) -> pd.Timestamp:
    """Единый формат месяца на оси X (без расхождения типов datetime)."""
    return pd.Timestamp(pd.to_datetime(ts)).to_period("M").to_timestamp()


def _district_forecast_series(hist: pd.DataFrame, frow: pd.Series) -> dict:
    """
    Точки для графиков «факт → прогноз»: прогноз стыкуется с последней фактической точкой района.
    """
    hist = hist.sort_values("month").copy()
    hist["month"] = hist["month"].map(_plot_month)

    anchor_month = _plot_month(hist["month"].iloc[-1])
    anchor_price = float(hist["district_price_per_m2"].iloc[-1])

    forecast_month = _plot_month(frow["forecast_month"])
    pred_price = float(frow["pred_price_per_m2"])
    lower_price = float(frow.get("lower_price_per_m2", pred_price))
    upper_price = float(frow.get("upper_price_per_m2", pred_price))

    return {
        "hist_month": hist["month"],
        "hist_price": hist["district_price_per_m2"],
        "anchor_month": anchor_month,
        "anchor_price": anchor_price,
        "forecast_month": forecast_month,
        "x_price": [anchor_month, forecast_month],
        "y_price": [anchor_price, pred_price],
        "y_lower": [anchor_price, lower_price],
        "y_upper": [anchor_price, upper_price],
    }


def plot_line(df, x, y, title, labels=None, markers=True, height=430):
    fig = px.line(df, x=x, y=y, markers=markers, title=title, labels=labels or {})
    return apply_plotly_theme(fig, height=height)


def plot_bar(df, x, y, title, labels=None, orientation="v", height=430):
    fig = px.bar(df, x=x, y=y, title=title, labels=labels or {}, orientation=orientation)
    return apply_plotly_theme(fig, height=height)


# ============================================================
# DATA LOADING
# ============================================================

def _zip_search_roots() -> tuple[Path, ...]:
    """Каталоги, в которых ищем .zip: папка приложения, опционально — из env / secrets."""
    roots: list[Path] = []
    seen: set[str] = set()

    def add_root(p: Path | None) -> None:
        if p is None:
            return
        try:
            r = p.expanduser().resolve()
        except OSError:
            return
        if not r.is_dir():
            return
        key = str(r)
        if key not in seen:
            seen.add(key)
            roots.append(r)

    add_root(BASE)

    extra = os.environ.get("ASTANA_ZIP_SEARCH_ROOT", "").strip()
    if extra:
        add_root(Path(extra))

    try:
        sec = st.secrets
        for k in ("ASTANA_ZIP_SEARCH_ROOT", "zip_search_root", "ZIP_SEARCH_ROOT"):
            if k in sec:
                raw = sec[k]
                p = Path(str(raw)).expanduser()
                add_root((BASE / p) if not p.is_absolute() else p)
                break
    except Exception:
        pass

    return tuple(roots)


def list_neighbor_zip_archives() -> tuple[Path, ...]:
    """
    Все .zip:
    - в корне каждого каталога из _zip_search_roots();
    - плюс для папки приложения (BASE) — ещё .zip на один уровень вложенности в подпапках
      (например data/astana.zip рядом с app.py).
    Порядок — по полному пути (без учёта регистра).
    """
    seen: set[str] = set()
    out: list[Path] = []

    def add_zip(p: Path) -> None:
        if not p.is_file() or p.suffix.lower() != ".zip":
            return
        try:
            key = str(p.resolve())
        except OSError:
            return
        if key not in seen:
            seen.add(key)
            out.append(p)

    try:
        base_res = BASE.resolve() if BASE.is_dir() else None
    except OSError:
        base_res = None

    for root in _zip_search_roots():
        try:
            for p in root.iterdir():
                if p.is_file():
                    add_zip(p)
                elif p.is_dir() and base_res is not None and root.resolve() == base_res:
                    try:
                        for q in p.iterdir():
                            if q.is_file():
                                add_zip(q)
                    except OSError:
                        continue
        except OSError:
            continue

    out.sort(key=lambda p: str(p.resolve()).lower())
    return tuple(out)


def _tabular_variants(primary: str) -> tuple[str, ...]:
    """Для foo.csv также foo.parquet / foo.pq; для parquet — запасной вариант .csv с тем же stem."""
    p = Path(primary)
    stem, sfx = p.stem, p.suffix.lower()
    seq: list[str] = []
    if sfx in (".parquet", ".pq"):
        seq.extend([primary, f"{stem}.csv"])
    elif sfx == ".csv":
        seq.extend([primary, f"{stem}.parquet", f"{stem}.pq"])
    else:
        seq.append(primary)
    return tuple(dict.fromkeys(seq))


def _tabular_variants_object_layer(primary: str) -> tuple[str, ...]:
    """Объектный слой: сначала Parquet (часто основная выгрузка), потом CSV — иначе старый .csv перекрывает .parquet."""
    p = Path(primary)
    stem, sfx = p.stem, p.suffix.lower()
    if sfx in (".parquet", ".pq"):
        return _tabular_variants(primary)
    if sfx == ".csv":
        return tuple(dict.fromkeys([f"{stem}.parquet", f"{stem}.pq", primary]))
    return (primary,)


def _read_table_from_bytes(member_name: str, raw: bytes) -> pd.DataFrame:
    if member_name.lower().endswith((".parquet", ".pq")):
        try:
            return pd.read_parquet(BytesIO(raw), engine="pyarrow")
        except Exception:
            return pd.read_parquet(BytesIO(raw))
    return _read_csv_flex_bytes(raw)


def _read_table_path(path: Path) -> pd.DataFrame:
    sfx = path.suffix.lower()
    if sfx in (".parquet", ".pq"):
        try:
            return pd.read_parquet(path, engine="pyarrow")
        except Exception:
            return pd.read_parquet(path)
    return _read_csv_flex_path(path)


def _read_table_from_zip(archive: Path, variant: str) -> pd.DataFrame | None:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            member = _resolve_zip_member(zf, variant)
            if member is None:
                return None
            raw = zf.read(member)
        df = _read_table_from_bytes(member, raw)
    except Exception:
        return None
    df.attrs["source_name"] = variant
    df.attrs["source_archive"] = archive.name
    return df


def _try_load_tabular_from_archives(variants: tuple[str, ...], chain: tuple[Path, ...]) -> pd.DataFrame | None:
    for variant in variants:
        for arc in chain:
            df = _read_table_from_zip(arc, variant)
            if df is not None:
                return df
    return None


def _resolve_zip_member(zf: zipfile.ZipFile, name: str) -> str | None:
    """Имя члена архива по логическому имени файла (точное совпадение или basename)."""
    names = zf.namelist()
    if name in names:
        return name
    matches = [
        n
        for n in names
        if Path(n).name == name and not n.startswith("__MACOSX/")
    ]
    if not matches:
        return None
    top = [n for n in matches if "/" not in n]
    return top[0] if top else matches[0]


def _data_revision_key() -> str:
    """Смена ключа при обновлении любого найденного .zip (инвалидация @st.cache_data)."""
    parts: list[str] = []
    for p in list_neighbor_zip_archives():
        try:
            parts.append(f"{p.resolve()}:{p.stat().st_mtime_ns}")
        except OSError:
            parts.append(str(p))
    return "|".join(parts) if parts else "loose"


def _loose_paths_for_data_variant(relative_name: str) -> tuple[Path, ...]:
    """Файл в корне приложения или в подпапке на один уровень (как поиск .zip)."""
    out: list[Path] = [BASE / relative_name]
    try:
        for sub in sorted((p for p in BASE.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
            out.append(sub / relative_name)
    except OSError:
        pass
    return tuple(dict.fromkeys(out))


def _loose_table_files_revision() -> str:
    """mtime «основных» CSV/Parquet в BASE — иначе @st.cache_data не видит замену файла без .zip."""
    parts: list[str] = []

    def touch(primary: str, object_layer_order: bool) -> None:
        vars_ = _tabular_variants_object_layer(primary) if object_layer_order else _tabular_variants(primary)
        for v in vars_:
            for p in _loose_paths_for_data_variant(v):
                if not p.is_file():
                    continue
                try:
                    rel = p.relative_to(BASE)
                    parts.append(f"{rel}:{p.stat().st_mtime_ns}")
                except (OSError, ValueError):
                    try:
                        parts.append(f"{p.resolve()}:{p.stat().st_mtime_ns}")
                    except OSError:
                        parts.append(str(p))

    for primary in DISTRICT_CANDIDATES:
        touch(primary, object_layer_order=False)
    for primary in OBJECT_CANDIDATES:
        touch(primary, object_layer_order=True)
    for primary in MARKET_CANDIDATES:
        touch(primary, object_layer_order=False)
    return "|".join(sorted(parts)) if parts else "no_loose_tables"


def _object_secrets_tag() -> str:
    """Включается в ключ кэша объектного слоя — иначе после смены Secrets Streamlit отдаёт старый None."""
    try:
        sec = st.secrets
        parts = [
            f"{k}={sec[k]}"
            for k in (
                "object_csv",
                "OBJECT_CSV",
                "object_layer_csv",
                "object_parquet",
                "OBJECT_PARQUET",
                "object_table",
                "object_layer_path",
                "OBJECT_LAYER_PATH",
                "ASTANA_OBJECT_PARQUET",
                "ASTANA_OBJECT_CSV",
                "object_layer_drive_url",
                "OBJECT_LAYER_DRIVE_URL",
                "object_layer_drive_id",
                "OBJECT_LAYER_DRIVE_ID",
                "google_drive_object_layer_id",
            )
            if k in sec
        ]
        return "|".join(parts) if parts else "no_object_secret"
    except Exception:
        return "no_object_secret"


def _read_csv_flex_bytes(raw: bytes) -> pd.DataFrame:
    """Декодирование и read_csv с запасом по кодировке (Windows / Excel)."""
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        try:
            return pd.read_csv(StringIO(text), on_bad_lines="skip", low_memory=False)
        except TypeError:
            return pd.read_csv(StringIO(text), low_memory=False)
        except Exception:
            continue
    return pd.read_csv(StringIO(raw.decode("utf-8", errors="replace")), low_memory=False)


def _read_csv_flex_path(path: Path) -> pd.DataFrame:
    return _read_csv_flex_bytes(path.read_bytes())


@st.cache_data(show_spinner=False)
def load_csv_any(
    candidates,
    _data_revision: str = "",
    prefer_archive_first: bool = False,
):
    """Загрузка слоя: CSV или Parquet (то же логическое имя, расширение .parquet/.pq)."""
    chain = list_neighbor_zip_archives()

    for name in candidates:
        variants = _tabular_variants_object_layer(name) if prefer_archive_first else _tabular_variants(name)
        if prefer_archive_first:
            got = _try_load_tabular_from_archives(variants, chain)
            if got is not None:
                return got
            for variant in variants:
                for path in _loose_paths_for_data_variant(variant):
                    if not path.is_file():
                        continue
                    try:
                        df = _read_table_path(path)
                    except Exception:
                        continue
                    df.attrs["source_name"] = variant
                    return df
        else:
            for variant in variants:
                for path in _loose_paths_for_data_variant(variant):
                    if not path.is_file():
                        continue
                    try:
                        df = _read_table_path(path)
                    except Exception:
                        continue
                    df.attrs["source_name"] = variant
                    return df
            got = _try_load_tabular_from_archives(variants, chain)
            if got is not None:
                return got
    return None


@st.cache_data(show_spinner=False)
def load_json(name: str, _data_revision: str = ""):
    path = BASE / name
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    for arc in list_neighbor_zip_archives():
        try:
            with zipfile.ZipFile(arc, "r") as zf:
                member = _resolve_zip_member(zf, name)
                if member is None:
                    continue
                raw = zf.read(member)
                return json.loads(raw.decode("utf-8"))
        except (zipfile.BadZipFile, OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
    return None


@st.cache_data(show_spinner=False)
def load_all_data(_data_revision: str = "", _object_secret_tag: str = ""):
    district_df = load_csv_any(DISTRICT_CANDIDATES, _data_revision=_data_revision)
    object_df = load_object_layer_df(_data_revision=_data_revision, _object_secret_tag=_object_secret_tag)
    market_df = load_csv_any(MARKET_CANDIDATES, _data_revision=_data_revision)
    return district_df, object_df, market_df


def _format_source_file(df: pd.DataFrame | None) -> str:
    if df is None:
        return ""
    name = df.attrs.get("source_name", "unknown")
    arc = df.attrs.get("source_archive")
    note = df.attrs.get("source_note")
    if arc:
        s = f"{name} ← {arc}"
    else:
        s = str(name)
    if note:
        s = f"{s} ({note})"
    return s


def _mime_for_data_filename(name: str) -> str:
    low = name.lower()
    if low.endswith((".parquet", ".pq")):
        return "application/vnd.apache.parquet"
    return "text/csv"


def _download_name_variants(filename: str) -> tuple[str, ...]:
    """Для объектного слоя — тот же приоритет Parquet, что и при загрузке."""
    stem = Path(filename).stem
    if stem in _OBJECT_LAYER_STEMS and filename.lower().endswith(".csv"):
        return _tabular_variants_object_layer(filename)
    return _tabular_variants(filename)


def _read_file_bytes_for_download(filename: str) -> tuple[bytes | None, int | None, str]:
    """(bytes, size, resolved_variant_name) — для MIME; resolved пустая строка если не найдено."""
    prefer_archive_first = Path(filename).stem in _OBJECT_LAYER_STEMS
    chain = list_neighbor_zip_archives()

    def from_zip(archive: Path, variant: str) -> tuple[bytes, int] | None:
        try:
            with zipfile.ZipFile(archive, "r") as zf:
                member = _resolve_zip_member(zf, variant)
                if member is None:
                    return None
                data = zf.read(member)
                return data, zf.getinfo(member).file_size
        except (zipfile.BadZipFile, OSError, KeyError):
            return None

    for variant in _download_name_variants(filename):
        if prefer_archive_first:
            for arc in chain:
                got = from_zip(arc, variant)
                if got is not None:
                    return got[0], got[1], variant
            path = BASE / variant
            if path.is_file():
                data = path.read_bytes()
                return data, path.stat().st_size, variant
        else:
            path = BASE / variant
            if path.is_file():
                data = path.read_bytes()
                return data, path.stat().st_size, variant
            for arc in chain:
                got = from_zip(arc, variant)
                if got is not None:
                    return got[0], got[1], variant
    return None, None, ""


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
    if work.columns.duplicated().any():
        work = work.loc[:, ~work.columns.duplicated()].copy()

    if isinstance(work.columns, pd.MultiIndex):
        work.columns = [
            "_".join(str(x) for x in col if str(x) not in ("", "nan", "None"))
            if isinstance(col, tuple)
            else str(col)
            for col in work.columns
        ]

    lower = {str(c).lower(): c for c in work.columns}
    for canon in (
        "price_per_m2_kzt",
        "synthetic_price_per_m2_kzt",
        "district_std",
        "district",
        "area_m2",
        "rooms",
        "listing_id",
        "price_kzt",
        "synthetic_price_kzt",
    ):
        if canon in work.columns:
            continue
        key = canon.lower()
        if key in lower and lower[key] != canon:
            work = work.rename(columns={lower[key]: canon})
            lower = {str(c).lower(): c for c in work.columns}

    if "district" not in work.columns and "district_std" in work.columns:
        work["district"] = work["district_std"]

    if "price_per_m2_kzt" not in work.columns and "synthetic_price_per_m2_kzt" in work.columns:
        work["price_per_m2_kzt"] = work["synthetic_price_per_m2_kzt"]

    if "area_m2" not in work.columns:
        for alt in (
            "total_area",
            "totalarea",
            "living_area",
            "living_area_m2",
            "floor_area",
            "square_meters",
            "sqm",
            "sq_m",
            "usable_area",
            "площадь",
            "площадь_м2",
            "площадь_квартиры",
        ):
            if alt in work.columns:
                work["area_m2"] = pd.to_numeric(work[alt], errors="coerce")
                break

    if "price_per_m2_kzt" not in work.columns and "price_kzt" in work.columns and "area_m2" in work.columns:
        pk = pd.to_numeric(work["price_kzt"], errors="coerce")
        ar = pd.to_numeric(work["area_m2"], errors="coerce").replace(0, np.nan)
        work["price_per_m2_kzt"] = pk / ar

    if "price_per_m2_kzt" not in work.columns:
        for alt in (
            "ppm2",
            "price_m2",
            "price_per_m2",
            "price_per_sqm_kzt",
            "price_sqm_kzt",
            "kzt_per_m2",
            "price_per_square_meter_kzt",
            "price_per_meter_kzt",
        ):
            if alt in work.columns:
                work["price_per_m2_kzt"] = pd.to_numeric(work[alt], errors="coerce")
                break

    if "price_kzt" not in work.columns and "synthetic_price_kzt" in work.columns:
        work["price_kzt"] = work["synthetic_price_kzt"]

    if "price_per_m2_kzt" not in work.columns:
        sniff = _sniff_price_per_m2_column(work)
        if sniff is not None:
            work["price_per_m2_kzt"] = pd.to_numeric(work[sniff], errors="coerce")

    return work


def _sniff_price_per_m2_column(df: pd.DataFrame) -> str | None:
    """Эвристика по имени колонки (Parquet / другие экспорты)."""
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("ppm2", "ppm", "price_m2", "m2_price", "sqm_price", "price_sqm"):
            return str(c)
        if "price" in cl and ("m2" in cl or "sqm" in cl or "sq.m" in cl or "meter" in cl or "м2" in cl or "м²" in cl):
            return str(c)
        if ("kzt" in cl or "тг" in cl) and ("m2" in cl or "м2" in cl or "sqm" in cl):
            return str(c)
        if "_per_m2" in cl or "per_m2" in cl or cl.endswith("_m2_kzt"):
            if any(
                bad in cl
                for bad in (
                    "growth",
                    "lag",
                    "roll",
                    "target",
                    "gap",
                    "ratio",
                    "share",
                    "district_price",
                    "city_",
                    "anchor",
                    "confidence",
                    "market_",
                    "secondary",
                    "macro",
                )
            ):
                continue
            return str(c)
    return None


def _is_district_model_timeseries_table(work: pd.DataFrame) -> bool:
    """Районная модель (месяц × район) — не путать с объектным слоем (иначе «слой» подменяется)."""
    cols = set(work.columns)
    if "district" not in cols or "month" not in cols:
        return False
    if cols.intersection({"target_growth_1m", "target_growth_3m", "target_growth_6m", "target_up_3m"}):
        return True
    if "district_price_per_m2" in cols and "listing_id" not in cols and "area_m2" not in cols:
        return True
    return False


def _df_is_plausible_object_layer(df: pd.DataFrame) -> bool:
    """Отсечь явно не тот формат; Parquet часто с другими именами колонок — см. prepare_object_work + _sniff."""
    if df is None or len(df) < 3:
        return False
    work = prepare_object_work(df)
    if _is_district_model_timeseries_table(work):
        return False
    if "price_per_m2_kzt" not in work.columns:
        return False
    s = pd.to_numeric(work["price_per_m2_kzt"], errors="coerce")
    nn = int(s.notna().sum())
    need_nn = max(3, min(8, max(1, len(work) // 5)))
    if nn < need_nn:
        return False
    listing_like = any(
        c in work.columns
        for c in (
            "listing_id",
            "listing_url",
            "external_id",
            "object_id",
            "id",
            "url",
            "area_m2",
            "rooms",
            "living_area_m2",
        )
    )
    if not listing_like:
        for c in work.columns:
            cl = str(c).lower()
            if cl.startswith("district_") and "listing" in cl:
                continue
            if any(
                x in cl
                for x in (
                    "listing",
                    "object",
                    "flat",
                    "kvart",
                    "объяв",
                    "lot_id",
                    "ad_id",
                    "offer",
                )
            ):
                listing_like = True
                break
    if not listing_like and len(work) < 50:
        med = float(np.nanmedian(s)) if nn else float("nan")
        geo = "district_std" in work.columns or "district" in work.columns
        if (
            geo
            and len(work) >= 15
            and nn >= max(need_nn, min(10, len(work) // 2))
            and np.isfinite(med)
            and 30_000 < med < 15_000_000
        ):
            return True
        return False
    return True


def _object_csv_name_score(name: str) -> int:
    """Приоритет имён файлов при автопоиске объектного слоя (диск / zip)."""
    n = name.lower()
    score = 0
    for kw, w in (
        ("combined", 45),
        ("listing", 25),
        ("v10", 22),
        ("synthetic", 18),
        ("object", 12),
        ("real_plus", 15),
    ):
        if kw in n:
            score += w
    for kw in ("district", "market", "extension", "summary", "macro"):
        if kw in n:
            score -= 35
    return score


def _maybe_accept_object_dataframe(df: pd.DataFrame, source_name: str, base_note: str) -> pd.DataFrame | None:
    """Принять таблицу или отклонить; для имён из OBJECT_CANDIDATES — мягкий bypass если строк достаточно."""
    if df is None or len(df) < 1:
        return None
    if _df_is_plausible_object_layer(df):
        df.attrs["source_name"] = source_name
        df.attrs["source_note"] = base_note
        return df
    stem = Path(str(source_name)).stem
    if stem in _OBJECT_LAYER_STEMS and len(df) >= 3:
        df.attrs["source_name"] = source_name
        df.attrs["source_note"] = base_note + " [! по имени OBJECT_CANDIDATES; проверьте колонки в Parquet]"
        return df
    return None


def _secrets_object_csv_path() -> Path | None:
    try:
        sec = st.secrets
        for key in (
            "object_csv",
            "OBJECT_CSV",
            "object_layer_csv",
            "object_parquet",
            "OBJECT_PARQUET",
            "object_table",
            "object_layer_path",
            "OBJECT_LAYER_PATH",
            "ASTANA_OBJECT_PARQUET",
            "ASTANA_OBJECT_CSV",
        ):
            if key not in sec:
                continue
            raw = str(sec[key]).strip()
            if not raw:
                continue
            p = Path(raw).expanduser()
            cand = (BASE / p) if not p.is_absolute() else p
            if cand.is_file():
                return cand
    except Exception:
        pass
    return None


def _iter_object_csv_paths_disk() -> list[Path]:
    paths: list[Path] = []
    if not BASE.is_dir():
        return paths
    try:
        for pattern in ("*.csv", "*.parquet", "*.pq"):
            paths.extend(BASE.glob(pattern))
            for sub in BASE.iterdir():
                if sub.is_dir():
                    paths.extend(sub.glob(pattern))
    except OSError:
        return paths
    paths = list({p.resolve(): p for p in paths if p.is_file()}.values())

    def score_path(p: Path) -> int:
        return _object_csv_name_score(p.stem + ".csv")

    paths.sort(key=lambda p: (-score_path(p), p.name.lower()))
    return paths


def _read_table_zip_member(archive: Path, member: str) -> pd.DataFrame | None:
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            raw = zf.read(member)
        return _read_table_from_bytes(member, raw)
    except (zipfile.BadZipFile, OSError, ValueError, KeyError, pd.errors.ParserError):
        return None


def _zip_member_is_tabular(name: str) -> bool:
    n = name.lower()
    return n.endswith(".csv") or n.endswith(".parquet") or n.endswith(".pq")


def _iter_zip_csv_members_scored(chain: tuple[Path, ...]) -> list[tuple[int, Path, str]]:
    out: list[tuple[int, Path, str]] = []
    for arc in chain:
        try:
            with zipfile.ZipFile(arc, "r") as zf:
                for m in zf.namelist():
                    if "__MACOSX" in m or not _zip_member_is_tabular(m):
                        continue
                    stem_csv = Path(m).stem + ".csv"
                    sc = _object_csv_name_score(stem_csv)
                    if m.lower().endswith((".parquet", ".pq")):
                        sc += 3
                    out.append((sc, arc, m))
        except (zipfile.BadZipFile, OSError):
            continue
    out.sort(key=lambda t: (-t[0], t[2].lower()))
    return out


def _read_object_layer_by_known_filenames() -> pd.DataFrame | None:
    """
    Жёсткие имена из OBJECT_CANDIDATES: без эвристик «похоже / не похоже».
    Сначала Parquet/CSV в папке с app.py, затем те же имена в .zip (корень архива или basename).
    """
    chain = list_neighbor_zip_archives()
    for primary in OBJECT_CANDIDATES:
        for variant in _tabular_variants_object_layer(primary):
            for path in _loose_paths_for_data_variant(variant):
                if not path.is_file():
                    continue
                try:
                    df = _read_table_path(path)
                except Exception:
                    continue
                if df is None or len(df) < 1:
                    continue
                df.attrs["source_name"] = variant
                try:
                    rel = path.relative_to(BASE)
                    loc = str(rel)
                except ValueError:
                    loc = str(path)
                df.attrs["source_note"] = f"OBJECT_CANDIDATES ({loc})"
                return df
    for primary in OBJECT_CANDIDATES:
        for variant in _tabular_variants_object_layer(primary):
            for arc in chain:
                df = _read_table_from_zip(arc, variant)
                if df is None or len(df) < 1:
                    continue
                note = str(df.attrs.get("source_note", "") or "").strip()
                df.attrs["source_note"] = (note + " OBJECT_CANDIDATES (.zip)").strip()
                return df
    return None


def diagnose_object_layer_load_attempts() -> str:
    """Текст для «Статус данных»: пути, размер файла, ошибка чтения Parquet/CSV."""
    lines: list[str] = []
    try:
        lines.append(f"BASE: {BASE.resolve()}")
    except OSError:
        lines.append(f"BASE: {BASE}")

    lines.append("--- Google Drive (основной источник объектного слоя) ---")
    fid = _object_layer_drive_file_id()
    if not fid:
        lines.append("Drive отключён: ASTANA_OBJECT_LAYER_DRIVE_DISABLE=1 → используются локальные запасные источники.")
    else:
        lines.append(f"file_id: {fid}")
        lines.extend(_diagnose_google_drive_object_layer(fid))
        lines.append("Если скачивание исправили, а слой пустой — «Clear ML cache» (старый кэш с None).")

    try:
        p = _secrets_object_csv_path()
        if p is not None:
            ok = p.is_file()
            lines.append(f"Secrets → {p}  (файл есть: {ok})")
            if ok:
                try:
                    sz = p.stat().st_size
                    df = _read_table_path(p)
                    lines.append(f"  чтение: OK, строк={len(df)}, колонок={len(df.columns)}, байт={sz}")
                except Exception as e:
                    lines.append(f"  чтение: ОШИБКА {type(e).__name__}: {e}")
    except Exception as e:
        lines.append(f"Secrets: недоступны ({type(e).__name__}: {e})")

    lines.append("--- Локальные запасные копии (OBJECT_CANDIDATES) ---")
    found_file = False
    for primary in OBJECT_CANDIDATES:
        for variant in _tabular_variants_object_layer(primary):
            for path in _loose_paths_for_data_variant(variant):
                if not path.is_file():
                    continue
                found_file = True
                try:
                    rel = path.relative_to(BASE)
                    label = str(rel)
                except ValueError:
                    label = str(path)
                try:
                    sz = path.stat().st_size
                    df = _read_table_path(path)
                    lines.append(f"OK  {label}  rows={len(df)} cols={len(df.columns)} bytes={sz}")
                except Exception as e:
                    lines.append(f"ERR {label}  bytes={path.stat().st_size}  {type(e).__name__}: {e}")
    if not found_file:
        lines.append(
            "Файлы с именами из OBJECT_CANDIDATES (.parquet / .pq / .csv) не найдены в корне приложения "
            "и в подпапках на один уровень. Проверьте имя файла и что он в репозитории (не в .gitignore)."
        )
    return "\n".join(lines)


def _extract_google_drive_file_id_from_url(url: str) -> str | None:
    """Из ссылки вида https://drive.google.com/file/d/ID/view — извлекает ID."""
    if not url or not str(url).strip():
        return None
    u = str(url).strip()
    m = re.search(r"/file/d/([^/]+)/", u)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([^&]+)", u)
    return m.group(1) if m else None


def _object_layer_drive_file_id() -> str:
    """ID файла на Drive: Secrets / env / значение по умолчанию. Пустая строка — не качать с Drive."""
    if os.environ.get("ASTANA_OBJECT_LAYER_DRIVE_DISABLE", "").strip().lower() in ("1", "true", "yes", "on"):
        return ""
    env = os.environ.get("ASTANA_OBJECT_LAYER_DRIVE_ID", "").strip()
    if env:
        return env
    try:
        sec = st.secrets
        if "object_layer_drive_url" in sec:
            got = _extract_google_drive_file_id_from_url(str(sec["object_layer_drive_url"]))
            if got:
                return got
        for key in ("object_layer_drive_id", "OBJECT_LAYER_DRIVE_ID", "google_drive_object_layer_id"):
            if key in sec:
                v = str(sec[key]).strip()
                if v:
                    return v
    except Exception:
        pass
    return OBJECT_LAYER_DRIVE_DEFAULT_FILE_ID


def _gd_resolved_download_url(html: bytes) -> str | None:
    """
    Из HTML-страницы предупреждения Google Drive извлекает URL реальной загрузки
    (логика близка к gdown: форма #download-form, ссылка /uc?export=download, downloadUrl).
    """
    from html import unescape

    t = unescape(html.decode("utf-8", errors="replace"))

    m = re.search(r'href="(/uc\?export=download[^"]+)"', t)
    if m:
        path = m.group(1).replace("&amp;", "&")
        return "https://docs.google.com" + path if path.startswith("/") else path

    m = re.search(r"href='(/uc\?export=download[^']+)'", t)
    if m:
        path = m.group(1).replace("&amp;", "&")
        return "https://docs.google.com" + path if path.startswith("/") else path

    m = re.search(r'href="(https://drive\.google\.com/uc\?[^"]+)"', t)
    if m:
        return m.group(1).replace("&amp;", "&")

    m = re.search(r'href="(https://drive\.usercontent\.google\.com[^"]+)"', t)
    if m:
        return m.group(1).replace("&amp;", "&")

    m = re.search(r'"downloadUrl":"([^"]+)"', t)
    if m:
        u = m.group(1).replace("\\u003d", "=").replace("\\u0026", "&")
        return u

    def _parse_form(inner: str, action: str) -> str:
        action = action.replace("&amp;", "&")
        if action.startswith("/"):
            action = "https://drive.google.com" + action
        elif action.startswith("//"):
            action = "https:" + action
        parts = urllib.parse.urlsplit(action)
        q = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
        for im in re.finditer(r"<input\b[^>]*>", inner, re.I):
            tag = im.group(0)
            if "hidden" not in tag.lower():
                continue
            nm = re.search(r'name\s*=\s*["\']([^"\']+)["\']', tag, re.I)
            if not nm:
                continue
            vl = re.search(r'value\s*=\s*["\']([^"\']*)["\']', tag, re.I)
            q[nm.group(1)] = vl.group(1) if vl else ""
        new_query = urllib.parse.urlencode(list(q.items()))
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, parts.fragment))

    fm = re.search(
        r'<form[^>]*\bid=["\']download-form["\'][^>]*\saction=["\']([^"\']+)["\'][^>]*>(.*?)</form>',
        t,
        re.I | re.DOTALL,
    )
    if fm:
        try:
            return _parse_form(fm.group(2), fm.group(1))
        except Exception:
            pass

    fm2 = re.search(
        r'<form[^>]*\saction=["\']([^"\']+)["\'][^>]*\bid=["\']download-form["\'][^>]*>(.*?)</form>',
        t,
        re.I | re.DOTALL,
    )
    if fm2:
        try:
            return _parse_form(fm2.group(2), fm2.group(1))
        except Exception:
            pass

    return None


def _google_drive_download_bytes(file_id: str) -> bytes:
    """
    Скачивание публичного файла Google Drive.
    Для больших файлов первый ответ — HTML с confirm=… (не используем stream на первом шаге).
    """
    import requests

    ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    )
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": ua,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )

    def stream_body(resp) -> bytes:
        buf = BytesIO()
        for chunk in resp.iter_content(262_144):
            if chunk:
                buf.write(chunk)
        return buf.getvalue()

    def extract_confirm(html: bytes) -> str | None:
        for pat in (
            rb"confirm=([\w-]+)&",
            rb'name="confirm"\s+value="([\w-]+)"',
            rb"confirm=([\w-]+)&amp;",
            rb'id="download-form[^"]*"[^>]*action="[^"]*confirm=([\w-]+)',
        ):
            m = re.search(pat, html, re.I)
            if m:
                return m.group(1).decode("ascii", errors="ignore")
        return None

    def try_uc_host(base: str) -> bytes:
        """Пробуем параметры как в gdown (`id=`) и классический `export=download`."""
        for params in ({"id": file_id}, {"export": "download", "id": file_id}):
            r = session.get(base, params=params, timeout=180)
            r.raise_for_status()
            token = next((v for k, v in r.cookies.items() if str(k).startswith("download_warning")), None)
            if token:
                r2 = session.get(base, params={**params, "confirm": token}, stream=True, timeout=900)
                r2.raise_for_status()
                return stream_body(r2)

            cl = r.headers.get("Content-Length")
            if cl:
                try:
                    if int(cl) > 8_000_000:
                        return stream_body(r)
                except ValueError:
                    pass

            data = r.content
            low = data[:12000].lower()
            is_html = (
                b"<html" in low
                or b"<!doctype" in low
                or b"virus scan" in low
                or b"download anyway" in low
                or (len(data) < 500_000 and b"download-form" in data.lower())
            )
            if not is_html:
                return data

            follow = _gd_resolved_download_url(data)
            if follow:
                rf = session.get(follow, stream=True, timeout=900, allow_redirects=True)
                rf.raise_for_status()
                blob = stream_body(rf)
                if len(blob) < 2_000_000 and blob.lstrip().startswith(b"<"):
                    follow2 = _gd_resolved_download_url(blob)
                    if follow2 and follow2 != follow:
                        rf2 = session.get(follow2, stream=True, timeout=900, allow_redirects=True)
                        rf2.raise_for_status()
                        return stream_body(rf2)
                return blob

            conf = extract_confirm(data)
            if conf:
                r2 = session.get(base, params={**params, "confirm": conf}, stream=True, timeout=900)
                r2.raise_for_status()
                return stream_body(r2)

            rt = session.get(base, params={**params, "confirm": "t"}, stream=True, timeout=900)
            if rt.ok:
                bt = stream_body(rt)
                if bt and len(bt) > 100 and not bt.lstrip().startswith(b"<"):
                    return bt

        raise ValueError(
            "Не удалось разобрать HTML Google Drive (нет формы download-form / ссылки uc). "
            "Проверьте доступ к файлу «Всем, у кого есть ссылка»."
        )

    errs: list[str] = []
    for base in ("https://drive.google.com/uc", "https://docs.google.com/uc"):
        try:
            out = try_uc_host(base)
            if out and len(out) > 0:
                return out
        except Exception as e:
            errs.append(f"{base}: {type(e).__name__}: {e}")
            continue

    try:
        url = "https://drive.usercontent.google.com/download"
        r = session.get(url, params={"id": file_id, "export": "download"}, stream=False, timeout=180)
        r.raise_for_status()
        raw = r.content
        low = raw[:12000].lower()
        if raw and not (
            b"<html" in low
            or b"<!doctype" in low
            or b"virus scan" in low
            or b"download-form" in low
        ):
            if len(raw) > 50:
                return raw
        follow = _gd_resolved_download_url(raw)
        if follow:
            r2 = session.get(follow, stream=True, timeout=900, allow_redirects=True)
            r2.raise_for_status()
            return stream_body(r2)
        conf = extract_confirm(raw)
        if conf:
            r2 = session.get(
                url,
                params={"id": file_id, "export": "download", "confirm": conf},
                stream=True,
                timeout=900,
            )
            r2.raise_for_status()
            return stream_body(r2)
        errs.append("usercontent: HTML без распознанной ссылки загрузки")
    except Exception as e:
        errs.append(f"usercontent: {type(e).__name__}: {e}")

    raise RuntimeError(" | ".join(errs) if errs else "Google Drive: не удалось скачать файл")


@st.cache_data(ttl=21_600, show_spinner=True)
def _load_object_layer_from_google_drive_cached(file_id: str, _object_secret_tag: str = "") -> pd.DataFrame | None:
    """Кэш ~6 ч: большой CSV не качаем при каждом перезапуске виджета."""
    if not file_id:
        return None
    try:
        raw = _google_drive_download_bytes(file_id)
        if not raw or len(raw) < 50:
            return None
        df = _read_csv_flex_bytes(raw)
        if df is None or len(df) < 1:
            return None
        df.attrs["source_name"] = OBJECT_LAYER_DRIVE_DEFAULT_FILENAME
        df.attrs["source_note"] = f"Google Drive (id={file_id[:8]}…)"
        return df
    except Exception:
        return None


def _diagnose_google_drive_object_layer(fid: str) -> list[str]:
    """Подробности для «Статус данных» (без опоры на кэш с «тихим» None)."""
    out: list[str] = []
    if not fid:
        return out
    try:
        raw = _google_drive_download_bytes(fid)
        out.append(f"Скачивание: OK, байт={len(raw)}")
        if raw[:200].lstrip().startswith(b"<"):
            out.append("Предупреждение: тело похоже на HTML, не на CSV — проверьте ID и права доступа.")
            return out
        try:
            t = _read_csv_flex_bytes(raw)
            out.append(f"Разбор CSV: строк={len(t)}, колонок={len(t.columns)}")
        except Exception as e:
            out.append(f"Разбор CSV: {type(e).__name__}: {e}")
    except Exception as e:
        out.append(f"Скачивание: {type(e).__name__}: {e}")
    return out


@st.cache_data(show_spinner=False)
def load_object_layer_df(_data_revision: str = "", _object_secret_tag: str = ""):
    """
    Объектный слой: **сначала Google Drive** (ваш CSV по умолчанию), затем запасные источники, если Drive недоступен.
    Переопределение: Secrets `object_layer_drive_url` / `object_layer_drive_id`, env `ASTANA_OBJECT_LAYER_DRIVE_ID`.
    Только локально / без сети: env `ASTANA_OBJECT_LAYER_DRIVE_DISABLE=1` — тогда порядок: Secrets → диск / .zip → автопоиск.
    """
    drive_id = _object_layer_drive_file_id()
    if drive_id:
        gd = _load_object_layer_from_google_drive_cached(drive_id, _object_secret_tag)
        if gd is not None:
            return gd

    p = _secrets_object_csv_path()
    if p is not None:
        try:
            df = _read_table_path(p)
            if df is not None and len(df) >= 1:
                df.attrs["source_name"] = p.name
                df.attrs["source_note"] = "Streamlit secrets (явный путь)"
                return df
        except Exception:
            pass

    by_name = _read_object_layer_by_known_filenames()
    if by_name is not None:
        return by_name

    for path in _iter_object_csv_paths_disk():
        try:
            df = _read_table_path(path)
        except Exception:
            continue
        acc = _maybe_accept_object_dataframe(df, path.name, "автопоиск таблицы рядом с приложением")
        if acc is not None:
            return acc

    chain = list_neighbor_zip_archives()
    for _score, arc, member in _iter_zip_csv_members_scored(chain):
        df = _read_table_zip_member(arc, member)
        if df is None:
            continue
        acc = _maybe_accept_object_dataframe(df, Path(member).name, "автопоиск в .zip")
        if acc is not None:
            acc.attrs["source_archive"] = arc.name
            return acc

    return None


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

def _quality_from_r2(best_r2, best_direction=np.nan):
    if pd.isna(best_r2):
        quality = "unknown"
        note = "Best model selected by backtest, but R² is unavailable."
    elif best_r2 < 0:
        quality = "weak"
        note = "Точный прогноз величины роста слабый: модель хуже или сопоставима с простым средним сценарием. Используйте результат как инвестиционный рейтинг, а не как точную оценку будущей цены."
    elif best_r2 < 0.05:
        quality = "low"
        note = "Точный прогноз величины роста слабый: модель лишь немного лучше простого среднего сценария. Используйте результат как инвестиционный рейтинг, а не как точную оценку будущей цены."
    elif best_r2 < 0.20:
        quality = "moderate"
        note = "Moderate forecast signal: model has measurable but still limited explanatory power."
    else:
        quality = "acceptable"
        note = "Forecast signal is acceptable for dashboard-level analysis."

    if pd.notna(best_direction) and best_direction >= 0.80 and quality in {"weak", "low"}:
        note += " Directional accuracy is high, so the model may be more useful for direction/ranking than exact price growth."
    return quality, note


def choose_forecast_roles(metrics_df: pd.DataFrame, all_eval_preds: dict):
    """
    Forecast Engine v4 role selection.

    A real-estate monthly panel can have weak exact-price predictability but still
    useful directional signal. Therefore the engine separates:
    - precision_model: lowest RMSE, useful for controlling large errors;
    - magnitude_model: lowest MAE, useful for typical price-growth magnitude;
    - direction_model: highest Direction, useful for ranking and risk-on/risk-off view;
    - final_model: conservative exact-price model.

    If R² is weak/low, final price forecast uses the MAE winner rather than an
    aggressive ensemble. Ranking still uses the direction model.
    """
    fallback = next(iter(all_eval_preds.keys())) if all_eval_preds else "unavailable"

    if metrics_df is None or metrics_df.empty:
        return {
            "precision_model": fallback,
            "magnitude_model": fallback,
            "direction_model": fallback,
            "final_model": fallback,
            "forecast_mode": "fallback",
            "forecast_quality": "unknown",
            "forecast_quality_note": "No model comparison table was available.",
        }

    work = metrics_df.copy()
    for c in ["RMSE", "MAE", "R2", "Direction"]:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    work = work[work["model"].isin(list(all_eval_preds.keys()))].copy()
    work = work.dropna(subset=["RMSE", "MAE"])
    if work.empty:
        return {
            "precision_model": fallback,
            "magnitude_model": fallback,
            "direction_model": fallback,
            "final_model": fallback,
            "forecast_mode": "fallback",
            "forecast_quality": "unknown",
            "forecast_quality_note": "No valid RMSE/MAE values were available.",
        }

    precision_row = work.sort_values(["RMSE", "MAE"], ascending=[True, True]).iloc[0]
    magnitude_row = work.sort_values(["MAE", "RMSE"], ascending=[True, True]).iloc[0]

    direction_work = work.copy()
    direction_work["Direction_sort"] = direction_work["Direction"].fillna(-1.0)
    direction_row = direction_work.sort_values(
        ["Direction_sort", "RMSE", "MAE"],
        ascending=[False, True, True],
    ).iloc[0]

    precision_model = str(precision_row["model"])
    magnitude_model = str(magnitude_row["model"])
    direction_model = str(direction_row["model"])

    best_r2 = precision_row.get("R2", np.nan)
    best_direction = direction_row.get("Direction", np.nan)
    quality, note = _quality_from_r2(best_r2, best_direction)

    if quality in {"weak", "low", "unknown"}:
        final_model = magnitude_model
        forecast_mode = "conservative_magnitude"
        note += f" Для сценарной цены используется модель с наименьшей средней ошибкой. Для рейтинга районов используется модель с лучшим направленным сигналом. (Scenario model: {magnitude_model}; direction model: {direction_model})"
    else:
        final_model = precision_model
        forecast_mode = "precision"
        note += f" Для сценарной цены используется модель с наименьшей средней ошибкой. Для рейтинга районов используется модель с лучшим направленным сигналом. (Scenario model: {precision_model}; direction model: {direction_model})"

    return {
        "precision_model": precision_model,
        "magnitude_model": magnitude_model,
        "direction_model": direction_model,
        "final_model": final_model,
        "forecast_mode": forecast_mode,
        "forecast_quality": quality,
        "forecast_quality_note": note,
    }


def choose_final_forecast_model(metrics_df: pd.DataFrame, all_eval_preds: dict):
    """
    Backward-compatible wrapper used by older code paths.
    """
    roles = choose_forecast_roles(metrics_df, all_eval_preds)
    return roles["final_model"], roles["forecast_quality"], roles["forecast_quality_note"]


def _magnitude_reliability_weight(quality: str, best_r2: float) -> float:
    """
    Reliability weight for exact-growth magnitude.
    Lower quality => stronger shrinkage toward market scenario.
    """
    q = str(quality or "unknown").lower()
    if q == "acceptable":
        base = 0.82
    elif q == "moderate":
        base = 0.62
    elif q == "low":
        base = 0.40
    elif q == "weak":
        base = 0.25
    else:
        base = 0.35

    r2 = pd.to_numeric(best_r2, errors="coerce")
    if pd.notna(r2):
        # Smoothly increase trust with better explanatory power.
        base = float(np.clip(base + 0.25 * np.clip(r2, -0.1, 0.4), 0.20, 0.90))
    return float(np.clip(base, 0.20, 0.90))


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
    if LGBMRegressor is not None:
        sklearn_candidates["LightGBM TS"] = LGBMRegressor(
            n_estimators=700,
            learning_rate=0.03,
            max_depth=-1,
            num_leaves=31,
            min_child_samples=15,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="regression",
        )

    for name, base_model in sklearn_candidates.items():
        try:
            pipe = _make_sklearn_pipeline(base_model, X_train)
            pipe.fit(X_train, y_train)
            models[name] = {"kind": "sklearn", "model": pipe, "feature_cols": feature_cols}
            predictions[name] = pipe.predict(X_test)
        except Exception:
            # Keep dashboard robust even if a candidate model fails on a local sklearn version.
            pass

    # Optional LightGBM quantile models for scenario forecast (P10/P50/P90).
    quantile_test = {}
    quantile_current = {}
    if LGBMRegressor is not None:
        try:
            q10_model = _make_sklearn_pipeline(
                LGBMRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=-1,
                    num_leaves=31,
                    min_child_samples=15,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                    objective="quantile",
                    alpha=0.10,
                ),
                X_train,
            )
            q50_model = _make_sklearn_pipeline(
                LGBMRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=-1,
                    num_leaves=31,
                    min_child_samples=15,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                    objective="quantile",
                    alpha=0.50,
                ),
                X_train,
            )
            q90_model = _make_sklearn_pipeline(
                LGBMRegressor(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=-1,
                    num_leaves=31,
                    min_child_samples=15,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=42,
                    objective="quantile",
                    alpha=0.90,
                ),
                X_train,
            )
            q10_model.fit(X_train, y_train)
            q50_model.fit(X_train, y_train)
            q90_model.fit(X_train, y_train)
            quantile_test["q10"] = q10_model.predict(X_test)
            quantile_test["q50"] = q50_model.predict(X_test)
            quantile_test["q90"] = q90_model.predict(X_test)
            models["LightGBM Quantile P10"] = {"kind": "sklearn", "model": q10_model, "feature_cols": feature_cols}
            models["LightGBM Quantile P50"] = {"kind": "sklearn", "model": q50_model, "feature_cols": feature_cols}
            models["LightGBM Quantile P90"] = {"kind": "sklearn", "model": q90_model, "feature_cols": feature_cols}
        except Exception:
            quantile_test = {}

    baselines = _baseline_predictions(test, months_ahead)
    all_eval_preds = {**baselines, **predictions}

    ml_pred_stack = np.column_stack([v for v in predictions.values()]) if predictions else None
    if ml_pred_stack is not None:
        all_eval_preds["ML Ensemble"] = np.nanmean(ml_pred_stack, axis=1)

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

    # Forecast Engine v4 policy: separate exact-magnitude, precision and direction roles.
    # This is important when R² is low but Direction is high.
    forecast_roles = choose_forecast_roles(metrics_df, all_eval_preds)
    final_name = forecast_roles["final_model"]
    precision_name = forecast_roles["precision_model"]
    magnitude_name = forecast_roles["magnitude_model"]
    direction_name = forecast_roles["direction_model"]
    forecast_mode = forecast_roles["forecast_mode"]
    forecast_quality = forecast_roles["forecast_quality"]
    forecast_quality_note = forecast_roles["forecast_quality_note"]
    final_test_pred = all_eval_preds[final_name]
    final_row = metrics_df[metrics_df["model"] == final_name] if "model" in metrics_df.columns else pd.DataFrame()
    if final_row.empty and not metrics_df.empty:
        final_row = metrics_df.iloc[[0]]
    final_r2 = pd.to_numeric(final_row["R2"], errors="coerce").iloc[0] if not final_row.empty and "R2" in final_row.columns else np.nan

    # Reliable Magnitude Layer:
    # 1) calibrate raw model output on backtest (bias + slope),
    # 2) shrink to market mean scenario when quality is weak/low.
    y_test_arr = np.asarray(y_test, dtype=float)
    pred_test_arr = np.asarray(final_test_pred, dtype=float)
    valid_mask = np.isfinite(y_test_arr) & np.isfinite(pred_test_arr)

    cal_slope = 1.0
    cal_intercept = 0.0
    if valid_mask.sum() >= 8:
        x = pred_test_arr[valid_mask]
        y = y_test_arr[valid_mask]
        if np.nanstd(x) > 1e-9:
            try:
                cal_slope, cal_intercept = np.polyfit(x, y, 1)
            except Exception:
                cal_slope, cal_intercept = 1.0, float(np.nanmean(y - x))
        else:
            cal_intercept = float(np.nanmean(y - x))
    elif valid_mask.sum() > 0:
        cal_intercept = float(np.nanmean(y_test_arr[valid_mask] - pred_test_arr[valid_mask]))

    # Hard clamp on calibration to prevent extrapolation blow-ups on tiny test sets.
    # Without this, a linear model (e.g. Ridge) at long horizons can produce
    # raw predictions far outside [-1, 1] which calibration then amplifies into
    # exp(...) -> inf or -100%.
    cal_slope = float(np.clip(cal_slope, 0.25, 1.75))
    cal_intercept = float(np.clip(cal_intercept, -0.30, 0.30))

    train_target = pd.to_numeric(train[target_col], errors="coerce")
    market_mean_log_growth = float(train_target.mean()) if train_target.notna().any() else 0.0
    reliability_weight = _magnitude_reliability_weight(forecast_quality, final_r2)

    # Safe log-growth bound for the horizon, based on the training distribution.
    # Covers ~4 sigma around the training mean, but always at least ±50% in price.
    train_target_std = float(train_target.std()) if train_target.notna().any() else 0.0
    if not np.isfinite(train_target_std) or train_target_std <= 0:
        train_target_std = 0.05
    log_growth_cap = max(0.4, 4.0 * train_target_std)
    log_growth_low = market_mean_log_growth - log_growth_cap
    log_growth_high = market_mean_log_growth + log_growth_cap

    def _sanitize_log_growth(raw_pred):
        arr = np.asarray(raw_pred, dtype=float).copy()
        non_finite = ~np.isfinite(arr)
        if non_finite.any():
            arr[non_finite] = market_mean_log_growth
        return np.clip(arr, log_growth_low, log_growth_high)

    def _reliable_log_growth(raw_pred):
        arr = _sanitize_log_growth(raw_pred)
        calibrated = cal_intercept + cal_slope * arr
        calibrated = np.clip(calibrated, log_growth_low, log_growth_high)
        reliable = reliability_weight * calibrated + (1.0 - reliability_weight) * market_mean_log_growth
        return reliable, calibrated

    residuals = np.asarray(y_test, dtype=float) - np.asarray(final_test_pred, dtype=float)
    residual_std = float(np.nanstd(residuals)) if len(residuals) else 0.0
    if not np.isfinite(residual_std) or residual_std <= 0:
        residual_std = float(metrics_df.iloc[0]["RMSE"]) if not metrics_df.empty else 0.0

    test_out = test[["district", "month", "district_price_per_m2", target_col]].copy()
    test_out["actual_growth_pct"] = (np.exp(test_out[target_col]) - 1.0) * 100.0
    test_reliable_log, test_calibrated_log = _reliable_log_growth(final_test_pred)
    test_out["reliable_growth_pct"] = (np.exp(test_reliable_log) - 1.0) * 100.0
    test_out["calibrated_growth_pct"] = (np.exp(test_calibrated_log) - 1.0) * 100.0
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

    if quantile_test:
        try:
            quantile_current["q10"] = _sanitize_log_growth(models["LightGBM Quantile P10"]["model"].predict(current[feature_cols]))
            quantile_current["q50"] = _sanitize_log_growth(models["LightGBM Quantile P50"]["model"].predict(current[feature_cols]))
            quantile_current["q90"] = _sanitize_log_growth(models["LightGBM Quantile P90"]["model"].predict(current[feature_cols]))
        except Exception:
            quantile_current = {}

    # Sanitize every model's "current month" prediction before it propagates
    # into ranking, charts and confidence bands. Linear models (Ridge) can
    # extrapolate to ±10^1+ log units on out-of-sample rows at longer horizons.
    for _name in list(current_predictions.keys()):
        current_predictions[_name] = _sanitize_log_growth(current_predictions[_name])

    ml_current_names = [name for name in predictions.keys() if name in current_predictions]
    if ml_current_names:
        current_predictions["ML Ensemble"] = _sanitize_log_growth(
            np.nanmean(
                np.column_stack([current_predictions[name] for name in ml_current_names]),
                axis=1,
            )
        )

    if final_name in current_predictions:
        final_current_pred = current_predictions[final_name]
    elif "ML Ensemble" in current_predictions:
        final_current_pred = current_predictions["ML Ensemble"]
        final_name = "ML Ensemble"
    else:
        final_current_pred = next(iter(current_predictions.values()))

    # Out-of-distribution guard. Some models (especially linear ones like Ridge)
    # can pass backtest but still extrapolate wildly on the latest panel row
    # when that row is far in the future relative to the training window. If the
    # chosen "final model" saturates against the clip bounds on most districts,
    # we replace it with the best tree-based model whose current predictions sit
    # inside the training distribution. Tree models do not extrapolate, so they
    # are inherently safer for out-of-sample horizons.
    _tree_model_names = [
        n for n in ("CatBoost TS", "LightGBM TS", "RandomForest TS", "ExtraTrees TS", "ML Ensemble")
        if n in current_predictions
    ]

    def _saturation_share(pred):
        arr = np.asarray(pred, dtype=float)
        if arr.size == 0:
            return 0.0
        tol = 1e-6
        hit_high = arr >= (log_growth_high - tol)
        hit_low = arr <= (log_growth_low + tol)
        return float((hit_high | hit_low).mean())

    if _saturation_share(final_current_pred) >= 0.5 and _tree_model_names:
        for cand in _tree_model_names:
            cand_pred = current_predictions[cand]
            if _saturation_share(cand_pred) < 0.5:
                final_name = cand
                final_current_pred = cand_pred
                forecast_mode = (forecast_mode or "") + " (OOD fallback to tree model)"
                break

    direction_current_pred = current_predictions.get(direction_name, final_current_pred)
    magnitude_current_pred = current_predictions.get(magnitude_name, final_current_pred)
    precision_current_pred = current_predictions.get(precision_name, final_current_pred)

    # Same OOD guard for the role-specific models.
    if _saturation_share(direction_current_pred) >= 0.5 and _tree_model_names:
        for cand in _tree_model_names:
            if _saturation_share(current_predictions[cand]) < 0.5:
                direction_name = cand
                direction_current_pred = current_predictions[cand]
                break
    if _saturation_share(magnitude_current_pred) >= 0.5 and _tree_model_names:
        for cand in _tree_model_names:
            if _saturation_share(current_predictions[cand]) < 0.5:
                magnitude_name = cand
                magnitude_current_pred = current_predictions[cand]
                break
    if _saturation_share(precision_current_pred) >= 0.5 and _tree_model_names:
        for cand in _tree_model_names:
            if _saturation_share(current_predictions[cand]) < 0.5:
                precision_name = cand
                precision_current_pred = current_predictions[cand]
                break

    forecast = current[["district", "month", "district_price_per_m2"]].copy()
    forecast["forecast_month"] = forecast["month"] + pd.DateOffset(months=months_ahead)
    forecast["final_model"] = final_name
    forecast["forecast_mode"] = forecast_mode
    forecast["precision_model"] = precision_name
    forecast["magnitude_model"] = magnitude_name
    forecast["direction_model"] = direction_name
    reliable_current_log, calibrated_current_log = _reliable_log_growth(final_current_pred)
    forecast["pred_log_growth_raw"] = final_current_pred
    forecast["pred_log_growth_calibrated"] = calibrated_current_log
    forecast["pred_log_growth"] = reliable_current_log
    forecast["precision_log_growth"] = precision_current_pred
    forecast["magnitude_log_growth"] = magnitude_current_pred
    forecast["direction_log_growth"] = direction_current_pred
    forecast["pred_growth_pct"] = (np.exp(forecast["pred_log_growth"]) - 1.0) * 100.0
    forecast["precision_growth_pct"] = (np.exp(forecast["precision_log_growth"]) - 1.0) * 100.0
    forecast["magnitude_growth_pct"] = (np.exp(forecast["magnitude_log_growth"]) - 1.0) * 100.0
    forecast["direction_growth_pct"] = (np.exp(forecast["direction_log_growth"]) - 1.0) * 100.0
    forecast["pred_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(forecast["pred_log_growth"])

    z = 1.64
    forecast["lower_growth_pct"] = (np.exp(forecast["pred_log_growth"] - z * residual_std) - 1.0) * 100.0
    forecast["upper_growth_pct"] = (np.exp(forecast["pred_log_growth"] + z * residual_std) - 1.0) * 100.0
    forecast["lower_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(forecast["pred_log_growth"] - z * residual_std)
    forecast["upper_price_per_m2"] = forecast["district_price_per_m2"] * np.exp(forecast["pred_log_growth"] + z * residual_std)
    if {"q10", "q50", "q90"}.issubset(quantile_current.keys()):
        q10_rel, _ = _reliable_log_growth(quantile_current["q10"])
        q50_rel, _ = _reliable_log_growth(quantile_current["q50"])
        q90_rel, _ = _reliable_log_growth(quantile_current["q90"])
        forecast["conservative_growth_pct"] = (np.exp(q10_rel) - 1.0) * 100.0
        forecast["base_growth_pct"] = (np.exp(q50_rel) - 1.0) * 100.0
        forecast["upside_growth_pct"] = (np.exp(q90_rel) - 1.0) * 100.0
        forecast["scenario_source"] = "lightgbm_quantile"
    else:
        scenario_half_band = 0.5 * z * residual_std
        forecast["conservative_growth_pct"] = (np.exp(forecast["pred_log_growth"] - scenario_half_band) - 1.0) * 100.0
        forecast["base_growth_pct"] = forecast["pred_growth_pct"]
        forecast["upside_growth_pct"] = (np.exp(forecast["pred_log_growth"] + scenario_half_band) - 1.0) * 100.0
        forecast["scenario_source"] = "residual_band"

    for name, pred in current_predictions.items():
        safe_name = name.replace(" ", "_").replace("-", "_")
        forecast[f"{safe_name}_growth_pct"] = (np.exp(pred) - 1.0) * 100.0

    # Ranking: when exact R² is weak, use directional ranking more heavily
    # and keep the exact price forecast conservative.
    uncertainty_penalty = (forecast["upper_growth_pct"] - forecast["lower_growth_pct"]).abs()
    forecast["confidence_width_pct"] = uncertainty_penalty

    pred_rank_pct = pd.to_numeric(forecast["pred_growth_pct"], errors="coerce").rank(pct=True).fillna(0.5) * 100.0
    direction_rank_pct = pd.to_numeric(forecast["direction_growth_pct"], errors="coerce").rank(pct=True).fillna(0.5) * 100.0
    magnitude_rank_pct = pd.to_numeric(forecast["magnitude_growth_pct"], errors="coerce").rank(pct=True).fillna(0.5) * 100.0

    if forecast_quality in {"weak", "low", "unknown"}:
        forecast["investment_score"] = (
            0.45 * direction_rank_pct
            + 0.30 * magnitude_rank_pct
            + 0.15 * pred_rank_pct
            + 0.10 * forecast["direction_growth_pct"].clip(lower=-20, upper=20)
            - 0.10 * uncertainty_penalty
        )
    else:
        forecast["investment_score"] = (
            0.40 * pred_rank_pct
            + 0.30 * direction_rank_pct
            + 0.20 * forecast["pred_growth_pct"].clip(lower=-20, upper=20)
            - 0.10 * uncertainty_penalty
        )

    forecast["investment_score"] = pd.to_numeric(forecast["investment_score"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    forecast["investment_score"] = forecast["investment_score"].fillna(forecast["investment_score"].median() if forecast["investment_score"].notna().any() else 0.0)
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
        "precision_model": precision_name,
        "magnitude_model": magnitude_name,
        "direction_model": direction_name,
        "forecast_mode": forecast_mode,
        "forecast_quality": forecast_quality,
        "forecast_quality_note": forecast_quality_note,
        "reliability_weight": reliability_weight,
        "market_mean_log_growth": market_mean_log_growth,
        "calibration_slope": float(cal_slope),
        "calibration_intercept": float(cal_intercept),
        "quantile_available": bool(quantile_test),
        "scenario_source": str(forecast["scenario_source"].iloc[0]) if "scenario_source" in forecast.columns and not forecast.empty else "residual_band",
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
            "Прогноз районов",
            "Оценка объектов",
            "Поиск аномалий",
            "Инвестиционный рейтинг",
        ],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("District rows", fmt_int(0 if district_df is None else len(district_df)), "Районный слой")
    with c2:
        metric_card("Строк в объектном слое", fmt_int(0 if object_df is None else len(object_df)), "Объектный слой")
    with c3:
        metric_card("Строк в рыночном слое", fmt_int(0 if market_df is None else len(market_df)), "Рыночный слой")
    with c4:
        loaded = sum([district_df is not None, object_df is not None, market_df is not None])
        metric_card("Покрытие данных", f"{loaded}/3", "Загруженные источники")

    section("Executive snapshot", "Краткая сводка по текущему состоянию приложения и доступным аналитическим модулям.")

    soft_card(
        f"""
        <b>Статус источников:</b><br>
        {status_badge(district_df is not None, "District dataset")}<br>
        {status_badge(object_df is not None, "Объектный слой")}<br>
        {status_badge(market_df is not None, "Рыночный слой")}<br><br>
        <span class="small-muted">
        Папка приложения: {BASE}
        </span>
        """
    )

    if district_df is not None or object_df is not None:
        section("Быстрый рыночный срез по районам")
        quick_slice, quick_source, quick_note = build_quick_market_slice(district_df, object_df, min_objects=5)

        if quick_slice.empty:
            st.warning(quick_note)
        else:
            st.caption(quick_note)

            c1, c2, c3 = st.columns(3)
            with c1:
                metric_card("Slice source", quick_source, "Источник графика")
            with c2:
                metric_card("Districts", fmt_int(quick_slice["district"].nunique()), "Районов в срезе")
            with c3:
                if "median_ppm2" in quick_slice.columns:
                    spread = quick_slice["median_ppm2"].max() - quick_slice["median_ppm2"].min()
                    base = quick_slice["median_ppm2"].median()
                    spread_pct = spread / base * 100.0 if base else np.nan
                    metric_card("Spread", fmt_pct(spread_pct, 2), "Разброс медиан")

            top = quick_slice.sort_values("median_ppm2", ascending=False).head(15)
            fig = px.bar(
                top.sort_values("median_ppm2", ascending=True),
                x="median_ppm2",
                y="district",
                orientation="h",
                title="Медианная цена за м² по районам",
                labels={"district": "Район", "median_ppm2": "KZT/м²"},
                hover_data=[c for c in ["objects", "mean_ppm2", "q25_ppm2", "q75_ppm2"] if c in top.columns],
            )
            st.plotly_chart(apply_plotly_theme(fig, height=540), use_container_width=True)

            table = top[["district", "objects", "median_ppm2", "mean_ppm2", "q25_ppm2", "q75_ppm2"]].copy()
            st.dataframe(
                table.style.format(
                    {
                        "median_ppm2": "{:,.0f}",
                        "mean_ppm2": "{:,.0f}",
                        "q25_ppm2": "{:,.0f}",
                        "q75_ppm2": "{:,.0f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    if object_df is not None:
        section("Структура объектного слоя")
        work = prepare_object_work(object_df)
        cols = st.columns(3)
        with cols[0]:
            if "price_per_m2_kzt" in work.columns:
                st.metric("Медианная цена за м²", f"{fmt_int(work['price_per_m2_kzt'].median())} KZT")
        with cols[1]:
            if "area_m2" in work.columns:
                st.metric("Медианная площадь", f"{fmt_float(work['area_m2'].median(), 1)} м²")
        with cols[2]:
            if "district" in work.columns:
                st.metric("Районов", fmt_int(work["district"].nunique()))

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
        "Центр контроля данных",
        "Проверка, какие таблицы подключены к дашборду и сколько в них строк.",
        badges=["Статус данных", "Источники"],
    )

    neighbor_zips = list_neighbor_zip_archives()

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card(
            "Районный слой",
            fmt_int(0 if district_df is None else len(district_df)),
            "Таблица по районам",
        )
    with c2:
        metric_card(
            "Объектный слой",
            fmt_int(0 if object_df is None else len(object_df)),
            "Объявления и оценка объектов",
        )
    with c3:
        metric_card(
            "Рыночный слой",
            fmt_int(0 if market_df is None else len(market_df)),
            "Рыночный временной ряд",
        )

    section("Загруженные источники")
    source_rows = [
        {
            "Слой": "Районный",
            "Статус": "загружен" if district_df is not None else "отсутствует",
            "Строк": 0 if district_df is None else len(district_df),
            "Источник": _format_source_file(district_df),
        },
        {
            "Слой": "Объектный",
            "Статус": "загружен" if object_df is not None else "отсутствует",
            "Строк": 0 if object_df is None else len(object_df),
            "Источник": _format_source_file(object_df),
        },
        {
            "Слой": "Рыночный",
            "Статус": "загружен" if market_df is not None else "отсутствует",
            "Строк": 0 if market_df is None else len(market_df),
            "Источник": _format_source_file(market_df),
        },
    ]
    st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)

    if object_df is None:
        st.warning(
            "Объектный слой не загружен. По умолчанию данные берутся с **Google Drive**; "
            "файл должен быть доступен по ссылке для просмотра. "
            "После исправления нажмите **Clear ML cache** в боковой панели."
        )
        with st.expander("Подробнее (для администратора)", expanded=False):
            st.code(diagnose_object_layer_load_attempts(), language="text")

    if neighbor_zips:
        zip_names = ", ".join(p.name for p in neighbor_zips)
        st.caption(f"Дополнительно найдены архивы: {zip_names}")

    with st.expander("Содержимое папки приложения", expanded=False):
        rows = []
        for p in sorted(BASE.iterdir()):
            rows.append(
                {
                    "Имя": p.name,
                    "Тип": "папка" if p.is_dir() else "файл",
                    "Размер, КБ": "" if p.is_dir() else round(p.stat().st_size / 1024, 1),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Папка пуста.")


def page_district_forecast(district_df):
    hero(
        "Инвестиционный сигнальный движок",
        "Модель используется не как точный предсказатель цены, а как система ранжирования районов по вероятности роста и направленному инвестиционному сигналу.",
        badges=["Forecast Engine v5 / Investment Signal Engine", "Ранжирование районов", "Направленный сигнал", "Панельный временной ряд", "Доверительный коридор"],
    )

    if district_df is None:
        st.error(
            "Районный датасет не найден. Добавьте CSV в папку приложения, в подпапку на один уровень, "
            "или в **.zip** (только расширение .zip) в этих местах; имя файла внутри архива — как в списке кандидатов в коде."
        )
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

    with st.spinner("Forecast Engine v5: строю лаги, обучаю модели и собираю инвестиционный сигнал по районам..."):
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
        k1.metric("Финальная модель", split_info["final_model"])
        k2.metric("RMSE", fmt_float(final_row.iloc[0]["RMSE"], 4))
        k3.metric("MAE", fmt_float(final_row.iloc[0]["MAE"], 4))
        k4.metric("Direction", fmt_pct(final_row.iloc[0]["Direction"] * 100.0, 2))

        k5, k6, k7, k8 = st.columns(4)
        k5.metric("Строк в обучении", fmt_int(split_info["train_rows"]))
        k6.metric("Строк в тесте", fmt_int(split_info["test_rows"]))
        k7.metric("Признаков", fmt_int(split_info["feature_count"]))
        k8.metric("Качество сигнала", split_info.get("forecast_quality", "unknown"))

    quality = split_info.get("forecast_quality", "unknown")
    forecast = forecast.copy()
    direction_best = pd.to_numeric(metrics_df.get("Direction"), errors="coerce").max() if "Direction" in metrics_df.columns else np.nan
    if "prob_up_directional" not in forecast.columns:
        if "prob_up_3m" in forecast.columns:
            forecast["prob_up_directional"] = pd.to_numeric(forecast["prob_up_3m"], errors="coerce")
        elif "direction_growth_pct" in forecast.columns:
            forecast["prob_up_directional"] = pd.to_numeric(forecast["direction_growth_pct"], errors="coerce").rank(pct=True)
        else:
            forecast["prob_up_directional"] = np.nan

    if "direction_classifier_model" not in forecast.columns:
        forecast["direction_classifier_model"] = split_info.get("direction_classifier_model", split_info.get("direction_model", "—"))

    if "direction_signal" not in forecast.columns:
        p = pd.to_numeric(forecast.get("prob_up_directional"), errors="coerce")
        g = pd.to_numeric(forecast.get("direction_growth_pct"), errors="coerce")
        forecast["direction_signal"] = np.select(
            [
                ((p >= 0.70) | (g >= 3.0)),
                ((p >= 0.58) | (g >= 1.0)),
                ((p >= 0.45) | (g >= -0.5)),
            ],
            ["strong_upside", "upside", "neutral"],
            default="weak",
        )
    forecast["signal_ru"] = forecast["direction_signal"].map(
        {
            "strong_upside": "Сильный положительный сигнал",
            "upside": "Положительный сигнал",
            "neutral": "Нейтральный сигнал",
            "weak": "Слабый сигнал",
        }
    ).fillna("Слабый сигнал")

    section("Ключевая инвестиционная сводка", "Ключевой вывод: точность величины роста ограничена, но направленный сигнал полезен для ранжирования районов.")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        metric_card(
            "Точный прогноз цены",
            str(quality).capitalize(),
            "Точный % роста — это сценарный ориентир, а не прецизионный прогноз.",
        )
    with s2:
        metric_card(
            "Направленный сигнал",
            fmt_pct(float(direction_best) * 100.0, 1) if pd.notna(direction_best) else "—",
            "Модель лучше подходит для направления и ранжирования.",
        )
    with s3:
        metric_card("Лучшее применение", "Ранжирование районов", "Используйте вероятность и направленную оценку.")
    with s4:
        metric_card(
            "Режим прогноза",
            split_info.get("forecast_mode", "—"),
            "Консервативный режим при слабом R² регрессии.",
        )
    s5, s6, s7 = st.columns(3)
    with s5:
        metric_card(
            "Надёжность величины",
            "High" if split_info.get("reliability_weight", 0) >= 0.70 else ("Medium" if split_info.get("reliability_weight", 0) >= 0.50 else "Conservative"),
            "Слой надёжности калибрует и сжимает прогноз величины роста.",
        )
    with s6:
        metric_card("Вес надёжности", fmt_float(split_info.get("reliability_weight", np.nan), 2), "Чем выше, тем больше доверие к величине прогноза.")
    with s7:
        metric_card("Рыночный якорь", fmt_pct((np.exp(split_info.get("market_mean_log_growth", 0.0)) - 1.0) * 100.0, 2), "Долгосрочный рыночный сценарий.")

    if quality in {"weak", "low"}:
        st.info("Модель не должна использоваться как точный прогноз процента роста. Основное применение — ранжирование районов по вероятности положительного движения и относительной силе.")
    else:
        quality_note = split_info.get("forecast_quality_note", "")
        if quality_note:
            st.info(quality_note)

    if pd.notna(direction_best) and float(direction_best) >= 0.80:
        st.success("Точность направления высокая. Сигнал полезен для ранжирования районов даже при слабом точном прогнозе величины роста.")

    section("Инвестиционный рейтинг", "Рейтинг учитывает вероятность роста, направленный сигнал, сценарный прогноз и штраф за неопределённость.")

    ranking_cols = [
        "rank", "district", "investment_score", "prob_up_directional",
        "direction_signal", "signal_ru", "pred_growth_pct",
        "conservative_growth_pct", "base_growth_pct", "upside_growth_pct",
        "direction_growth_pct", "magnitude_growth_pct",
        "lower_growth_pct", "upper_growth_pct", "confidence_width_pct",
        "forecast_mode", "final_model", "direction_model",
        "direction_classifier_model", "district_price_per_m2",
        "pred_price_per_m2", "lower_price_per_m2", "upper_price_per_m2",
    ]
    ranking_cols = [c for c in ranking_cols if c in forecast.columns]
    ranking = forecast[ranking_cols].copy().sort_values("rank").head(top_n) if "rank" in forecast.columns else forecast[ranking_cols].copy().head(top_n)

    fmt_dict = {}
    for c in ["prob_up_directional"]:
        if c in ranking.columns:
            fmt_dict[c] = "{:.1%}"
    for c in ["pred_growth_pct", "conservative_growth_pct", "base_growth_pct", "upside_growth_pct", "direction_growth_pct", "magnitude_growth_pct", "lower_growth_pct", "upper_growth_pct", "confidence_width_pct"]:
        if c in ranking.columns:
            fmt_dict[c] = "{:.2f}%"
    for c in ["district_price_per_m2", "pred_price_per_m2", "lower_price_per_m2", "upper_price_per_m2"]:
        if c in ranking.columns:
            fmt_dict[c] = "{:,.0f}"
    if "investment_score" in ranking.columns:
        fmt_dict["investment_score"] = "{:.2f}"

    st.dataframe(
        ranking.style.format(fmt_dict),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("Рейтинг учитывает вероятность роста, направленный сигнал, сценарный прогноз и штраф за неопределённость.")
    if {"district", "investment_score"}.issubset(ranking.columns):
        hover_cols = [c for c in ["prob_up_directional", "direction_signal", "pred_growth_pct", "lower_growth_pct", "upper_growth_pct", "confidence_width_pct"] if c in ranking.columns]
        fig_rank = px.bar(
            ranking.sort_values("investment_score", ascending=True),
            x="investment_score",
            y="district",
            orientation="h",
                title="Инвестиционный рейтинг по районам",
            labels={"investment_score": "Инвестиционный балл", "district": "Район"},
            hover_data=hover_cols,
        )
        st.plotly_chart(apply_plotly_theme(fig_rank, height=540), use_container_width=True)

    section("Короткий отчет и рекомендация", "Автоматическое резюме для быстрого управленческого решения.")
    report_top_n = st.slider("Районов в отчете", 3, 10, 5)
    report_text = build_short_investment_report(ranking, split_info, horizon_name, top_n=report_top_n)
    st.text_area("Текст отчета", report_text, height=260)
    st.download_button(
        "Скачать отчет (.txt)",
        data=report_text.encode("utf-8"),
        file_name="investment_forecast_report.txt",
        mime="text/plain",
    )

    section("Линия прогноза с доверительным коридором", "Факт показан исторической линией; прогноз уходит вперёд от последней фактической точки. Коридор построен по ошибке backtest.")

    district_pick = st.selectbox("Район для графика", sorted(forecast["district"].unique()))
    panel = engine["panel"].copy()
    hist = panel[panel["district"] == district_pick].sort_values("month")
    frow = forecast[forecast["district"] == district_pick].iloc[0]
    fc = _district_forecast_series(hist, frow)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fc["hist_month"],
            y=fc["hist_price"],
            mode="lines+markers",
            name="Факт",
            line=dict(width=3),
        )
    )

    x_forecast = fc["x_price"]
    y_forecast = fc["y_price"]
    y_lower = fc["y_lower"]
    y_upper = fc["y_upper"]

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
            model_price = fc["anchor_price"] * (1.0 + model_growth / 100.0)
            fig.add_trace(
                go.Scatter(
                    x=x_forecast,
                    y=[fc["anchor_price"], model_price],
                    mode="lines",
                    name=col.replace("_growth_pct", "").replace("_", " "),
                    line=dict(width=2, dash="dot"),
                    opacity=0.65,
                )
            )

    fig.update_layout(
        title=f"Цена за м²: факт → прогноз — {district_pick}",
        xaxis_title="Месяц",
        yaxis_title="KZT/м²",
    )
    st.plotly_chart(apply_plotly_theme(fig, height=540), use_container_width=True)

    section("Growth forecast")
    actual_growth = hist[["month", "district_price_per_m2"]].sort_values("month").copy()
    actual_growth["month"] = actual_growth["month"].map(_plot_month)
    # Historical growth on the SAME horizon as the forecast so the scales are
    # comparable. Without this, e.g. 6-month cumulative forecast (~5-10%) is
    # plotted against monthly pct_change (~1%), which looks broken on the chart.
    if months_ahead <= 1:
        actual_growth["Факт_рост_%"] = actual_growth["district_price_per_m2"].pct_change() * 100.0
        hist_label = "Факт: месячный рост"
    else:
        actual_growth["Факт_рост_%"] = (
            actual_growth["district_price_per_m2"].pct_change(periods=months_ahead) * 100.0
        )
        hist_label = f"Факт: рост за {months_ahead} мес."

    growth_valid = actual_growth.dropna(subset=["Факт_рост_%"])
    anchor_growth = float(growth_valid["Факт_рост_%"].iloc[-1]) if len(growth_valid) else 0.0
    x_growth_fc = [fc["anchor_month"], fc["forecast_month"]]
    y_growth_fc = [anchor_growth, float(frow["pred_growth_pct"])]
    y_growth_lower = [anchor_growth, float(frow["lower_growth_pct"])]
    y_growth_upper = [anchor_growth, float(frow["upper_growth_pct"])]

    fig_growth = go.Figure()
    fig_growth.add_trace(
        go.Scatter(
            x=growth_valid["month"],
            y=growth_valid["Факт_рост_%"],
            mode="lines+markers",
            name=hist_label,
            line=dict(width=3),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_growth_fc,
            y=y_growth_fc,
            mode="lines+markers",
            name=f"Прогноз роста: {horizon_name}",
            line=dict(width=4, dash="dash"),
            marker=dict(size=10),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_growth_fc,
            y=y_growth_upper,
            mode="lines",
            name="Верхний коридор",
            line=dict(width=1, dash="dot"),
        )
    )
    fig_growth.add_trace(
        go.Scatter(
            x=x_growth_fc,
            y=y_growth_lower,
            mode="lines",
            name="Нижний коридор",
            line=dict(width=1, dash="dot"),
        )
    )
    fig_growth.update_layout(
        title=f"Рост цены: факт и прогноз v2 — {district_pick}",
        xaxis_title="Месяц",
        yaxis_title=f"Рост за {months_ahead} мес., %" if months_ahead > 1 else "Рост, %",
    )
    st.plotly_chart(apply_plotly_theme(fig_growth, height=480), use_container_width=True)

    section("Гайд по направлению и вероятности", "Интерпретируйте прогноз как сигнал для аллокации, а не как точную оценку процента роста.")
    st.markdown(
        """
        - `prob_up_directional` показывает вероятность положительного движения на горизонте.
        - `direction_signal` и `signal_ru` помогают быстро разделить районы на сильные, нейтральные и слабые сигналы.
        - `pred_growth_pct` — откалиброванный и консервативно скорректированный прогноз (reliable magnitude layer).
        - `conservative_growth_pct / base_growth_pct / upside_growth_pct` — сценарный коридор для принятия решений.
        - `confidence_width_pct` — штраф за неопределенность.
        """
    )

    with st.expander("Техническая диагностика моделей", expanded=False):
        section("Сравнение моделей", "Низкий или отрицательный R² означает, что точная величина роста ненадёжна. Высокий Direction делает модель полезной для ранжирования.")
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

        metric_plot_cols = [c for c in ["RMSE", "MAE", "Direction"] if c in metrics_df.columns]
        if metric_plot_cols and "model" in metrics_df.columns:
            cmp_long = metrics_df[["model"] + metric_plot_cols].melt(id_vars="model", var_name="metric", value_name="value")
            fig_cmp = px.bar(
                cmp_long,
                x="value",
                y="model",
                color="metric",
                barmode="group",
                orientation="h",
                title="Сравнение RMSE / MAE / Direction",
                labels={"value": "Значение", "model": "Модель", "metric": "Метрика"},
            )
            st.plotly_chart(apply_plotly_theme(fig_cmp, height=500), use_container_width=True)

        directional_classifier_cols = [c for c in ["model", "accuracy", "auc", "test_rows"] if c in metrics_df.columns]
        if directional_classifier_cols and any(c in metrics_df.columns for c in ["accuracy", "auc"]):
            st.markdown("**Сравнение классификаторов направления**")
            st.dataframe(metrics_df[directional_classifier_cols], use_container_width=True, hide_index=True)
        st.caption("Низкий или отрицательный R² означает, что точная величина роста ненадёжна. Высокий Direction делает модель полезной для ранжирования.")

    with st.expander("Детали backtest", expanded=False):
        section("Backtest по району", "Проверка: как модель вела себя на последнем тестовом периоде.")
        available_test_districts = sorted(test_out["district"].dropna().unique()) if "district" in test_out.columns else []
        if available_test_districts:
            test_pick = st.selectbox("Район для backtest", available_test_districts, key="test_pick_v2")
            test_plot = test_out[test_out["district"] == test_pick].sort_values("month")
        else:
            test_plot = pd.DataFrame()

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
                title=f"Backtest: факт vs прогноз — {test_pick}",
                xaxis_title="Месяц",
                yaxis_title="Рост, %",
            )
            st.plotly_chart(apply_plotly_theme(fig_test, height=500), use_container_width=True)

        split_table = pd.DataFrame(
            [
                {"field": k, "value": v}
                for k, v in split_info.items()
            ]
        )
        st.dataframe(split_table, use_container_width=True, hide_index=True)

        st.markdown("**Список признаков Forecast Engine v2**")
        st.dataframe(pd.DataFrame({"feature": engine["feature_cols"]}), use_container_width=True, hide_index=True)

    with st.expander("Сырые таблицы", expanded=False):
        st.markdown("**Таблица прогноза**")
        st.dataframe(forecast, use_container_width=True, hide_index=True)
        st.markdown("**Таблица backtest**")
        st.dataframe(test_out, use_container_width=True, hide_index=True)


def page_object_valuation(object_df):
    hero(
        "Студия оценки объектов",
        "Оценка справедливой цены квартиры, поиск недооценённых объектов и контроль качества модели оценки.",
        badges=["Справедливая цена", "Недооценка", "Объектный слой", "CatBoost"],
    )

    if object_df is None:
        st.error(
            "Объектный слой не найден. В Streamlit Cloud: положите CSV или .zip в репозиторий рядом с `app.py` "
            "или в подпапку на один уровень, либо в **Secrets** задайте `object_csv = \"путь/от/BASE/к/файлу.csv\"`."
        )
        return

    with st.spinner("Обучение модели оценки объектов..."):
        model, metrics, scored, feature_cols = train_object_valuation_model_cached(object_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{fmt_int(metrics['rmse'])} KZT/м²")
    c2.metric("MAE", f"{fmt_int(metrics['mae'])} KZT/м²")
    c3.metric("R²", fmt_float(metrics["r2"], 3))
    c4.metric("MAPE", fmt_pct(metrics["mape_pct"], 2))

    tab1, tab2, tab3 = st.tabs(["Недооценённые объекты", "Ручная оценка", "Диагностика модели"])

    with tab1:
        section("Топ недооценённых объявлений")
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
                title="Топ по степени недооценки",
                labels={"undervaluation_pct": "Недооценка, %", "label": "Объект"},
                hover_data=[c for c in ["district", "rooms", "area_m2", "price_per_m2_kzt", "pred_price_per_m2_kzt"] if c in top_chart.columns],
            )
            st.plotly_chart(apply_plotly_theme(fig, height=560), use_container_width=True)
        else:
            st.warning("В данных недостаточно колонок для расчёта undervaluation score.")

    with tab2:
        section("Ручная оценка объекта", "Заполни параметры квартиры — модель рассчитает справедливую цену за м² и полную цену.")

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
        section("Фактическая и прогнозная цена за м²")
        if "pred_price_per_m2_kzt" in scored.columns and "price_per_m2_kzt" in scored.columns:
            sample = scored.sample(min(len(scored), 1500), random_state=42) if len(scored) > 1500 else scored.copy()
            fig = px.scatter(
                sample,
                x="price_per_m2_kzt",
                y="pred_price_per_m2_kzt",
                hover_data=[c for c in ["district", "rooms", "area_m2"] if c in sample.columns],
                title="Диагностика модели: факт vs прогноз",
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
        "Контроль аномалий",
        "Поиск необычных объявлений: слишком странная цена, площадь, этажность или комбинация параметров.",
        badges=["Isolation Forest", "Risk Control", "Listing Quality"],
    )

    if object_df is None:
        st.error(
            "Объектный слой не найден. Проверьте раздел «Статус данных» → диагностика ZIP; при деплое задайте Secrets `object_csv`."
        )
        return

    with st.spinner("Запуск anomaly detector..."):
        _, out = fit_anomaly_detector_cached(object_df)

    anomaly_count = int(out["anomaly_flag"].sum()) if "anomaly_flag" in out.columns else 0
    anomaly_share = anomaly_count / max(len(out), 1) * 100.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Anomalies", fmt_int(anomaly_count))
    c2.metric("Доля аномалий", fmt_pct(anomaly_share, 2))
    c3.metric("Total objects", fmt_int(len(out)))

    section("Отмеченные объекты")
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

    section("Распределение аномалий по районам")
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
            title="Доля аномалий по районам",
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
        "Рыночный слой",
        "Мониторинг агрегированных рыночных индикаторов, временных рядов и общей динамики рынка.",
        badges=["Рыночный временной ряд", "Макрообзор", "Контроль тренда"],
    )

    if market_df is None:
        st.warning("Рыночный слой не найден (ни в папке приложения, ни в соседних .zip).")
        return

    work = market_df.copy()
    if "month" in work.columns:
        work["month"] = pd.to_datetime(work["month"], errors="coerce")
        work = work.sort_values("month")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", fmt_int(len(work)))
    c2.metric("Numeric fields", fmt_int(len(work.select_dtypes(include=[np.number]).columns)))
    c3.metric("Period", f"{work['month'].min().date()} → {work['month'].max().date()}" if "month" in work.columns else "—")

    section("Рыночные индикаторы")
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
            fig.update_layout(title="Рыночные индикаторы во времени", xaxis_title="Месяц", yaxis_title="Значение")
            st.plotly_chart(apply_plotly_theme(fig, height=520), use_container_width=True)

    section("Рыночная таблица")
    st.dataframe(work, use_container_width=True, hide_index=True)


def page_downloads():
    hero(
        "Скачивания",
        "Скачивание исходных **CSV / Parquet** из папки приложения или из соседних **.zip**.",
        badges=["CSV", "Export", "Data Room"],
    )

    raw_files = [
        "astana_district_model_table_v3_from_v10_asof_2026_05_01.csv",
        "astana_v10_combined_real_plus_synthetic_2026_04_asof_2026_05_01.csv",
        "astana_v10_market_extension_summary_asof_2026_05_01.csv",
        "astana_district_model_table_v2_from_v10.csv",
        "astana_district_model_table_v2_from_v9.csv",
        "astana_v9_combined_real_plus_synthetic_2026_03.csv",
        "astana_v9_market_extension_summary.csv",
    ]
    files: list[str] = []
    for f in raw_files:
        files.append(f)
        stem = Path(f).stem
        for ext in (".parquet", ".pq"):
            cand = stem + ext
            if cand not in files:
                files.append(cand)

    available = []
    seen_resolved: set[str] = set()
    for fn in files:
        data, size_b, resolved = _read_file_bytes_for_download(fn)
        if data is None or size_b is None or not resolved or resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        available.append(
            {
                "file": resolved,
                "size_kb": round(size_b / 1024, 1),
                "data": data,
                "mime": _mime_for_data_filename(resolved),
            }
        )

    if not available:
        st.warning("Файлы для скачивания не найдены (ни в папке приложения, ни в соседних .zip).")
        return

    st.dataframe(
        pd.DataFrame([{k: v for k, v in row.items() if k not in ("data", "mime")} for row in available]),
        use_container_width=True,
        hide_index=True,
    )

    for row in available:
        st.download_button(
            f"Скачать {row['file']}",
            data=row["data"],
            file_name=row["file"],
            mime=row["mime"],
            key=f"download_{row['file']}",
        )


def page_instruction():
    hero(
        "Инструкция",
        "Подробное руководство по настройке, интерпретации метрик и практическому использованию всех разделов дашборда.",
        badges=["Руководство пользователя", "Интерпретация метрик", "Порядок работы"],
    )

    section("1. Назначение продукта")
    st.markdown(
        """
        Этот продукт предназначен для инвестиционной аналитики рынка недвижимости по районам Астаны.
        Основная идея: использовать ML не как «магический точный предсказатель», а как систему сигналов для ранжирования районов,
        сценарного прогноза и приоритизации инвестиционных решений.
        """
    )

    section("2. Как устроено меню")
    st.markdown(
        """
        - `Обзор` — быстрый срез рынка, состояние источников и ключевые summary-графики.
        - `Статус данных` — проверка, какие CSV загружены, сколько строк и из каких файлов.
        - `Инвестиционный сигнальный движок` — прогноз районов, рейтинг, сценарии и короткий отчет.
        - `Оценка объектов` — модель оценки квартиры и поиск недооценённых объявлений.
        - `Контроль аномалий` — поиск подозрительных/нетипичных объявлений.
        - `Рыночный слой` — просмотр рыночных временных рядов и агрегатов.
        - `Скачивания` — скачивание исходных CSV из папки проекта или из любого соседнего `.zip`.
        - `Инструкция` — текущее руководство.
        """
    )

    section("3. Базовая настройка перед работой")
    st.markdown(
        """
        1) Убедитесь, что CSV районного, объектного и рыночного слоя лежат в папке приложения **или** в одном из **.zip** в этой папке.  
        2) Откройте `Статус данных` и проверьте, что слои отмечены как `загружен`.  
        3) Если изменили файлы или код моделей, нажмите в sidebar кнопку `Clear ML cache`.  
        4) После очистки кэша заново откройте нужный модуль, чтобы модели пересчитались на актуальных данных.
        """
    )

    section("4. Инвестиционный сигнальный движок: как читать")
    with st.expander("4.1 Настройки экрана", expanded=True):
        st.markdown(
            """
            - `Горизонт прогноза` — на какой срок строится прогноз (`1/3/6 месяцев`).
            - `Топ районов` — сколько районов показывать в рейтинге.
            - `Показать линии всех моделей` — включает доп.линии на графике прогноза (технический режим).
            - `Районов в отчете` — сколько районов включать в автоматический короткий отчет.
            """
        )

    with st.expander("4.2 Ключевая инвестиционная сводка (KPI)", expanded=False):
        st.markdown(
            """
            - `Точный прогноз цены` — качественная оценка надежности предсказания величины роста.
            - `Направленный сигнал` — насколько модель хорошо угадывает направление (рост/снижение).
            - `Лучшее применение` — основной сценарий использования (ранжирование районов).
            - `Режим прогноза` — логика выбора модели (`conservative_magnitude` или `precision`).
            - `Надёжность величины` / `Вес надёжности` — насколько сильно доверяем численному % роста.
            - `Рыночный якорь` — средний рыночный сценарий, к которому сжимается прогноз при низком качестве.
            """
        )

    with st.expander("4.3 Обозначения в таблице Инвестиционный рейтинг", expanded=False):
        st.markdown(
            """
            - `rank` — место района в инвестиционном рейтинге.
            - `investment_score` — интегральный инвестиционный балл (чем выше, тем приоритетнее район).
            - `prob_up_directional` — вероятность положительного движения.
            - `direction_signal` — категориальный сигнал направления (`strong_upside/upside/neutral/weak`).
            - `signal_ru` — человекочитаемая русская интерпретация сигнала.
            - `pred_growth_pct` — откалиброванный базовый сценарный рост.
            - `conservative_growth_pct / base_growth_pct / upside_growth_pct` — сценарный коридор.
            - `lower_growth_pct / upper_growth_pct` — границы доверительного интервала.
            - `confidence_width_pct` — ширина интервала (мера неопределенности, ниже — лучше).
            - `final_model / direction_model / direction_classifier_model` — выбранные модели по ролям.
            """
        )

    with st.expander("4.4 Как принимать решение по районам", expanded=False):
        st.markdown(
            """
            Рекомендуемый порядок:
            1) Сначала смотрите `rank`, `investment_score`, `prob_up_directional`, `signal_ru`.  
            2) Затем проверяйте сценарии роста (`conservative/base/upside`) и `confidence_width_pct`.  
            3) Если `confidence_width_pct` слишком широкий — снижайте размер позиции или переносите район в watchlist.  
            4) Используйте `pred_growth_pct` как сценарный ориентир, а не как гарантированный результат.  
            """
        )

    with st.expander("4.5 Короткий отчет: как использовать", expanded=False):
        st.markdown(
            """
            Блок автоматически формирует текстовый отчет для управленческой коммуникации.
            - Содержит качество сигнала, топ районов, вероятность роста, сценарии и рекомендацию.
            - Кнопка `Скачать отчет (.txt)` позволяет сразу выгрузить результат в файл.
            - Подходит для передачи инвесткомитету или отправки в рабочий чат.
            """
        )

    section("5. Оценка объектов: как пользоваться")
    st.markdown(
        """
        - Во вкладке `Недооценённые объекты` сортируются объявления по степени недооценки.
        - Во вкладке `Ручная оценка` можно ввести параметры квартиры и получить:
          - справедливую цену за м²,
          - справедливую полную цену,
          - оценку недооценки относительно цены объявления.
        - Во вкладке `Диагностика модели` смотрите соответствие факт/прогноз (scatter-график).
        """
    )

    section("6. Контроль аномалий: как интерпретировать")
    st.markdown(
        """
        - `Доля аномалий` показывает, какая часть объявлений нетипична.
        - Таблица `Отмеченные объекты` — кандидаты на ручную проверку данных/качества объявления.
        - График по районам помогает видеть, где чаще встречаются выбросы.
        """
    )

    section("7. Рыночный слой")
    st.markdown(
        """
        - Выберите индикаторы в мультиселекте.
        - Анализируйте тренды во времени.
        - Используйте раздел как макро-контекст для решений по рейтингу районов.
        """
    )

    section("8. Основные метрики и их смысл")
    st.markdown(
        """
        - `RMSE` — чувствителен к большим ошибкам (ниже лучше).
        - `MAE` — средняя абсолютная ошибка (ниже лучше).
        - `R²` — объяснённая доля вариации; низкий/отрицательный `R²` => слабая надежность точной величины.
        - `Direction` — точность направления движения (выше лучше для ранжирования).
        - `AUC` — качество вероятностной классификации роста/снижения (выше лучше).
        """
    )

    section("9. Практические режимы использования")
    st.markdown(
        """
        - **Консервативный режим**: опирайтесь на `conservative_growth_pct`, высокий порог `prob_up_directional`, избегайте широких интервалов.
        - **Сбалансированный режим**: используйте `base_growth_pct` + фильтр по `confidence_width_pct`.
        - **Поиск апсайда**: смотрите `upside_growth_pct`, но обязательно контролируйте риск и неопределенность.
        """
    )

    section("10. Частые вопросы и устранение проблем")
    with st.expander("Нет данных / пустые таблицы", expanded=False):
        st.markdown(
            """
            Проверьте наличие CSV в папке проекта / в соседних `.zip` и статус загрузки в разделе `Статус данных`.
            """
        )
    with st.expander("Похоже, что показывается старая версия результатов", expanded=False):
        st.markdown(
            """
            Нажмите `Clear ML cache` в sidebar и заново откройте нужный модуль.
            """
        )
    with st.expander("Почему прогноз по % роста выглядит осторожным?", expanded=False):
        st.markdown(
            """
            Это ожидаемо при слабом `R²`: система переходит в надежный сценарный режим и усиливает роль ранжирования.
            """
        )
    with st.expander("Какой минимум для рабочего процесса?", expanded=False):
        st.markdown(
            """
            1) Проверить `Статус данных` →  
            2) Открыть `Инвестиционный сигнальный движок` →  
            3) Выбрать горизонт и топ районов →  
            4) Прочитать `Короткий отчет` →  
            5) При необходимости перейти в `Оценка объектов`.
            """
        )

# ============================================================
# MAIN
# ============================================================

def main():
    inject_css()

    if os.environ.get("ASTANA_QUIET_BOOT", "").strip() != "1":
        print(f"[Astana] загружен скрипт: {_APP_PATH}", flush=True)
        print(f"[Astana] mtime (UTC): {_APP_MTIME_UTC}", flush=True)

    district_df, object_df, market_df = load_all_data(
        _data_revision_key() + "::" + _loose_table_files_revision(),
        _object_secrets_tag(),
    )

    with st.sidebar:
        st.markdown("## 🏙️ Astana Intelligence")
        st.caption("ML-дашборд по недвижимости")
        st.caption("Прогнозный движок: v5 Инвестиционный сигнал")
        st.markdown("**Запущенный скрипт**")
        st.code(str(_APP_PATH), language="text")
        st.caption(f"mtime (UTC): {_APP_MTIME_UTC}")
        gc = _git_commit_hint()
        if gc:
            st.caption(f"Commit из env: `{gc[:48]}{'…' if len(gc) > 48 else ''}`")
        st.caption("Запуск: `streamlit run app.py` из папки проекта (не `app_professional_dashboard_forecast_v2.py`).")
        st.divider()
        if st.button("Clear ML cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        st.divider()

        page = st.radio(
            "Раздел",
            [
                "Обзор",
                "Статус данных",
                "Инвестиционный сигнальный движок",
                "Оценка объектов",
                "Контроль аномалий",
                "Рыночный слой",
                "Скачивания",
                "Инструкция",
            ],
            index=0,
        )

        st.divider()
        st.markdown("### Data")
        st.markdown(
            f"""
            {status_badge(district_df is not None, "District")}<br>
            {status_badge(object_df is not None, "Объектный слой")}<br>
            {status_badge(market_df is not None, "Рыночный слой")}
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("Модели: CatBoost + Isolation Forest")
        st.caption("Интерфейс: Streamlit + Plotly")

    if page == "Обзор":
        page_overview(district_df, object_df, market_df)
    elif page == "Статус данных":
        page_status(district_df, object_df, market_df)
    elif page == "Инвестиционный сигнальный движок":
        page_district_forecast(district_df)
    elif page == "Оценка объектов":
        page_object_valuation(object_df)
    elif page == "Контроль аномалий":
        page_anomalies(object_df)
    elif page == "Рыночный слой":
        page_market(market_df)
    elif page == "Скачивания":
        page_downloads()
    elif page == "Инструкция":
        page_instruction()


if __name__ == "__main__":
    main()
