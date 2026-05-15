from pathlib import Path
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parent

object_candidates = [
    "astana_v10_combined_real_plus_synthetic_2026_04_asof_2026_05_01.csv",
    "astana_v9_combined_real_plus_synthetic_2026_03.csv",
]
input_path = None
for name in object_candidates:
    p = base / name
    if p.exists():
        input_path = p
        break
if input_path is None:
    raise FileNotFoundError(
        "Не найден объединённый CSV. Ожидались файлы: " + ", ".join(object_candidates)
    )

df = pd.read_csv(input_path)
df['month'] = pd.to_datetime(df['month'], errors='coerce')

if 'synthetic_price_per_m2_kzt' in df.columns:
    df['effective_price_per_m2_kzt'] = np.where(
        df['synthetic_price_per_m2_kzt'].notna(),
        df['synthetic_price_per_m2_kzt'],
        df.get('price_per_m2_kzt', np.nan)
    )
else:
    df['effective_price_per_m2_kzt'] = df.get('price_per_m2_kzt', np.nan)

district_col = 'district_std' if 'district_std' in df.columns else 'district'

def share(series, condition):
    s = series.dropna()
    if len(s) == 0:
        return np.nan
    return float(condition(s).mean())

rows = []
for (district, month), g in df.groupby([district_col, 'month']):
    ppm2 = g['effective_price_per_m2_kzt'].dropna()
    if len(ppm2) == 0:
        continue

    city_g = df[df['month'] == month]
    city_ppm2 = city_g['effective_price_per_m2_kzt'].dropna()
    city_val = float(city_ppm2.median()) if len(city_ppm2) else np.nan

    rows.append({
        'district': district,
        'month': month,
        'district_price_per_m2': float(ppm2.median()),
        'district_price_mean_per_m2': float(ppm2.mean()),
        'district_listing_count': int(len(g)),
        'district_area_median': float(g['area_m2'].median()) if 'area_m2' in g.columns else np.nan,
        'district_rooms_median': float(g['rooms'].median()) if 'rooms' in g.columns else np.nan,
        'district_share_1room': share(g['rooms'], lambda s: s == 1) if 'rooms' in g.columns else np.nan,
        'district_share_2room': share(g['rooms'], lambda s: s == 2) if 'rooms' in g.columns else np.nan,
        'district_share_3plus': share(g['rooms'], lambda s: s >= 3) if 'rooms' in g.columns else np.nan,
        'district_share_newer_2020': share(g['year_built'], lambda s: s >= 2020) if 'year_built' in g.columns else np.nan,
        'district_share_top_floor': share(g['floor_ratio'], lambda s: s >= 0.9) if 'floor_ratio' in g.columns else np.nan,
        'district_share_residential_complex': share(g['has_residential_complex'], lambda s: s == 1) if 'has_residential_complex' in g.columns else np.nan,
        'city_secondary_price': city_val,
        'district_to_city_ratio': float(ppm2.median()) / city_val if pd.notna(city_val) and city_val != 0 else np.nan,
        'district_gap_to_city': float(ppm2.median()) - city_val if pd.notna(city_val) else np.nan,
    })

district = pd.DataFrame(rows).sort_values(['district', 'month']).reset_index(drop=True)
district['month_num'] = district['month'].dt.month
district['year'] = district['month'].dt.year
district['quarter'] = district['month'].dt.quarter
district['is_q1'] = (district['quarter'] == 1).astype(int)
district['is_q2'] = (district['quarter'] == 2).astype(int)
district['is_q3'] = (district['quarter'] == 3).astype(int)
district['is_q4'] = (district['quarter'] == 4).astype(int)

for lag in [1, 2, 3, 6]:
    district[f'district_price_lag_{lag}'] = district.groupby('district')['district_price_per_m2'].shift(lag)

district['district_growth_lag_1'] = np.log(district['district_price_per_m2'] / district['district_price_lag_1'])
district['district_growth_lag_3'] = np.log(district['district_price_per_m2'] / district['district_price_lag_3'])
district['district_roll_mean_3'] = district.groupby('district')['district_price_per_m2'].transform(lambda s: s.rolling(3, min_periods=1).mean())
district['district_roll_std_3'] = district.groupby('district')['district_price_per_m2'].transform(lambda s: s.rolling(3, min_periods=2).std())

district['target_growth_1m'] = district.groupby('district')['district_price_per_m2'].transform(lambda s: np.log(s.shift(-1) / s))
district['target_growth_3m'] = district.groupby('district')['district_price_per_m2'].transform(lambda s: np.log(s.shift(-3) / s))
district['target_growth_6m'] = district.groupby('district')['district_price_per_m2'].transform(lambda s: np.log(s.shift(-6) / s))
district['target_up_3m'] = (district['target_growth_3m'] > 0).astype(float)

out_path = base / "astana_district_model_table_v2_from_v10.csv"
district.to_csv(out_path, index=False)
print(f"Saved {out_path.name} (from {input_path.name})")
