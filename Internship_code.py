
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # remove this line if running in Jupyter and want inline plots
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 100)
pd.set_option("display.max_rows", 200)

PATH = "Data_one_tenth.csv"      # change if needed
OUT = "eda_plots"
TARGET = "actual_power_mw"
os.makedirs(OUT, exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------
# 1. LOAD + BASIC INFO
# ----------------------------------------------------------------------
df = pd.read_csv(PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%Y %H:%M")
df = df.sort_values("timestamp").reset_index(drop=True)

print("=" * 80, "\n1. BASIC INFO\n", "=" * 80)
print("Shape:", df.shape)
print("Date range:", df.timestamp.min(), "->", df.timestamp.max())
print("Memory (MB):", round(df.memory_usage(deep=True).sum() / 1e6, 2))
print("\nDtypes:\n", df.dtypes.value_counts())
print("\nHead:\n", df.head())
print("\nTail:\n", df.tail())

# ----------------------------------------------------------------------
# 2. DATA QUALITY
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n2. DATA QUALITY\n", "=" * 80)

# missing values
miss = df.isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
print("Columns with missing values:\n", miss if len(miss) else "None")

# duplicates
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate timestamps:", df.timestamp.duplicated().sum())

# time-gap check (expected 15 min)
gaps = df.timestamp.diff().dropna()
print("\nTime step value counts:\n", gaps.value_counts().head())
big_gaps = gaps[gaps > pd.Timedelta("15min")]
print("Number of gaps > 15 min:", len(big_gaps))
if len(big_gaps):
    print(df.loc[big_gaps.index, "timestamp"].head(10))

# constant / near-constant columns
num_cols = df.select_dtypes(include=np.number).columns.tolist()
nuniq = df[num_cols].nunique()
const_cols = nuniq[nuniq <= 1].index.tolist()
print("\nConstant columns (drop candidates):", const_cols)
print("Low-cardinality numeric columns (<=6 unique):\n",
      nuniq[(nuniq > 1) & (nuniq <= 6)])

# non-numeric helper columns
obj_cols = df.select_dtypes(exclude=[np.number, "datetime"]).columns.tolist()
print("Non-numeric columns:", obj_cols)

# ----------------------------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n3. DESCRIPTIVE STATISTICS\n", "=" * 80)
desc = df[num_cols].describe().T
desc["skew"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurt()
print(desc.round(3))
desc.round(4).to_csv(f"{OUT}/describe.csv")

# ----------------------------------------------------------------------
# 4. TARGET ANALYSIS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n4. TARGET:", TARGET, "\n", "=" * 80)
y = df[TARGET]
print(y.describe())
print("Zero-power rows: %.1f%%" % (100 * (y == 0).mean()))
print("Negative rows:", (y < 0).sum())

fig, ax = plt.subplots(1, 3, figsize=(18, 4))
sns.histplot(y, bins=60, kde=True, ax=ax[0]); ax[0].set_title("Target distribution (all)")
sns.histplot(y[y > 0], bins=60, kde=True, ax=ax[1]); ax[1].set_title("Target distribution (power > 0)")
sns.boxplot(x=y, ax=ax[2]); ax[2].set_title("Target boxplot")
save("01_target_distribution")

# full time series + daily mean
fig, ax = plt.subplots(2, 1, figsize=(18, 8))
ax[0].plot(df.timestamp, y, lw=0.5); ax[0].set_title("Actual power (15-min)")
daily = df.set_index("timestamp")[TARGET].resample("D").agg(["mean", "max", "sum"])
ax[1].plot(daily.index, daily["mean"], label="daily mean")
ax[1].plot(daily.index, daily["max"], label="daily max")
ax[1].legend(); ax[1].set_title("Daily mean / max power")
save("02_target_timeseries")

# zoom into one week
wk = df[(df.timestamp >= df.timestamp.min() + pd.Timedelta("14D")) &
        (df.timestamp < df.timestamp.min() + pd.Timedelta("21D"))]
plt.figure(figsize=(18, 4))
plt.plot(wk.timestamp, wk[TARGET], label="actual_power_mw")
if "P_theoretical_mw" in df:
    plt.plot(wk.timestamp, wk["P_theoretical_mw"], label="P_theoretical_mw", alpha=0.7)
plt.legend(); plt.title("One-week zoom: actual vs theoretical power")
save("03_week_zoom")

# ----------------------------------------------------------------------
# 5. TEMPORAL PATTERNS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n5. TEMPORAL PATTERNS\n", "=" * 80)
df["hour_f"] = df.timestamp.dt.hour + df.timestamp.dt.minute / 60
df["date"] = df.timestamp.dt.date
df["month_n"] = df.timestamp.dt.month

# hourly profile
fig, ax = plt.subplots(1, 3, figsize=(20, 4))
sns.lineplot(data=df, x="hour_f", y=TARGET, errorbar="sd", ax=ax[0]); ax[0].set_title("Avg power by hour (±1 sd)")
sns.boxplot(data=df, x="month_n", y=TARGET, ax=ax[1]); ax[1].set_title("Power by month")
hm = df.pivot_table(index=df.timestamp.dt.hour, columns="date", values=TARGET, aggfunc="mean")
sns.heatmap(hm, cmap="viridis", ax=ax[2], xticklabels=False); ax[2].set_title("Hour × Day heatmap")
ax[2].invert_yaxis()
save("04_temporal_patterns")

# daily energy + sunrise/sunset window
daily_e = df.groupby("date")[TARGET].sum() * 0.25   # MWh (15-min)
print("Daily energy (MWh):\n", daily_e.describe())
active = df[df[TARGET] > 0]
print("Active hours range:", active.timestamp.dt.hour.min(), "-", active.timestamp.dt.hour.max())

# autocorrelation of target
from pandas.plotting import autocorrelation_plot
plt.figure(figsize=(10, 4))
autocorrelation_plot(y.iloc[:2000]); plt.title("Target autocorrelation (first 2000 pts)")
save("05_target_autocorr")

# ----------------------------------------------------------------------
# 6. FEATURE DISTRIBUTIONS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n6. FEATURE DISTRIBUTIONS\n", "=" * 80)
feat = [c for c in num_cols if c not in const_cols]
chunk = 20
for i in range(0, len(feat), chunk):
    cols = feat[i:i + chunk]
    n = len(cols); r = int(np.ceil(n / 5))
    fig, axes = plt.subplots(r, 5, figsize=(22, 3.2 * r))
    for a, c in zip(axes.ravel(), cols):
        sns.histplot(df[c], bins=40, ax=a, kde=False); a.set_title(c, fontsize=9); a.set_xlabel("")
    for a in axes.ravel()[n:]:
        a.axis("off")
    save(f"06_hist_{i // chunk + 1}")

# ----------------------------------------------------------------------
# 7. OUTLIERS (IQR + z-score)
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n7. OUTLIERS\n", "=" * 80)
rows = []
for c in feat:
    q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
    if iqr == 0:
        continue
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[c] < lo) | (df[c] > hi)).sum()
    z = ((df[c] - df[c].mean()) / df[c].std()).abs()
    rows.append((c, n_out, 100 * n_out / len(df), (z > 3).sum()))
out_tbl = pd.DataFrame(rows, columns=["feature", "iqr_outliers", "iqr_pct", "z>3"]) \
    .sort_values("iqr_pct", ascending=False)
print(out_tbl.head(20).to_string(index=False))

# ----------------------------------------------------------------------
# 8. CORRELATION ANALYSIS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n8. CORRELATIONS\n", "=" * 80)
corr = df[feat].corr()
tcorr = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
print("Top 25 correlations with target:\n", tcorr.head(25).round(3))
tcorr.to_csv(f"{OUT}/target_correlations.csv")

plt.figure(figsize=(8, 10))
top = tcorr.head(30)[::-1]
plt.barh(top.index, top.values, color=np.where(top.values > 0, "tab:blue", "tab:red"))
plt.title("Top 30 |corr| with " + TARGET)
save("07_target_corr_bar")

# Spearman as well (captures monotonic non-linear)
sp = df[feat].corr(method="spearman")[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
print("\nTop 15 Spearman correlations:\n", sp.head(15).round(3))

# full heatmap (top 40 features by target corr)
sel = [TARGET] + tcorr.head(40).index.tolist()
plt.figure(figsize=(16, 13))
sns.heatmap(df[sel].corr(), cmap="coolwarm", center=0, annot=False)
plt.title("Correlation heatmap (target + top 40 features)")
save("08_corr_heatmap")

# multicollinearity: highly correlated pairs
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
pairs = upper.stack().reset_index()
pairs.columns = ["f1", "f2", "corr"]
high = pairs[pairs["corr"].abs() > 0.95].sort_values("corr", key=np.abs, ascending=False)
print(f"\nPairs with |corr| > 0.95: {len(high)}")
print(high.head(30).to_string(index=False))
high.to_csv(f"{OUT}/high_corr_pairs.csv", index=False)

# ----------------------------------------------------------------------
# 9. FEATURE vs TARGET (scatter)
# ----------------------------------------------------------------------
top8 = tcorr.head(8).index.tolist()
fig, axes = plt.subplots(2, 4, figsize=(22, 9))
for a, c in zip(axes.ravel(), top8):
    a.scatter(df[c], y, s=3, alpha=0.3); a.set_xlabel(c); a.set_ylabel(TARGET)
    a.set_title(f"r = {tcorr[c]:.2f}")
save("09_scatter_top_features")

# physical sanity: irradiance vs power
phys = [c for c in ["ghi", "poa", "dni", "dhi", "clearsky_ghi", "clearsky_poa"] if c in df]
fig, axes = plt.subplots(1, len(phys), figsize=(4.5 * len(phys), 4))
for a, c in zip(np.atleast_1d(axes), phys):
    a.scatter(df[c], y, s=3, alpha=0.3, c=df["air_temp"], cmap="plasma")
    a.set_xlabel(c); a.set_ylabel(TARGET)
save("10_irradiance_vs_power")

# ----------------------------------------------------------------------
# 10. WEATHER / ENGINEERED-FEATURE SPECIFIC CHECKS
# ----------------------------------------------------------------------
print("\n", "=" * 80, "\n10. DOMAIN CHECKS\n", "=" * 80)

# clipping
if "is_clipping" in df:
    print("Clipping rate: %.2f%%" % (100 * df.is_clipping.mean()))
    print("Max power observed:", y.max(), "| mean power when clipping:",
          df.loc[df.is_clipping == 1, TARGET].mean())

# cloud opacity effect
if "cloud_opacity" in df:
    df["cloud_bin"] = pd.cut(df["cloud_opacity"], [-1, 10, 30, 60, 80, 101],
                             labels=["0-10", "10-30", "30-60", "60-80", "80-100"])
    daytime = df[df["zenith"] < 85] if "zenith" in df else df
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=daytime, x="cloud_bin", y=TARGET)
    plt.title("Daytime power by cloud-opacity bin")
    save("11_cloud_effect")

# temperature effect on efficiency (daytime, high irradiance)
if {"T_cell", "ghi"}.issubset(df.columns):
    hi = df[df["ghi"] > 600]
    plt.figure(figsize=(7, 4))
    sns.scatterplot(data=hi, x="T_cell", y=TARGET, s=8, alpha=0.4)
    plt.title("Power vs cell temperature (GHI > 600)")
    save("12_tcell_effect")

# monsoon split
if "is_monsoon" in df:
    print("\nPower by monsoon flag:\n", df.groupby("is_monsoon")[TARGET].describe())

# actual vs theoretical
if "P_theoretical_mw" in df:
    m = df["P_theoretical_mw"] > 0
    ratio = (df.loc[m, TARGET] / df.loc[m, "P_theoretical_mw"])
    print("\nActual/Theoretical ratio:\n", ratio.describe())
    plt.figure(figsize=(6, 6))
    plt.scatter(df["P_theoretical_mw"], y, s=3, alpha=0.3)
    mx = max(df["P_theoretical_mw"].max(), y.max())
    plt.plot([0, mx], [0, mx], "r--"); plt.xlabel("P_theoretical_mw"); plt.ylabel(TARGET)
    plt.title("Actual vs theoretical")
    save("13_actual_vs_theoretical")

# lag features sanity (lag-1 correlation of the Kt/K_PV families)
for base in ["Kt_Sat", "K_PV"]:
    lag_cols = [c for c in df.columns if c.startswith(base + "_t")]
    if lag_cols:
        print(f"\n{base} lag correlation with target:")
        print(df[[TARGET] + lag_cols].corr()[TARGET].drop(TARGET).round(3))

# ----------------------------------------------------------------------
# 11. STATIONARITY / DECOMPOSITION (optional, needs statsmodels)
# ----------------------------------------------------------------------
try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.seasonal import seasonal_decompose

    adf = adfuller(y.values)
    print(f"\nADF test on target: stat={adf[0]:.3f}, p={adf[1]:.4f}")
    dec = seasonal_decompose(df.set_index("timestamp")[TARGET], model="additive", period=96)  # 96 = 1 day
    dec.plot(); plt.gcf().set_size_inches(16, 9)
    save("14_decomposition")
except ImportError:
    print("\n(statsmodels not installed: skipping ADF + decomposition)")

# ----------------------------------------------------------------------
# 12. FEATURE IMPORTANCE QUICK LOOK (optional, needs scikit-learn)
# ----------------------------------------------------------------------
try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import mutual_info_regression

    leak_like = [TARGET, "P_theoretical_mw", "K_PV", "clipping_ratio", "is_clipping",
                 "dK_PV_actual", "temp_loss"]   # target-derived columns: check for leakage!
    X_cols = [c for c in feat if c not in leak_like]
    X = df[X_cols].fillna(df[X_cols].median())
    samp = X.sample(min(4000, len(X)), random_state=0)
    ys = y.loc[samp.index]

    rf = RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=0).fit(samp, ys)
    imp = pd.Series(rf.feature_importances_, index=X_cols).sort_values(ascending=False)
    print("\nTop 20 RF importances (target-derived cols excluded):\n", imp.head(20).round(4))

    mi = pd.Series(mutual_info_regression(samp, ys, random_state=0), index=X_cols).sort_values(ascending=False)
    print("\nTop 20 mutual information:\n", mi.head(20).round(4))

    plt.figure(figsize=(8, 8))
    imp.head(25)[::-1].plot.barh(); plt.title("Random-forest importance (top 25)")
    save("15_rf_importance")
except ImportError:
    print("\n(scikit-learn not installed: skipping importance analysis)")

print("\nDone. Plots saved in:", os.path.abspath(OUT))


# import pandas as pd

# df = pd.read_csv(PATH)
# df["timestamp"] = pd.to_datetime(df["timestamp"], format="%m/%d/%Y %H:%M")
# df = df.sort_values("timestamp").reset_index(drop=True)

# print("Before:", df.shape)

# # Step 1: drop columns that are entirely empty
# empty_cols = df.columns[df.isna().all()].tolist()
# df = df.drop(columns=empty_cols)
# print("Dropped empty columns:", empty_cols)

# # Step 2: night rows -> the ratio features are undefined, so set them to 0
# night = df["ghi"] == 0
# night_nan_cols = [c for c in df.columns
#                   if df[c].isna().any() and df.loc[night, c].isna().mean() > 0.5]
# df[night_nan_cols] = df[night_nan_cols].fillna(0)
# print("Night-filled columns:", night_nan_cols)

# # Step 3: small leftover gaps -> fill from neighbouring time steps
# leftover = df.columns[df.isna().any()].tolist()
# print("Leftover gaps:\n", df[leftover].isna().sum())
# df[leftover] = df[leftover].ffill().bfill()     # safe because rows are time-ordered

# # Step 4: final check
# print("Remaining missing values:", df.isna().sum().sum())
# print("After:", df.shape)

# df.to_csv("Data_cleaned.csv", index=False)