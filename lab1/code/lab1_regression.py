import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "quebec_housing_sales_v2.csv"
IMG = ROOT / "report" / "images" / "lab1"
TAB = ROOT / "report" / "tables" / "lab1"
IMG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "sale_price"
CONTINUOUS = ["bedrooms", "bathrooms", "living_area_sqft", "lot_size_sqft",
              "year_built", "renovation_year", "sale_year", TARGET]
CATEGORICAL = ["city", "neighborhood", "property_type", "garage", "basement"]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "figure.dpi": 150,
    "savefig.bbox": "tight",
})
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f2f1ee", "#e34948"])

results = {}


def save(fig, name):
    fig.savefig(IMG / f"{name}.pdf")
    plt.close(fig)


def fmt(x, d=2):
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return "--"
    if float(x).is_integer():
        return f"{int(x):,}" if abs(x) >= 10000 else str(int(x))
    if abs(x) >= 10000:
        return f"{x:,.0f}"
    return f"{x:.{d}f}"


def latex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def write_table(name, df, col_fmt=None, index=False, caption=None):
    df = df.reset_index() if index else df
    col_fmt = col_fmt or "l" + "r" * (df.shape[1] - 1)
    header = " & ".join(rf"\textbf{{{latex_escape(c)}}}" for c in df.columns) + r" \\"
    if caption:
        lines = [rf"\begin{{longtable}}{{{col_fmt}}}",
                 rf"\caption{{{caption}}}\label{{tab:{name}}} \\", r"\toprule", header, r"\midrule",
                 r"\endfirsthead",
                 rf"\multicolumn{{{df.shape[1]}}}{{l}}{{\textit{{Table \thetable{{}} (continued)}}}} \\",
                 r"\toprule", header, r"\midrule", r"\endhead"]
    else:
        lines = [rf"\begin{{tabular}}{{{col_fmt}}}", r"\toprule", header, r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(latex_escape(fmt(v)) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}" if caption else r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


raw = pd.read_csv(DATA).drop(columns="property_id")
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(raw))
n_test = int(0.2 * len(raw))
test_df = raw.iloc[perm[:n_test]].reset_index(drop=True)
train_df = raw.iloc[perm[n_test:]].reset_index(drop=True)
results["n_total"], results["n_train"], results["n_test"] = len(raw), len(train_df), len(test_df)

cont_rows = []
for c in CONTINUOUS:
    s = raw[c]
    cont_rows.append({
        "Feature": c, "Count": len(s), "Miss. %": 100 * s.isna().mean(),
        "Card.": s.nunique(), "Min": s.min(), "Q1": s.quantile(.25), "Mean": s.mean(),
        "Median": s.median(), "Q3": s.quantile(.75), "Max": s.max(), "St. dev.": s.std(),
    })
cont_q = pd.DataFrame(cont_rows)
write_table("quality_continuous", cont_q)

cat_rows = []
for c in CATEGORICAL:
    s = raw[c]
    vc = s.value_counts()
    cat_rows.append({
        "Feature": c, "Count": len(s), "Miss. %": 100 * s.isna().mean(), "Card.": s.nunique(),
        "Mode": vc.index[0], "Freq.": vc.iloc[0], "Mode %": 100 * vc.iloc[0] / len(s),
        "Mode 2": vc.index[1], "Freq. 2": vc.iloc[1], "Mode 2 %": 100 * vc.iloc[1] / len(s),
    })
write_table("quality_categorical", pd.DataFrame(cat_rows))

fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
for ax, c in zip(axes.ravel(), CONTINUOUS):
    s = raw[c].dropna()
    bins = np.arange(s.min() - .5, s.max() + 1.5) if s.nunique() <= 10 else 30
    ax.hist(s, bins=bins, color=BLUE, edgecolor="white", linewidth=0.8)
    ax.set_title(c, fontsize=10)
    ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "histograms")

fig, ax = plt.subplots(figsize=(5, 3))
ax.hist(np.log(raw[TARGET]), bins=30, color=BLUE, edgecolor="white", linewidth=0.8)
ax.set_xlabel("ln(sale_price)")
ax.grid(axis="x", visible=False)
save(fig, "hist_log_price")
results["skew_price"] = float(raw[TARGET].skew())
results["skew_log_price"] = float(np.log(raw[TARGET]).skew())

results["lot_missing_by_type"] = raw.groupby("property_type")["lot_size_sqft"].apply(
    lambda s: float(s.isna().mean())).to_dict()
renov = raw["renovation_year"].notna()
results["renovated_share"] = float(renov.mean())
results["renovation_before_built"] = int((raw["renovation_year"] < raw["year_built"]).sum())

out_rows = []
for c in CONTINUOUS:
    s = raw[c].dropna()
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_rows.append({"Feature": c, "Lower bound": lo, "Upper bound": hi,
                     "Below": int((s < lo).sum()), "Above": int((s > hi).sum()),
                     "Outliers %": 100 * ((s < lo) | (s > hi)).mean()})
write_table("outliers", pd.DataFrame(out_rows))

fig, axes = plt.subplots(1, 8, figsize=(13, 3))
for ax, c in zip(axes, CONTINUOUS):
    ax.boxplot(raw[c].dropna(), widths=0.5, patch_artist=True,
               boxprops=dict(facecolor=BLUE, alpha=.35, edgecolor=BLUE),
               medianprops=dict(color=INK), whiskerprops=dict(color=MUTED),
               capprops=dict(color=MUTED), flierprops=dict(marker="o", markersize=3,
                                                           markerfacecolor=ORANGE, markeredgecolor="none"))
    ax.set_title(c, fontsize=9)
    ax.set_xticks([])
fig.tight_layout()
save(fig, "boxplots")

type_order = raw.groupby("property_type")[TARGET].median().sort_values().index
fig, ax = plt.subplots(figsize=(6.5, 4))
for t, col in zip(["Condo", "Single Family", "Triplex"], [BLUE, ORANGE, AQUA]):
    d = raw[raw.property_type == t]
    ax.scatter(d.living_area_sqft, d[TARGET] / 1000, s=10, alpha=.55, color=col, label=t,
               edgecolors="white", linewidths=0.3)
other = raw[~raw.property_type.isin(["Condo", "Single Family", "Triplex"])]
ax.scatter(other.living_area_sqft, other[TARGET] / 1000, s=8, alpha=.35, color="#a3a29d",
           label="Other types", edgecolors="none")
ax.set_xlabel("living_area_sqft")
ax.set_ylabel("sale_price, thousand CAD")
ax.legend(frameon=False)
save(fig, "scatter_area_price")

fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.boxplot([raw.loc[raw.property_type == t, TARGET] / 1000 for t in type_order],
           tick_labels=type_order, widths=0.55, patch_artist=True,
           boxprops=dict(facecolor=BLUE, alpha=.35, edgecolor=BLUE), medianprops=dict(color=INK),
           flierprops=dict(marker="o", markersize=3, markerfacecolor=ORANGE, markeredgecolor="none"))
ax.set_ylabel("sale_price, thousand CAD")
ax.grid(axis="x", visible=False)
save(fig, "box_price_type")

city_med = raw.groupby("city")[TARGET].median().sort_values() / 1000
fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.barh(city_med.index, city_med.values, color=BLUE, height=0.7)
ax.set_xlabel("median sale_price, thousand CAD")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8)
save(fig, "bar_price_city")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, c in zip(axes, ["garage", "basement", "sale_year"]):
    g = raw.groupby(c)[TARGET]
    m, se = g.mean() / 1000, g.sem() * 1.96 / 1000
    ax.bar(m.index.astype(str), m.values, yerr=se.values, color=BLUE, width=0.6,
           error_kw=dict(ecolor=MUTED, capsize=3))
    ax.set_title(c)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("mean sale_price, thousand CAD")
fig.tight_layout()
save(fig, "bar_binary")

splom_cols = ["bedrooms", "bathrooms", "living_area_sqft", "lot_size_sqft", "year_built", TARGET]
sample = raw.sample(1200, random_state=SEED)
k = len(splom_cols)
fig, axes = plt.subplots(k, k, figsize=(10, 10))
for i, yc in enumerate(splom_cols):
    for j, xc in enumerate(splom_cols):
        ax = axes[i, j]
        ax.grid(False)
        if i == j:
            ax.hist(sample[xc].dropna(), bins=20, color=BLUE, edgecolor="white", linewidth=0.5)
        else:
            ax.scatter(sample[xc], sample[yc], s=3, alpha=.35, color=BLUE, edgecolors="none")
        if i < k - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(xc, fontsize=8)
        if j > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(yc, fontsize=8)
        ax.tick_params(labelsize=6)
fig.tight_layout()
save(fig, "splom")

corr_df = raw[CONTINUOUS].copy()
corr_df.insert(len(corr_df.columns) - 1, "ln_sale_price", np.log(raw[TARGET]))
corr = corr_df.corr()
results["corr_with_price"] = corr[TARGET].round(3).to_dict()
results["corr_with_log_price"] = corr["ln_sale_price"].round(3).to_dict()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color=INK)
fig.colorbar(im, ax=ax, shrink=.8)
save(fig, "correlation")


class Preprocessor:

    numeric = ["bedrooms", "bathrooms", "living_area_sqft", "lot_size_sqft",
               "age", "years_since_update", "sale_year"]

    def fit(self, df):
        d = self._derive(df)
        q1, q3 = d[self.numeric].quantile(.25), d[self.numeric].quantile(.75)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        d[self.numeric] = d[self.numeric].clip(self.low_, self.high_, axis=1)
        self.mean_, self.std_ = d[self.numeric].mean(), d[self.numeric].std()
        self.cities_ = sorted(df["city"].unique())
        self.types_ = sorted(df["property_type"].unique())
        self.city_ref_ = df["city"].mode()[0]
        self.type_ref_ = df["property_type"].mode()[0]
        self.columns_ = list(self._encode(d).columns)
        return self

    def transform(self, df):
        d = self._derive(df)
        d[self.numeric] = d[self.numeric].clip(self.low_, self.high_, axis=1)
        return self._encode(d).reindex(columns=self.columns_, fill_value=0.0)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    @staticmethod
    def _derive(df):
        d = df.copy()
        d["lot_size_sqft"] = d["lot_size_sqft"].fillna(0.0)
        d["age"] = d["sale_year"] - d["year_built"]
        d["renovated"] = d["renovation_year"].notna().astype(float)
        last_update = d[["year_built", "renovation_year"]].max(axis=1)
        d["years_since_update"] = d["sale_year"] - last_update
        d["garage"] = (d["garage"] == "Yes").astype(float)
        d["basement"] = (d["basement"] == "Yes").astype(float)
        return d

    def _encode(self, d):
        X = (d[self.numeric] - self.mean_) / self.std_
        for b in ["garage", "basement", "renovated"]:
            X[b] = d[b]
        for t in self.types_:
            if t != self.type_ref_:
                X[f"type_{t}"] = (d["property_type"] == t).astype(float)
        for c in self.cities_:
            if c != self.city_ref_:
                X[f"city_{c}"] = (d["city"] == c).astype(float)
        return X.astype(float)


def target_transform(y):
    return np.log(np.asarray(y, dtype=float))


def target_inverse(z):
    return np.exp(z)


def add_intercept(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


class LeastSquaresRegression:

    def fit(self, X, y):
        A = add_intercept(X)
        y = np.asarray(y, dtype=float)
        self.coef_ = np.linalg.solve(A.T @ A, A.T @ y)
        n, p = A.shape
        resid = y - A @ self.coef_
        self.dof_ = n - p
        self.sigma2_ = resid @ resid / self.dof_
        self.se_ = np.sqrt(np.diag(self.sigma2_ * np.linalg.inv(A.T @ A)))
        self.t_ = self.coef_ / self.se_
        self.p_ = 2 * stats.t.sf(np.abs(self.t_), self.dof_)
        return self

    def predict(self, X):
        return add_intercept(X) @ self.coef_


class GradientDescentRegression:

    def __init__(self, lr=0.05, momentum=0.9, max_iter=20000, tol=1e-12):
        self.lr, self.momentum, self.max_iter, self.tol = lr, momentum, max_iter, tol

    def fit(self, X, y):
        A = add_intercept(X)
        y = np.asarray(y, dtype=float)
        n = len(y)
        w = np.zeros(A.shape[1])
        v = np.zeros_like(w)
        self.loss_history_ = []
        prev = np.inf
        for it in range(self.max_iter):
            r = A @ w - y
            loss = r @ r / n
            self.loss_history_.append(loss)
            if abs(prev - loss) < self.tol:
                break
            prev = loss
            grad = 2 / n * A.T @ r
            v = self.momentum * v - self.lr * grad
            w = w + v
        self.n_iter_ = it + 1
        self.coef_ = w
        return self

    def predict(self, X):
        return add_intercept(X) @ self.coef_


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "MAPE": float(100 * np.mean(np.abs((y_true - y_pred) / y_true))),
        "R2": float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


prep = Preprocessor().fit(train_df)
X_train = prep.transform(train_df)
y_train = target_transform(train_df[TARGET])
X_test = prep.transform(test_df)
y_test = test_df[TARGET].to_numpy(float)
features = list(X_train.columns)
results["n_features_encoded"] = len(features)
results["city_ref"], results["type_ref"] = prep.city_ref_, prep.type_ref_

preview = X_train.iloc[:5, :10].copy()
preview.columns = [c.replace("_sqft", "") for c in preview.columns]
write_table("prepared_preview", preview.round(3), col_fmt="r" * preview.shape[1])

ols = LeastSquaresRegression().fit(X_train, y_train)
gd = GradientDescentRegression().fit(X_train, y_train)
results["gd_iterations"] = gd.n_iter_
results["gd_final_loss"] = float(gd.loss_history_[-1])
results["ols_train_mse_log"] = float(np.mean((ols.predict(X_train) - y_train) ** 2))
results["max_abs_coef_diff"] = float(np.max(np.abs(ols.coef_ - gd.coef_)))

names = ["intercept"] + features
coef_tab = pd.DataFrame({"Variable": names, "OLS": ols.coef_, "GD": gd.coef_,
                         "Difference": ols.coef_ - gd.coef_})
coef_tab["OLS"] = coef_tab["OLS"].map(lambda v: f"{v:.5f}")
coef_tab["GD"] = coef_tab["GD"].map(lambda v: f"{v:.5f}")
coef_tab["Difference"] = coef_tab["Difference"].map(lambda v: f"{v:.1e}")
write_table("coefficients", coef_tab, col_fmt="lrrr",
            caption="Coefficients estimated by least squares (OLS) and gradient descent (GD)")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(np.arange(1, len(gd.loss_history_) + 1), gd.loss_history_, color=BLUE, linewidth=2)
ax.axhline(results["ols_train_mse_log"], color=ORANGE, linestyle="--", linewidth=1.5,
           label="OLS minimum")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel("MSE (log-price scale)")
ax.legend(frameon=False)
save(fig, "gd_loss")

ALPHA = 0.05
sig_tab = pd.DataFrame({"Variable": names, "Coef.": ols.coef_, "Std. err.": ols.se_,
                        "t": ols.t_, "p-value": ols.p_})
sig_tab_fmt = sig_tab.copy()
sig_tab_fmt["Coef."] = sig_tab["Coef."].map(lambda v: f"{v:.4f}")
sig_tab_fmt["Std. err."] = sig_tab["Std. err."].map(lambda v: f"{v:.4f}")
sig_tab_fmt["t"] = sig_tab["t"].map(lambda v: f"{v:.2f}")
sig_tab_fmt["p-value"] = sig_tab["p-value"].map(lambda v: f"{v:.4f}" if v >= 1e-4 else "$<$0.0001")
sig_tab_fmt["Significant"] = np.where(sig_tab["p-value"] < ALPHA, "yes", "no")
write_table("significance_full", sig_tab_fmt, col_fmt="lrrrrc",
            caption="Significance of the coefficients of the full model ($\\alpha = 0.05$)")
results["insignificant_full"] = sig_tab.loc[sig_tab["p-value"] >= ALPHA, "Variable"].tolist()

selected = features.copy()
elimination_log = []
while True:
    m = LeastSquaresRegression().fit(X_train[selected], y_train)
    p = pd.Series(m.p_[1:], index=selected)
    worst = p.idxmax()
    if p[worst] < ALPHA:
        break
    elimination_log.append({"Step": len(elimination_log) + 1, "Removed variable": worst,
                            "p-value": f"{p[worst]:.4f}"})
    selected.remove(worst)
write_table("elimination", pd.DataFrame(elimination_log), col_fmt="clr")
final_ols = LeastSquaresRegression().fit(X_train[selected], y_train)
results["n_selected"] = len(selected)
results["eliminated"] = [e["Removed variable"] for e in elimination_log]

final_tab = pd.DataFrame({"Variable": ["intercept"] + selected, "Coef.": final_ols.coef_,
                          "t": final_ols.t_, "p-value": final_ols.p_})
final_tab["Effect, %"] = 100 * (np.exp(final_tab["Coef."]) - 1)
final_tab.loc[0, "Effect, %"] = np.nan
final_tab["Coef."] = final_tab["Coef."].map(lambda v: f"{v:.4f}")
final_tab["t"] = final_tab["t"].map(lambda v: f"{v:.2f}")
final_tab["p-value"] = final_tab["p-value"].map(lambda v: f"{v:.4f}" if v >= 1e-4 else "$<$0.0001")
final_tab["Effect, %"] = final_tab["Effect, %"].map(lambda v: "--" if pd.isna(v) else f"{v:+.1f}")
write_table("significance_final", final_tab, col_fmt="lrrrr",
            caption="Coefficients of the final model (significant variables only)")

top3 = pd.Series(np.abs(final_ols.t_[1:]), index=selected).sort_values(ascending=False).index[:3].tolist()
results["top3"] = top3

K = 5


def kfold_indices(n, k, seed=SEED):
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, k)


def cross_validate(df, columns, k=K, estimator=LeastSquaresRegression):
    folds = kfold_indices(len(df), k)
    rows = []
    for i, val_idx in enumerate(folds):
        tr_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        tr, va = df.iloc[tr_idx], df.iloc[val_idx]
        p = Preprocessor().fit(tr)
        Xtr, Xva = p.transform(tr)[columns], p.transform(va)[columns]
        model = estimator().fit(Xtr, target_transform(tr[TARGET]))
        pred = target_inverse(model.predict(Xva))
        rows.append({"Fold": i + 1, **metrics(va[TARGET], pred)})
    return pd.DataFrame(rows)


cases = {
    "Significant": selected,
    "Top 3": top3,
    "All": features,
}
cv_results = {name: cross_validate(train_df, cols) for name, cols in cases.items()}

cv_sig = cv_results["Significant"].copy()
summary_row = {"Fold": "Mean", **cv_sig.drop(columns="Fold").mean().to_dict()}
std_row = {"Fold": "St. dev.", **cv_sig.drop(columns="Fold").std().to_dict()}
cv_sig = pd.concat([cv_sig, pd.DataFrame([summary_row, std_row])], ignore_index=True)
for c in ["RMSE", "MAE"]:
    cv_sig[c] = cv_sig[c].map(lambda v: f"{v:,.0f}")
cv_sig["MAPE"] = cv_sig["MAPE"].map(lambda v: f"{v:.2f}")
cv_sig["R2"] = cv_sig["R2"].map(lambda v: f"{v:.4f}")
cv_sig = cv_sig.rename(columns={"MAPE": "MAPE, %", "R2": "$R^2$"})
write_table("cv_folds", cv_sig, col_fmt="lrrrr")

cv_rows = []
for name, r in cv_results.items():
    row = {"Model": name, "Vars": len(cases[name])}
    for m_ in ["RMSE", "MAE", "MAPE", "R2"]:
        dec = 0 if m_ in ("RMSE", "MAE") else (2 if m_ == "MAPE" else 4)
        row[m_] = f"{r[m_].mean():,.{dec}f} $\\pm$ {r[m_].std():,.{dec}f}"
    cv_rows.append(row)
cv_summary = pd.DataFrame(cv_rows).rename(columns={"MAPE": "MAPE, %", "R2": "$R^2$"})
write_table("cv_summary", cv_summary, col_fmt="lrrrrr")
results["cv"] = {n: r.drop(columns="Fold").agg(["mean", "std"]).to_dict() for n, r in cv_results.items()}

fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, m_ in zip(axes, ["RMSE", "MAE", "MAPE", "R2"]):
    data = [cv_results[n][m_] / (1000 if m_ in ("RMSE", "MAE") else 1) for n in cases]
    bp = ax.boxplot(data, tick_labels=list(cases), widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK), whiskerprops=dict(color=MUTED),
                    capprops=dict(color=MUTED))
    for patch, col in zip(bp["boxes"], [BLUE, ORANGE, AQUA]):
        patch.set(facecolor=col, alpha=.45, edgecolor=col)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.full(len(d), i) + np.linspace(-.08, .08, len(d)), d, s=10, color=INK, zorder=3)
    unit = ", thousand CAD" if m_ in ("RMSE", "MAE") else (", %" if m_ == "MAPE" else "")
    ax.set_title(("$R^2$" if m_ == "R2" else m_) + unit, fontsize=10)
    ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "cv_boxplots")

test_rows = []
test_preds = {}
for name, cols in cases.items():
    m = LeastSquaresRegression().fit(X_train[cols], y_train)
    pred_tr = target_inverse(m.predict(X_train[cols]))
    pred_te = target_inverse(m.predict(X_test[cols]))
    test_preds[name] = pred_te
    for split, yt, yp in [("Train", train_df[TARGET], pred_tr), ("Test", y_test, pred_te)]:
        test_rows.append({"Model": name, "Sample": split, **metrics(yt, yp)})
test_tab = pd.DataFrame(test_rows)
results["test"] = test_tab.to_dict(orient="records")
t = test_tab.copy()
for c in ["RMSE", "MAE"]:
    t[c] = t[c].map(lambda v: f"{v:,.0f}")
t["MAPE"] = t["MAPE"].map(lambda v: f"{v:.2f}")
t["R2"] = t["R2"].map(lambda v: f"{v:.4f}")
write_table("test_metrics", t.rename(columns={"MAPE": "MAPE, %", "R2": "$R^2$"}), col_fmt="llrrrr")

pred = test_preds["Significant"]
resid = y_test - pred
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
ax = axes[0, 0]
ax.scatter(y_test / 1000, pred / 1000, s=10, alpha=.5, color=BLUE, edgecolors="none")
lim = [min(y_test.min(), pred.min()) / 1000, max(y_test.max(), pred.max()) / 1000]
ax.plot(lim, lim, color=ORANGE, linewidth=1.5, label="ideal prediction")
ax.set_xlabel("actual sale_price, thousand CAD")
ax.set_ylabel("predicted, thousand CAD")
ax.legend(frameon=False)
ax.set_title("(a) Predicted vs. actual")
ax = axes[0, 1]
ax.scatter(pred / 1000, resid / 1000, s=10, alpha=.5, color=BLUE, edgecolors="none")
ax.axhline(0, color=ORANGE, linewidth=1.5)
ax.set_xlabel("predicted, thousand CAD")
ax.set_ylabel("residual, thousand CAD")
ax.set_title("(b) Residuals vs. predicted")
ax = axes[1, 0]
log_resid = np.log(y_test) - np.log(pred)
ax.hist(log_resid, bins=35, color=BLUE, edgecolor="white", linewidth=.6, density=True)
xs = np.linspace(log_resid.min(), log_resid.max(), 200)
ax.plot(xs, stats.norm.pdf(xs, log_resid.mean(), log_resid.std()), color=ORANGE, linewidth=1.5,
        label="normal fit")
ax.set_xlabel("residual, ln scale")
ax.legend(frameon=False)
ax.set_title("(c) Distribution of log residuals")
ax = axes[1, 1]
(osm, osr), (slope, inter, _) = stats.probplot(log_resid, dist="norm")
ax.scatter(osm, osr, s=8, color=BLUE, edgecolors="none")
ax.plot(osm, slope * osm + inter, color=ORANGE, linewidth=1.5)
ax.set_xlabel("theoretical quantiles")
ax.set_ylabel("ordered log residuals")
ax.set_title("(d) Normal Q-Q plot")
fig.tight_layout()
save(fig, "test_residuals")
results["test_resid_shapiro_p"] = float(stats.shapiro(log_resid).pvalue)
results["test_abs_pct_err_within_10"] = float(np.mean(np.abs(resid / y_test) < .10))
results["test_abs_pct_err_within_20"] = float(np.mean(np.abs(resid / y_test) < .20))

err_type = pd.DataFrame({"type": test_df["property_type"], "ape": 100 * np.abs(resid / y_test)})
err_type = err_type.groupby("type")["ape"].agg(["count", "mean"]).reset_index()
err_type.columns = ["Property type", "Test records", "MAPE, %"]
write_table("test_error_by_type", err_type, col_fmt="lrr")

sk = LinearRegression().fit(X_train[selected], y_train)
sk_pred = target_inverse(sk.predict(X_test[selected]))
own_pred = test_preds["Significant"]
results["sk_max_coef_diff"] = float(np.max(np.abs(np.r_[sk.intercept_, sk.coef_] - final_ols.coef_)))
gd_sel = GradientDescentRegression().fit(X_train[selected], y_train)
gd_pred = target_inverse(gd_sel.predict(X_test[selected]))
cmp_rows = []
for name, p_ in [("Own OLS", own_pred), ("Own gradient descent", gd_pred),
                 ("scikit-learn LinearRegression", sk_pred)]:
    m_ = metrics(y_test, p_)
    cmp_rows.append({"Implementation": name, "RMSE": f"{m_['RMSE']:,.0f}",
                     "MAE": f"{m_['MAE']:,.0f}", "MAPE, %": f"{m_['MAPE']:.3f}",
                     "$R^2$": f"{m_['R2']:.5f}"})
write_table("sklearn_comparison", pd.DataFrame(cmp_rows), col_fmt="lrrrr")
skl_cmp = pd.DataFrame({"Variable": ["intercept"] + selected,
                        "Own OLS": final_ols.coef_, "scikit-learn": np.r_[sk.intercept_, sk.coef_]})
skl_cmp["Difference"] = (skl_cmp["Own OLS"] - skl_cmp["scikit-learn"]).map(lambda v: f"{v:.1e}")
skl_cmp["Own OLS"] = skl_cmp["Own OLS"].map(lambda v: f"{v:.6f}")
skl_cmp["scikit-learn"] = skl_cmp["scikit-learn"].map(lambda v: f"{v:.6f}")
write_table("sklearn_coefficients", skl_cmp.head(12), col_fmt="lrrr")


class HousePricePredictor:

    def __init__(self, preprocessor, model, columns):
        self.preprocessor, self.model, self.columns = preprocessor, model, columns

    def predict_one(self, record: dict) -> float:
        df = pd.DataFrame([record])
        for c in ["lot_size_sqft", "renovation_year"]:
            df[c] = pd.to_numeric(df.get(c), errors="coerce")
        X = self.preprocessor.transform(df)[self.columns]
        return float(target_inverse(self.model.predict(X))[0])


predictor = HousePricePredictor(prep, final_ols, selected)
examples = [
    {"city": "Montréal", "neighborhood": "Plateau-Mont-Royal", "property_type": "Condo",
     "bedrooms": 2, "bathrooms": 1, "living_area_sqft": 850, "lot_size_sqft": None,
     "year_built": 1995, "renovation_year": 2018, "garage": "No", "basement": "No",
     "sale_year": 2025},
    {"city": "Laval", "neighborhood": "Fabreville", "property_type": "Single Family",
     "bedrooms": 4, "bathrooms": 2, "living_area_sqft": 1800, "lot_size_sqft": 7500,
     "year_built": 1985, "renovation_year": None, "garage": "Yes", "basement": "Yes",
     "sale_year": 2024},
]
results["example_predictions"] = [predictor.predict_one(r) for r in examples]
sample_rows = []
for i in range(8):
    rec = test_df.drop(columns=TARGET).iloc[i].to_dict()
    p_ = predictor.predict_one(rec)
    a_ = test_df[TARGET].iloc[i]
    sample_rows.append({"City": rec["city"], "Type": rec["property_type"],
                        "Area, sqft": rec["living_area_sqft"], "Actual": f"{a_:,.0f}",
                        "Predicted": f"{p_:,.0f}", "Error, %": f"{100 * (p_ - a_) / a_:+.1f}"})
write_table("sample_predictions", pd.DataFrame(sample_rows), col_fmt="llrrrr")

(TAB / "results.json").write_text(json.dumps(results, indent=2, default=float, ensure_ascii=False))
print(json.dumps(results, indent=2, default=float, ensure_ascii=False))
