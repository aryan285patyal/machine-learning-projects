"""Draw the README images from the project data, in light and dark versions.

Run from the repository root after downloading the Walmart data
(see walmart-demand-forecasting/data/README.md):

    python assets/make_readme_figures.py

The models use the same settings as the notebooks.
"""
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import confusion_matrix, mean_squared_error
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
TURBINE = ROOT / "gas-turbine-energy-prediction"
WALMART = ROOT / "walmart-demand-forecasting"

THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", soft="#59636e", grid="#e6eaef",
                  a="#257de0", b="#f47230", c="#00a181", cmap="Blues"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", soft="#9198a1", grid="#262c36",
                 a="#4a9df5", b="#f0803c", c="#12b898", cmap=None),
}


def start(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 13,
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["ink"], "axes.labelcolor": t["soft"],
        "xtick.color": t["soft"], "ytick.color": t["soft"],
        "axes.edgecolor": t["grid"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
        "axes.axisbelow": True, "grid.color": t["grid"], "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 12, "legend.frameon": False,
    })
    return t


def save(fig, folder, name, theme):
    fig.savefig(folder / "figures" / f"{name}-{theme}.png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ---------------------------------------------------------------- gas turbine

FEATURES = ["AT", "AP", "AH", "AFDP", "TIT"]
LEVELS = ["Low firing", "Medium firing", "High firing"]


def rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


def make_network(layers, seed):
    return TransformedTargetRegressor(
        MLPRegressor(hidden_layer_sizes=layers, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                     max_iter=500, random_state=seed), transformer=StandardScaler())


def turbine():
    parts = [pd.read_csv(f).assign(year=int(Path(f).stem[3:])) for f in sorted(glob.glob(str(TURBINE / "data/gt_*.csv")))]
    gt = pd.concat(parts, ignore_index=True)
    gt = gt.drop_duplicates(subset=[c for c in gt if c != "year"]).reset_index(drop=True)
    gt["AH"] = gt["AH"].clip(upper=100)
    gt["level"] = pd.qcut(gt["TIT"], 3, labels=LEVELS)

    train, val = gt[gt.year <= 2012], gt[gt.year == 2013]
    fit, test = gt[gt.year <= 2013], gt[gt.year >= 2014].copy()

    s = StandardScaler().fit(train[FEATURES])
    sizes = [(4,), (16,), (16, 8), (64,), (64, 32), (64, 32, 16)]
    curve = []
    for layers in sizes:
        runs = [make_network(layers, k).fit(s.transform(train[FEATURES]), train.TEY) for k in range(3)]
        curve.append([np.mean([rmse(p.TEY, n.predict(s.transform(p[FEATURES]))) for n in runs]) for p in (train, val)])

    s = StandardScaler().fit(fit[FEATURES])
    lasso = Lasso(alpha=0.001, max_iter=10000).fit(s.transform(fit[FEATURES]), fit.TEY)
    nets = [make_network((16, 8), k).fit(s.transform(fit[FEATURES]), fit.TEY.values) for k in range(3)]
    network = lambda frame: np.mean([n.predict(s.transform(frame[FEATURES])) for n in nets], axis=0)
    test["predicted"] = network(test)
    return gt, fit, test, sizes, np.array(curve), lasso, network, s


def draw_turbine(theme, data):
    t = start(theme)
    gt, fit, _, sizes, curve, lasso, network, s = data
    colors = dict(zip(LEVELS, (t["a"], t["c"], t["b"])))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, level in zip(axes, LEVELS):
        part = gt[gt.level == level]
        shown = part.sample(1800, random_state=42)
        slope, base = np.polyfit(part.AT, part.TEY, 1)
        xs = np.array([part.AT.min(), part.AT.max()])
        ax.scatter(shown.AT, shown.TEY, s=9, alpha=0.3, color=colors[level], lw=0)
        ax.plot(xs, slope * xs + base, color=t["ink"], lw=2)
        ax.set_title(f"{level}\n{slope:+.2f} MWh per °C")
        ax.set_xlabel("Ambient temperature (°C)")
    axes[0].set_ylabel("Energy (MWh)")
    fig.tight_layout(w_pad=2)
    save(fig, TURBINE, "temperature-effect", theme)

    fig, ax = plt.subplots(figsize=(12, 4.3))
    x = range(len(sizes))
    ax.plot(x, curve[:, 0], "o-", color=t["a"], lw=2.5, ms=8)
    ax.plot(x, curve[:, 1], "s-", color=t["b"], lw=2.5, ms=8)
    ax.text(5.12, curve[-1, 0], "Training\nyears", va="center")
    ax.text(5.12, curve[-1, 1], "Validation\nyear", va="center")
    ax.annotate("Chosen size", (2, curve[2, 1]), (2, 1.08), ha="center",
                arrowprops=dict(arrowstyle="-", color=t["soft"]))
    ax.set_xticks(x, [" · ".join(map(str, l)) for l in sizes])
    ax.set_xlim(-0.3, 5.75); ax.set_ylim(0.9, 2.5)
    ax.set_xlabel("Units in each hidden layer"); ax.set_ylabel("Error, RMSE (MWh)")
    save(fig, TURBINE, "network-size", theme)

    # Operating levels as in the notebook: k-means on firing temperature alone
    z = StandardScaler().fit_transform(fit[["TIT"]])
    clusters = pd.Series(KMeans(3, n_init=10, random_state=42).fit_predict(z), index=fit.index)
    ranked = fit.groupby(clusters).TIT.mean().sort_values().index
    groups = clusters.map(dict(zip(ranked, LEVELS)))
    temps = np.linspace(5, 30, 26)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for level, tit in zip(LEVELS, (1055, 1085, 1100)):
        near = fit[groups == level]
        plan = pd.DataFrame({"AT": temps, "AP": fit.AP.median(), "AH": fit.AH.median(),
                             "AFDP": near.AFDP.median(), "TIT": tit})[FEATURES]
        for ax, y in zip(axes, (lasso.predict(s.transform(plan)), network(plan))):
            ax.plot(temps, y, color=colors[level], lw=3)
            ax.text(30.5, y[-1], level, va="center")
    for ax, name in zip(axes, ("Lasso: the same slope everywhere", "Neural network: steeper when firing hot")):
        ax.set_title(name); ax.set_xlabel("Ambient temperature (°C)"); ax.set_xlim(4, 39)
        ax.set_xticks([5, 10, 15, 20, 25, 30])
    axes[0].set_ylabel("Predicted energy (MWh)")
    fig.tight_layout(w_pad=2)
    save(fig, TURBINE, "what-if", theme)

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    names, values = ["Baseline", "Lasso", "Neural network"], [11.707, 4.251, 3.256]
    ax.barh(names, values, color=[t["soft"], t["soft"], t["b"]], height=0.58)
    for i, v in enumerate(values):
        ax.text(v + 0.2, i, f"{v:.1f} MWh", va="center", fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(0, 16); ax.grid(False); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="y", colors=t["ink"])
    ax.set_title("Average error on two unseen years", x=-0.5)
    save(fig, TURBINE, "model-comparison", theme)


# -------------------------------------------------------------------- walmart

ITEMS = ["FOODS_3_090", "FOODS_3_586", "FOODS_3_252"]
TIERS = ["Low", "Normal", "High"]


def walmart():
    folder = WALMART / "data"
    sales = pd.read_csv(folder / "sales_train_evaluation.csv")
    sales = sales[sales.item_id.isin(ITEMS)]
    calendar = pd.read_csv(folder / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(folder / "sell_prices.csv")
    df = sales.drop(columns="id").melt(["item_id", "dept_id", "cat_id", "store_id", "state_id"], var_name="d", value_name="units")
    df = df.merge(calendar, on="d").merge(prices[prices.item_id.isin(ITEMS)], on=["store_id", "item_id", "wm_yr_wk"])
    weekend = np.where(df.weekday.isin(["Saturday", "Sunday"]), "Weekend", "Weekday")
    df["day_type"] = df.event_type_1.fillna(pd.Series(weekend, index=df.index))
    df["snap"] = np.select([df.state_id == "CA", df.state_id == "TX"], [df.snap_CA, df.snap_TX], df.snap_WI)
    everything = df.copy()

    df = df[df.date >= "2014-01-01"].sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)
    final = df.copy()
    keys = [df.item_id, df.store_id]
    df["last_week"] = df.groupby(["item_id", "store_id"]).units.shift(7)
    previous = df.groupby(["item_id", "store_id"]).units.shift(1)
    df["last_month"] = previous.groupby(keys).transform(lambda v: v.rolling(28, min_periods=7).mean())
    df = df.dropna(subset=["last_week", "last_month"])
    train, val, test = (df[df.date <= "2015-06-30"], df[(df.date > "2015-06-30") & (df.date <= "2015-12-31")],
                        df[df.date > "2015-12-31"])

    cuts = [-np.inf, *train.units.quantile([1 / 3, 2 / 3]), np.inf]
    tier = lambda p: pd.cut(p.units, cuts, labels=TIERS).astype(str)
    matrices = []
    for cols in (["day_type", "weekday", "month"], ["day_type", "weekday", "month", "item_id", "store_id"]):
        enc = OrdinalEncoder().fit(df[cols].astype(str))
        nb = CategoricalNB().fit(enc.transform(train[cols].astype(str)), tier(train))
        matrices.append(confusion_matrix(tier(test), nb.predict(enc.transform(test[cols].astype(str))), labels=TIERS))

    def features(p):
        return pd.concat([p[["last_week", "last_month", "sell_price", "snap"]],
                          pd.get_dummies(p[["day_type", "weekday", "month", "item_id", "store_id"]].astype(str))], axis=1)
    X = features(train); V = features(val).reindex(columns=X.columns, fill_value=0)
    s = StandardScaler().fit(X)
    ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100]
    curve = []
    for k in ks:
        m = KNeighborsRegressor(k).fit(s.transform(X), train.units)
        curve.append([rmse(train.units, m.predict(s.transform(X))), rmse(val.units, m.predict(s.transform(V)))])
    return everything, final, matrices, ks, np.array(curve)


def draw_walmart(theme, data):
    t = start(theme)
    everything, final, matrices, ks, curve = data

    means = final.groupby("day_type").units.mean().sort_values()
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.barh(means.index, means, height=0.62, color=[t["b"] if d == "Weekend" else t["a"] for d in means.index])
    for i, v in enumerate(means):
        ax.text(v - 0.6, i, f"{v:.0f}", va="center", ha="right", fontweight="bold", color="#ffffff")
    average = final.units.mean()
    ax.axvline(average, color=t["ink"], ls="--", lw=1.5, zorder=0)
    ax.text(average, 5.62, f"Average, {average:.0f}", ha="center")
    ax.set_xlim(0, 51); ax.grid(False); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=t["ink"])
    ax.set_xlabel("Mean units sold per item, per store, per day")
    save(fig, WALMART, "demand-by-day-type", theme)

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("m", [t["bg"], t["a"]])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, m, name in zip(axes, matrices, ("Calendar only", "With item and store")):
        share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=0.85, aspect="auto")
        for i in range(3):
            for j in range(3):
                light_cell = theme == "light" and share[i, j] < 0.55
                ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=17,
                        fontweight="bold" if i == j else "normal", color="#1f2328" if light_cell else "#ffffff")
        ax.set_xticks(range(3), TIERS); ax.set_yticks(range(3), TIERS); ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"{name}: {np.trace(m) / m.sum():.0%} correct")
        ax.set_xlabel("Predicted demand")
    axes[0].set_ylabel("Actual demand")
    fig.tight_layout(w_pad=4)
    save(fig, WALMART, "confusion", theme)

    monthly = everything[everything.date >= "2012-01-01"].groupby([pd.Grouper(key="date", freq="MS"), "item_id"]).units.mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for item, color, shift in zip(ITEMS, (t["b"], t["a"], t["c"]), (4, 0, -2)):
        ax.plot(monthly.index, monthly[item], color=color, lw=2.5)
        ax.text(pd.Timestamp("2016-05-20"), monthly[item].iloc[-1] + shift, item, va="center")
    ax.axvspan(pd.Timestamp("2014-01-01"), pd.Timestamp("2016-05-10"), color=t["soft"], alpha=0.1, lw=0)
    ax.text(pd.Timestamp("2014-01-20"), 142, "Period used for modeling", color=t["soft"])
    ax.set_xlim(pd.Timestamp("2011-12-15"), pd.Timestamp("2017-01-10"))
    ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2012, 2017)]), range(2012, 2017))
    ax.set_ylabel("Mean units sold per day")
    save(fig, WALMART, "sales-by-item", theme)

    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.plot(ks, curve[:, 0], "o-", color=t["a"], lw=2.5, ms=7)
    ax.plot(ks, curve[:, 1], "s-", color=t["b"], lw=2.5, ms=7)
    ax.set_xscale("log"); ax.set_xticks(ks, ks); ax.minorticks_off()
    ax.axvline(30, color=t["soft"], ls="--", lw=1.5)
    ax.text(31, 3, "Chosen, k = 30")
    ax.text(1.08, 24.3, "Validation error"); ax.text(1.5, 3.4, "Training error")
    ax.set_ylim(-1, 27)
    ax.set_xlabel("Number of neighbors averaged (k)"); ax.set_ylabel("Error, RMSE (units)")
    save(fig, WALMART, "choosing-k", theme)

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    names, values = ["Baseline", "Calendar only", "With item and store"], [41.2, 37.6, 66.3]
    ax.barh(names, values, color=[t["soft"], t["soft"], t["b"]], height=0.58)
    for i, v in enumerate(values):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontweight="bold")
    ax.invert_yaxis(); ax.set_xlim(0, 80); ax.grid(False); ax.set_xticks([])
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="y", colors=t["ink"])
    ax.set_title("Tier accuracy on unseen months", x=-0.62)
    save(fig, WALMART, "model-comparison", theme)


# -------------------------------------------------------------------- headers

BG, FG, MUTED, COOL, MID, HOT = "#0f1f2b", "#f4f7f9", "#a9bac6", "#4a9df5", "#2cc4a4", "#ff8a4c"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def header(path, title, lines, facts, proof, height, desc, caption):
    y = 92 if len(title) == 1 else 88
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}" role="img" '
           f'aria-labelledby="title desc" font-family="{SANS}">',
           f'<title id="title">{" ".join(title)}</title>', f'<desc id="desc">{desc}</desc>',
           f'<rect width="1200" height="{height}" rx="20" fill="{BG}"/>', '<g id="title-block">']
    for line in title:
        out.append(f'<text x="56" y="{y}" font-size="54" font-weight="700" letter-spacing="-1" fill="{FG}">{line}</text>'); y += 62
    y -= 8
    for line in lines:
        out.append(f'<text x="56" y="{y}" font-size="24" fill="{MUTED}">{line}</text>'); y += 34
    y = height - 72
    for x, value, label in facts:
        out.append(f'<text x="{x}" y="{y}" font-size="32" font-weight="700" fill="{FG}">{value}</text>'
                   f'<text x="{x}" y="{y + 30}" font-size="18" fill="{MUTED}">{label}</text>')
    out += ['</g>', '<g id="project-data">', *proof,
            f'<text x="1144" y="{height - 24}" text-anchor="end" font-size="18" fill="{MUTED}">{caption}</text>', '</g>', '</svg>']
    path.write_text("\n".join(out), encoding="utf-8")


def scale(v, lo, hi, a, b):
    return a + (np.asarray(v) - lo) / (hi - lo) * (b - a)


def draw_headers(turbine_data, walmart_data):
    gt, _, test, *_ = turbine_data
    shown = test.sample(750, random_state=7)
    x, y = scale(shown.TEY, 100, 172, 730, 1144), scale(shown.predicted, 100, 172, 350, 48)
    color = shown.level.map(dict(zip(LEVELS, (COOL, MID, HOT))))
    proof = [f'<path d="M730 350L1144 48" stroke="{MUTED}" stroke-width="2" stroke-dasharray="6 7" opacity=".7"/>']
    proof += [f'<circle cx="{a:.0f}" cy="{b:.0f}" r="3.4" fill="{c}" opacity=".7"/>' for a, b, c in zip(x, y, color)]
    header(ROOT / "assets/header.svg", ["Machine Learning", "Projects"],
           ["Predicting power plant output and grocery demand", "from real data, tested on dates the models never saw."],
           [(56, "Aryan Patyal", "Computer Science and Data Science, Arizona State University")], proof, 420,
           "Predicted against actual turbine energy for 750 real test readings, which fall close to the diagonal line.",
           "Predicted vs actual energy, unseen years")

    shown = gt.sample(900, random_state=3)
    x, y = scale(shown.TIT, 1020, 1101, 760, 1130), scale(shown.TEY, 100, 175, 300, 44)
    color = np.select([shown.AT < 12, shown.AT < 22], [COOL, MID], HOT)
    proof = [f'<circle cx="{a:.0f}" cy="{b:.0f}" r="3.4" fill="{c}" opacity=".7"/>' for a, b, c in zip(x, y, color) if a > 740]
    header(TURBINE / "figures/header.svg", ["Gas Turbine", "Energy Prediction"],
           ["How much energy will a turbine produce for a", "planned firing level and the expected weather?"],
           [(56, "R² 0.94", "on two unseen years"), (270, "3.3 MWh", "average error"), (460, "36,733", "hourly readings")], proof, 380,
           "Real turbine readings. Energy rises with firing temperature, and cold days reach the highest output.",
           "Energy by firing temperature. Blue is cold air")

    daily = walmart_data[1].groupby("date").units.sum().loc["2016-01-01":]
    xs, ys = scale(np.arange(len(daily)), 0, len(daily) - 1, 730, 1140), scale(daily, 0, daily.max(), 300, 52)
    weekend = daily.index.dayofweek >= 5
    proof = [f'<path d="M{" L".join(f"{a:.1f} {b:.1f}" for a, b in zip(xs, ys))}" fill="none" stroke="{COOL}" stroke-width="2" opacity=".65"/>']
    proof += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{5 if w else 3}" fill="{HOT if w else COOL}"/>' for a, b, w in zip(xs, ys, weekend)]
    header(WALMART / "figures/header.svg", ["Walmart Demand", "Forecasting"],
           ["How much of a perishable item should a store", "order, before it runs out or spoils?"],
           [(56, "66%", "tier accuracy"), (240, "41%", "baseline accuracy"), (440, "10", "stores in 3 states")], proof, 380,
           "Real daily sales for January to May 2016, with a peak on most weekends.",
           "Daily units sold, 2016. Weekends in orange")


if __name__ == "__main__":
    turbine_data, walmart_data = turbine(), walmart()
    for theme in THEMES:
        draw_turbine(theme, turbine_data)
        draw_walmart(theme, walmart_data)
    draw_headers(turbine_data, walmart_data)
    print("test error:", round((turbine_data[2].TEY - turbine_data[2].predicted).abs().mean(), 3))
    print("network size errors:\n", turbine_data[4].round(3))
    print("tier accuracy:", [round(np.trace(m) / m.sum(), 4) for m in walmart_data[2]])
    print("k errors:\n", walmart_data[4].round(3))
