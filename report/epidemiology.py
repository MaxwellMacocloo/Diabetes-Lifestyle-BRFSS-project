"""Descriptive and inferential analysis of lifestyle factors and diabetes (BRFSS 2015)."""
import json, os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from common import *
warnings.filterwarnings("ignore")
style()
out = {}

raw = load(drop_duplicates=False); df = load()
dup_mask = raw.duplicated(keep="first")
out["n_raw"], out["n_clean"], out["n_dup"] = len(raw), len(df), int(dup_mask.sum())
out["prev_raw"], out["prev_clean"] = raw[TARGET].mean(), df[TARGET].mean()
out["prev_among_removed"] = raw.loc[dup_mask, TARGET].mean()
out["cases_clean"] = int(df[TARGET].sum())
# what removed duplicates look like
out["removed_profile"] = raw.loc[dup_mask, ["BMI", "Age", "GenHlth", "HighBP", "PhysActivity", "Smoker"]].mean().round(3).to_dict()
out["kept_profile"] = df[["BMI", "Age", "GenHlth", "HighBP", "PhysActivity", "Smoker"]].mean().round(3).to_dict()
out["bmi_ge_60"] = int((df.BMI >= 60).sum())

# ---------------- crude associations for binary factors
def crude(d, col):
    a = d.loc[d[col] == 1, TARGET]; b = d.loc[d[col] == 0, TARGET]
    n11, n10, n01, n00 = a.sum(), len(a) - a.sum(), b.sum(), len(b) - b.sum()
    orr = (n11 * n00) / (n10 * n01); se = np.sqrt(1 / n11 + 1 / n10 + 1 / n01 + 1 / n00)
    chi2, p, *_ = stats.chi2_contingency([[n11, n10], [n01, n00]])
    return dict(prev_exposed=a.mean(), prev_unexposed=b.mean(), pct_exposed=(d[col] == 1).mean(),
                OR=orr, lo=np.exp(np.log(orr) - 1.96 * se), hi=np.exp(np.log(orr) + 1.96 * se), p=p)
out["crude"] = {c: crude(df, c) for c in BINARY}

# continuous / ordinal gradients
df["BMI_cat"] = pd.cut(df.BMI, BMI_BINS, labels=BMI_LAB, right=False)
out["prev_by_bmi"] = df.groupby("BMI_cat", observed=True)[TARGET].agg(["mean", "size"]).round(4).to_dict(orient="index")
out["prev_by_age"] = df.groupby("Age")[TARGET].mean().round(4).to_dict()
out["prev_by_income"] = df.groupby("Income")[TARGET].mean().round(4).to_dict()
out["prev_by_edu"] = df.groupby("Education")[TARGET].mean().round(4).to_dict()
out["prev_by_genhlth"] = df.groupby("GenHlth")[TARGET].mean().round(4).to_dict()
out["mean_by_class"] = df.groupby(TARGET)[NUMERICAL + ORDINAL].mean().round(3).to_dict()
out["mwu"] = {c: float(stats.mannwhitneyu(df.loc[df[TARGET] == 1, c], df.loc[df[TARGET] == 0, c]).pvalue) for c in NUMERICAL}

# ---------------- lifestyle behaviour score (0-4): never smoked, active, fruit, veg
df["LifeScore"] = (1 - df.Smoker) + df.PhysActivity + df.Fruits + df.Veggies
out["prev_by_score"] = df.groupby("LifeScore")[TARGET].agg(["mean", "size"]).round(4).to_dict(orient="index")
heat = df.pivot_table(index="LifeScore", columns="BMI_cat", values=TARGET, aggfunc="mean", observed=True)
out["score_bmi_heat"] = heat.round(4).to_dict()

# ---------------- multivariable logistic regression
bmi_d = pd.get_dummies(df.BMI_cat, prefix="BMI", drop_first=False).astype(float).drop(columns="BMI_18.5-24.9")
age_d = pd.get_dummies(df.Age, prefix="Age", drop_first=True).astype(float)
inc_d = pd.get_dummies(df.Income, prefix="Inc", drop_first=True).astype(float)
edu_d = pd.get_dummies(df.Education, prefix="Edu", drop_first=True).astype(float)
gen_d = pd.get_dummies(df.GenHlth, prefix="Gen", drop_first=True).astype(float)
life_beh = df[["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"]].astype(float)
demo = pd.concat([df[["Sex"]].astype(float), age_d, inc_d, edu_d], axis=1)
clin = pd.concat([df[["HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk",
                      "AnyHealthcare", "NoDocbcCost"]].astype(float), gen_d,
                  (df[["MentHlth", "PhysHlth"]] / 10).astype(float)], axis=1)

def fit(X):
    m = sm.Logit(df[TARGET].astype(float), sm.add_constant(X)).fit(disp=0, maxiter=200)
    ci = m.conf_int()
    t = pd.DataFrame({"AOR": np.exp(m.params), "lo": np.exp(ci[0]), "hi": np.exp(ci[1]), "p": m.pvalues}).drop(index="const")
    return m, t
m0, t0 = fit(pd.concat([bmi_d, life_beh], axis=1))                       # lifestyle only
m1, t1 = fit(pd.concat([bmi_d, life_beh, demo], axis=1))                 # + demographics
m2, t2 = fit(pd.concat([bmi_d, life_beh, demo, clin], axis=1))           # + clinical
keys = list(bmi_d.columns) + list(life_beh.columns)
out["aor"] = {name: t.loc[keys].round(4).to_dict(orient="index") for name, t in [("M0", t0), ("M1", t1), ("M2", t2)]}
out["aor_M1_demo"] = t1.loc[["Sex"] + [c for c in t1.index if c.startswith(("Age_", "Inc_", "Edu_"))]].round(4).to_dict(orient="index")
out["aor_M2_clin"] = t2.loc[[c for c in clin.columns]].round(4).to_dict(orient="index")
out["model_fit"] = {k: dict(pseudo_r2=m.prsquared, aic=m.aic, n=int(m.nobs)) for k, m in [("M0", m0), ("M1", m1), ("M2", m2)]}

# lifestyle score, adjusted for demographics (+ BMI)
sc_d = pd.get_dummies(df.LifeScore, prefix="Score").astype(float).drop(columns="Score_0")
_, ts = fit(pd.concat([sc_d, demo], axis=1)); _, ts2 = fit(pd.concat([sc_d, bmi_d, demo], axis=1))
out["aor_score"] = ts.loc[sc_d.columns].round(4).to_dict(orient="index")
out["aor_score_bmi"] = ts2.loc[sc_d.columns].round(4).to_dict(orient="index")
# per-point trend
_, tt = fit(pd.concat([df[["LifeScore"]].astype(float), bmi_d, demo], axis=1))
out["aor_score_trend_bmi"] = tt.loc["LifeScore"].round(4).to_dict()

# activity x obesity interaction
df["Obese"] = (df.BMI >= 30).astype(float)
Xi = pd.concat([df[["Obese", "PhysActivity"]].astype(float), (df.Obese * df.PhysActivity).rename("ObesexActive"),
                df[["Smoker", "Fruits", "Veggies", "HvyAlcoholConsump"]].astype(float), demo], axis=1)
_, ti = fit(Xi); out["interaction"] = ti.loc[["Obese", "PhysActivity", "ObesexActive"]].round(4).to_dict(orient="index")
out["prev_obese_active"] = df.groupby(["Obese", "PhysActivity"])[TARGET].mean().round(4).rename(lambda x: str(x)).to_dict()
out["prev_obese_active"] = {f"obese={int(a)},active={int(b)}": v for (a, b), v in df.groupby(["Obese", "PhysActivity"])[TARGET].mean().round(4).items()}

# population attributable fraction (Miettinen), from demographically adjusted model with obese/inactive binaries
Xp = pd.concat([df[["Obese"]].astype(float), (1 - df.PhysActivity).rename("Inactive").astype(float),
                df[["Smoker", "Fruits", "Veggies", "HvyAlcoholConsump"]].astype(float), demo], axis=1)
_, tp = fit(Xp)
cases = df[df[TARGET] == 1]
out["paf"] = {}
for k, expo in [("Obese", cases.BMI >= 30), ("Inactive", cases.PhysActivity == 0), ("Smoker", cases.Smoker == 1)]:
    orr = tp.loc[k, "AOR"]; pc = expo.mean()
    out["paf"][k] = dict(AOR=orr, lo=tp.loc[k, "lo"], hi=tp.loc[k, "hi"], prev_in_cases=pc, PAF=pc * (orr - 1) / orr)

# sensitivity: M1 on data with duplicates kept
rawc = raw.copy(); rawc["BMI_cat"] = pd.cut(rawc.BMI, BMI_BINS, labels=BMI_LAB, right=False)
Xr = pd.concat([pd.get_dummies(rawc.BMI_cat, prefix="BMI").astype(float).drop(columns="BMI_18.5-24.9"),
                rawc[["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "Sex"]].astype(float),
                pd.get_dummies(rawc.Age, prefix="Age", drop_first=True).astype(float),
                pd.get_dummies(rawc.Income, prefix="Inc", drop_first=True).astype(float),
                pd.get_dummies(rawc.Education, prefix="Edu", drop_first=True).astype(float)], axis=1)
mr = sm.Logit(rawc[TARGET].astype(float), sm.add_constant(Xr)).fit(disp=0, maxiter=200)
out["aor_M1_withdups"] = {k: float(np.exp(mr.params[k])) for k in keys}

json.dump(out, open(os.path.join(HERE, "results_epi.json"), "w"), indent=1, default=float)

# ===================== FIGURES
# E1: overview: class balance, BMI dist by class, age gradient
fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.05))
cnt = df[TARGET].value_counts().sort_index()
ax[0].bar(["No diabetes", "Diabetes /\nprediabetes"], cnt.values, color=[BLUE, RED], width=.6)
for i, v in enumerate(cnt.values): ax[0].text(i, v * 1.01, f"{v:,}\n({v / cnt.sum():.1%})", ha="center", va="bottom", fontsize=6.5)
ax[0].set_ylim(0, cnt.max() * 1.25); ax[0].set_ylabel("Respondents"); ax[0].set_title("(a) Outcome distribution")
bins = np.arange(12, 61, 1)
for k, c, lab in [(0, BLUE, "No diabetes"), (1, RED, "Diabetes")]:
    ax[1].hist(df.loc[df[TARGET] == k, "BMI"].clip(upper=60), bins=bins, density=True, alpha=.55, color=c, label=lab)
ax[1].set_xlabel("BMI (kg/m$^2$, clipped at 60)"); ax[1].set_ylabel("Density"); ax[1].legend(frameon=False); ax[1].set_title("(b) BMI by outcome")
pa = df.groupby("Age")[TARGET].mean()
ax[2].plot(range(1, 14), pa.values * 100, "o-", color=RED, ms=3)
ax[2].set_xticks(range(1, 14, 2), AGE_LAB[::2], rotation=45, ha="right"); ax[2].set_ylabel("Prevalence (%)"); ax[2].set_title("(c) Prevalence by age group")
fig.tight_layout(w_pad=1.1); fig.savefig(os.path.join(FIG, "e1_overview.pdf")); plt.close(fig)

# E2: prevalence by lifestyle factor (exposed vs unexposed)
facs = ["Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"]
fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(facs)); w = .38
ax[0].barh(y + w / 2, [out["crude"][f]["prev_unexposed"] * 100 for f in facs], w, color=GREY, label="No")
ax[0].barh(y - w / 2, [out["crude"][f]["prev_exposed"] * 100 for f in facs], w, color=BLUE, label="Yes")
ax[0].set_yticks(y, [LABEL[f] for f in facs]); ax[0].invert_yaxis(); ax[0].set_xlabel("Diabetes prevalence (%)")
ax[0].set_xlim(0, 30); ax[0].legend(frameon=False, title="Behaviour\nreported", title_fontsize=6.5, loc="upper right"); ax[0].set_title("(a) Prevalence by lifestyle behaviour")
pb = df.groupby("BMI_cat", observed=True)[TARGET].mean() * 100
ax[1].bar(range(len(pb)), pb.values, color=[GREEN, BLUE, ORANGE, RED, RED, RED], alpha=.85)
for i, v in enumerate(pb.values): ax[1].text(i, v + .6, f"{v:.1f}", ha="center", fontsize=6.5)
ax[1].set_xticks(range(len(pb)), BMI_LAB, rotation=30); ax[1].set_xlabel("BMI category (kg/m$^2$)"); ax[1].set_ylabel("Prevalence (%)")
ax[1].set_title("(b) Prevalence by BMI category")
fig.tight_layout(w_pad=1.3); fig.savefig(os.path.join(FIG, "e2_lifestyle_prev.pdf")); plt.close(fig)

# E3: forest plot AORs across models
rows = [("BMI_<18.5", "BMI <18.5"), ("BMI_25-29.9", "BMI 25-29.9"), ("BMI_30-34.9", "BMI 30-34.9"),
        ("BMI_35-39.9", "BMI 35-39.9"), ("BMI_40+", "BMI 40+"), ("Smoker", LABEL["Smoker"]),
        ("PhysActivity", LABEL["PhysActivity"]), ("Fruits", LABEL["Fruits"]), ("Veggies", LABEL["Veggies"]),
        ("HvyAlcoholConsump", LABEL["HvyAlcoholConsump"])]
fig, ax = plt.subplots(figsize=(COL1, 3.1))
for j, (name, t, col, mk) in enumerate([("Unadjusted (lifestyle only)", t0, GREY, "s"),
                                        ("+ demographics", t1, BLUE, "o"), ("+ clinical", t2, RED, "D")]):
    yy = np.arange(len(rows)) + (j - 1) * .25
    a = np.array([t.loc[k, "AOR"] for k, _ in rows]); lo = np.array([t.loc[k, "lo"] for k, _ in rows]); hi = np.array([t.loc[k, "hi"] for k, _ in rows])
    ax.errorbar(a, yy, xerr=[a - lo, hi - a], fmt=mk, ms=3, color=col, elinewidth=.8, capsize=0, label=name)
ax.axvline(1, color="k", lw=.6, ls="--"); ax.set_xscale("log"); ax.set_xlim(.3, 10)
from matplotlib.ticker import NullFormatter; ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"]); ax.set_yticks(range(len(rows)), [l for _, l in rows]); ax.invert_yaxis()
ax.set_xlabel("Odds ratio (95% CI, log scale); ref. BMI 18.5-24.9")
ax.legend(frameon=False, fontsize=6, loc="lower right")
fig.savefig(os.path.join(FIG, "e3_forest.pdf")); plt.close(fig)

# E4: lifestyle score x BMI heatmap + score gradient
fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.35), gridspec_kw={"width_ratios": [1, 1.25]})
ps = df.groupby("LifeScore")[TARGET].mean() * 100; ns = df.groupby("LifeScore").size()
ax[0].bar(ps.index, ps.values, color=[RED, ORANGE, "#c9b458", "#7fae6a", GREEN])
for i, (v, n) in enumerate(zip(ps.values, ns.values)): ax[0].text(i, v + .4, f"{v:.1f}%\n(n={n:,})", ha="center", fontsize=6)
ax[0].set_ylim(0, ps.max() * 1.3); ax[0].set_xlabel("Healthy-behaviour score (0-4)"); ax[0].set_ylabel("Prevalence (%)")
ax[0].set_title("(a) Prevalence by healthy-behaviour score")
hm = heat.values * 100
im = ax[1].imshow(hm, cmap="Reds", aspect="auto", origin="lower")
ax[1].set_xticks(range(len(heat.columns)), heat.columns, rotation=30); ax[1].set_yticks(range(5), range(5))
ax[1].set_xlabel("BMI category"); ax[1].set_ylabel("Healthy-behaviour score")
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        ax[1].text(j, i, f"{hm[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if hm[i, j] > 25 else "black")
fig.colorbar(im, ax=ax[1], fraction=.05, pad=.02, label="Prevalence (%)").ax.tick_params(labelsize=6)
ax[1].set_title("(b) Joint effect of behaviour score and BMI")
fig.tight_layout(w_pad=1.3); fig.savefig(os.path.join(FIG, "e4_score.pdf")); plt.close(fig)

# E5: socioeconomic & general-health gradients
fig, ax = plt.subplots(1, 3, figsize=(COL2, 2.0), sharey=False)
for a, col, lab, c in [(ax[0], "Income", INC_LAB, BLUE), (ax[1], "Education", EDU_LAB, PURPLE), (ax[2], "GenHlth", GEN_LAB, RED)]:
    p = df.groupby(col)[TARGET].mean() * 100
    a.bar(range(len(p)), p.values, color=c, alpha=.85); a.set_xticks(range(len(p)), lab, rotation=40, ha="right")
    a.set_ylabel("Prevalence (%)")
ax[0].set_title("(a) Household income"); ax[1].set_title("(b) Education"); ax[2].set_title("(c) Self-rated general health")
fig.tight_layout(w_pad=1.0); fig.savefig(os.path.join(FIG, "e5_gradients.pdf")); plt.close(fig)

print(json.dumps({k: out[k] for k in ["n_raw", "n_clean", "n_dup", "prev_raw", "prev_clean", "prev_among_removed", "removed_profile", "kept_profile",
                                       "prev_by_bmi", "prev_by_score", "aor", "aor_score", "aor_score_bmi", "aor_score_trend_bmi", "interaction",
                                       "prev_obese_active", "paf", "model_fit", "aor_M1_withdups", "bmi_ge_60"]}, indent=1, default=float))
print(pd.DataFrame(out["crude"]).T.round(4).to_string())
print(pd.DataFrame(out["aor_M2_clin"]).T.round(3).to_string())
print("age", out["prev_by_age"]); print("inc", out["prev_by_income"]); print("edu", out["prev_by_edu"]); print("gen", out["prev_by_genhlth"])
print(pd.DataFrame(out["mean_by_class"]).round(2).to_string())
