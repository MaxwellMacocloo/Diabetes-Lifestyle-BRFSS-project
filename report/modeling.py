"""Classification models for diabetes (BRFSS 2015): reproduces the notebook pipeline and fixes its evaluation.

* Same cleaning (duplicates dropped), feature lists, split (test_size=0.25, random_state=42) and scaling.
* ROC-AUC computed from predicted probabilities (the notebook used hard labels).
* Adds PR-AUC, Brier score, balanced accuracy, class weighting, threshold tuning, calibration,
  feature-set comparison (lifestyle vs demographics vs clinical), permutation importance,
  5-fold CV and a duplicates-kept sensitivity analysis.
"""
import json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, brier_score_loss, balanced_accuracy_score,
                             roc_curve, precision_recall_curve, confusion_matrix)
from xgboost import XGBClassifier
from common import *
warnings.filterwarnings("ignore")
style()
SEED = 42
out = {}

df = load()
X, y = df[FEATURES], df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED)  # identical to notebook
out["n_train"], out["n_test"], out["prev_test"] = len(X_tr), len(X_te), float(y_te.mean())

def prep(cols=FEATURES):
    num = [c for c in NUMERICAL if c in cols]
    return ColumnTransformer([("num", StandardScaler(), num), ("rest", "passthrough", [c for c in cols if c not in num])])

spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    "XGBoost": XGBClassifier(n_jobs=-1, random_state=SEED, eval_metric="logloss"),
    "KNN": KNeighborsClassifier(n_jobs=-1),
    "SVM (RBF, 30k subsample)": SVC(random_state=SEED),
    # additions
    "Logistic Regression (balanced)": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "XGBoost (tuned, weighted)": XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                                               colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=spw,
                                               n_jobs=-1, random_state=SEED, eval_metric="logloss"),
}

def score_fn(model, Xt):
    if hasattr(model, "predict_proba"): return model.predict_proba(Xt)[:, 1]
    return model.decision_function(Xt)

def metrics(yt, pred, score, proba=True):
    d = dict(accuracy=accuracy_score(yt, pred), precision=precision_score(yt, pred, zero_division=0),
             recall=recall_score(yt, pred), f1=f1_score(yt, pred), f1_weighted=f1_score(yt, pred, average="weighted"),
             balanced_acc=balanced_accuracy_score(yt, pred), auc_from_labels=roc_auc_score(yt, pred),
             roc_auc=roc_auc_score(yt, score), pr_auc=average_precision_score(yt, score))
    d["brier"] = brier_score_loss(yt, score) if proba else None
    return d

rng = np.random.default_rng(SEED)
sub_tr = rng.choice(len(X_tr), 20000, replace=False)  # subsample to report training metrics cheaply
res, scores, fitted, times = {}, {}, {}, {}
for name, clf in MODELS.items():
    t0 = time.time(); pipe = make_pipeline(prep(), clf)
    if name.startswith("SVM"):
        idx = rng.choice(len(X_tr), 30000, replace=False); pipe.fit(X_tr.iloc[idx], y_tr.iloc[idx])
    else:
        pipe.fit(X_tr, y_tr)
    proba = hasattr(clf, "predict_proba")
    s_te = score_fn(pipe, X_te); p_te = pipe.predict(X_te)
    s_tr = score_fn(pipe, X_tr.iloc[sub_tr]); p_tr = pipe.predict(X_tr.iloc[sub_tr])
    res[name] = {"test": metrics(y_te, p_te, s_te, proba), "train": metrics(y_tr.iloc[sub_tr], p_tr, s_tr, proba)}
    scores[name], fitted[name], times[name] = s_te, pipe, time.time() - t0
    print(f"{name:32s} AUC={res[name]['test']['roc_auc']:.4f}  rec={res[name]['test']['recall']:.3f}  ({times[name]:.0f}s)", flush=True)
out["results"], out["fit_seconds"] = res, times

# ---------------- threshold tuning (inner validation split of the training data)
X_in, X_val, y_in, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED, stratify=y_tr)
thr_res = {}
for name in ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost", "XGBoost (tuned, weighted)"]:
    pipe = make_pipeline(prep(), MODELS[name].__class__(**MODELS[name].get_params())).fit(X_in, y_in)
    pv = pipe.predict_proba(X_val)[:, 1]; pr, rc, th = precision_recall_curve(y_val, pv)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None); t_f1 = float(th[np.argmax(f1s)])
    fpr, tpr, thr = roc_curve(y_val, pv); t_youden = float(thr[np.argmax(tpr - fpr)])
    pt = pipe.predict_proba(X_te)[:, 1]
    thr_res[name] = {}
    for lab, t in [("default_0.5", 0.5), ("max_F1", t_f1), ("youden", t_youden)]:
        pred = (pt >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        thr_res[name][lab] = dict(threshold=t, precision=tp / max(tp + fp, 1), recall=tp / (tp + fn), specificity=tn / (tn + fp),
                                  f1=f1_score(y_te, pred), balanced_acc=balanced_accuracy_score(y_te, pred), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
out["thresholds"] = thr_res

# ---------------- bootstrap CI for test AUC of key models
def boot_auc(s, B=1000):
    yt = y_te.values; a = []
    r = np.random.default_rng(0)
    for _ in range(B):
        i = r.integers(0, len(yt), len(yt)); a.append(roc_auc_score(yt[i], s[i]))
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
out["auc_ci"] = {n: boot_auc(scores[n]) for n in ["Logistic Regression", "Gradient Boosting", "XGBoost", "XGBoost (tuned, weighted)", "Random Forest"]}

# ---------------- feature-set comparison: how much does lifestyle alone predict?
sets = {"Lifestyle only": LIFESTYLE, "Lifestyle + demographics": LIFESTYLE + DEMOGRAPHIC,
        "Demographics + clinical (no lifestyle)": DEMOGRAPHIC + CLINICAL, "All 21 features": FEATURES}
fs = {}
for sname, cols in sets.items():
    fs[sname] = {}
    for mname, clf in [("Logistic Regression", LogisticRegression(max_iter=2000)),
                       ("XGBoost (tuned, weighted)", MODELS["XGBoost (tuned, weighted)"])]:
        pipe = make_pipeline(prep(cols), clf.__class__(**clf.get_params())).fit(X_tr[cols], y_tr)
        s = pipe.predict_proba(X_te[cols])[:, 1]
        fs[sname][mname] = dict(roc_auc=roc_auc_score(y_te, s), pr_auc=average_precision_score(y_te, s), ci=boot_auc(s, 300))
    print(sname, {k: round(v["roc_auc"], 4) for k, v in fs[sname].items()}, flush=True)
out["feature_sets"] = fs

# ---------------- permutation importance (best model, test subsample)
best = fitted["XGBoost (tuned, weighted)"]
idx = rng.choice(len(X_te), 15000, replace=False)
pi = permutation_importance(best, X_te.iloc[idx], y_te.iloc[idx], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
out["perm_importance"] = {c: dict(mean=float(m), sd=float(s)) for c, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)}
lr = fitted["Logistic Regression"]; names_lr = NUMERICAL + [c for c in FEATURES if c not in NUMERICAL]
out["lr_coef"] = dict(zip(names_lr, lr[-1].coef_[0].round(4)))

# ---------------- 5-fold CV (training data) for stability
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
out["cv_auc"] = {}
for n in ["Logistic Regression", "XGBoost (tuned, weighted)"]:
    s = cross_val_score(make_pipeline(prep(), MODELS[n].__class__(**MODELS[n].get_params())), X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
    out["cv_auc"][n] = dict(mean=float(s.mean()), sd=float(s.std(ddof=1)))

# ---------------- sensitivity: duplicates kept
raw = load(drop_duplicates=False)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(raw[FEATURES], raw[TARGET], test_size=0.25, random_state=SEED)
out["with_duplicates"] = {"prev": float(raw[TARGET].mean())}
for n in ["Logistic Regression", "XGBoost (tuned, weighted)"]:
    p = make_pipeline(prep(), MODELS[n].__class__(**MODELS[n].get_params())).fit(Xr_tr, yr_tr)
    s = p.predict_proba(Xr_te)[:, 1]
    out["with_duplicates"][n] = dict(roc_auc=roc_auc_score(yr_te, s), pr_auc=average_precision_score(yr_te, s))
    # model trained on de-duplicated data evaluated on the full (duplicates kept) test distribution
    s2 = fitted[n].predict_proba(Xr_te)[:, 1]
    out["with_duplicates"][n + " (dedup-trained)"] = dict(roc_auc=roc_auc_score(yr_te, s2))

json.dump(out, open(os.path.join(HERE, "results_ml.json"), "w"), indent=1, default=float)

# ===================== FIGURES
show = ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost (tuned, weighted)", "KNN", "Decision Tree", "SVM (RBF, 30k subsample)"]
cols = [BLUE, GREEN, ORANGE, RED, PURPLE, GREY, "#937860"]
fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.6))
for n, c in zip(show, cols):
    fpr, tpr, _ = roc_curve(y_te, scores[n]); pr, rc, _ = precision_recall_curve(y_te, scores[n])
    lab = n.replace(" (RBF, 30k subsample)", "").replace(" (tuned, weighted)", " (tuned)")
    ax[0].plot(fpr, tpr, color=c, lw=1, label=f"{lab} ({res[n]['test']['roc_auc']:.3f})")
    ax[1].plot(rc, pr, color=c, lw=1, label=f"{lab} ({res[n]['test']['pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.5); ax[0].set_xlabel("False-positive rate"); ax[0].set_ylabel("True-positive rate (recall)")
ax[0].set_title("(a) ROC curves (AUC)"); ax[0].legend(frameon=False, fontsize=5.8, loc="lower right")
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=.5); ax[1].text(.6, y_te.mean() + .015, f"prevalence = {y_te.mean():.3f}", fontsize=6)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("(b) Precision-recall curves (AP)")
ax[1].legend(frameon=False, fontsize=5.8, loc="upper right")
fig.tight_layout(w_pad=1.3); fig.savefig(os.path.join(FIG, "m1_roc_pr.pdf")); plt.close(fig)

# feature-set AUC + permutation importance
fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.55), gridspec_kw={"width_ratios": [1, 1.1]})
sn = list(sets); yy = np.arange(len(sn))
for j, (m, c) in enumerate([("Logistic Regression", BLUE), ("XGBoost (tuned, weighted)", RED)]):
    v = [fs[s][m]["roc_auc"] for s in sn]; lo = [v[i] - fs[s][m]["ci"][0] for i, s in enumerate(sn)]; hi = [fs[s][m]["ci"][1] - v[i] for i, s in enumerate(sn)]
    ax[0].barh(yy + (j - .5) * .38, v, .38, xerr=[lo, hi], color=c, alpha=.85, label=m.replace(" (tuned, weighted)", " (tuned)"), error_kw=dict(lw=.6))
    for i, val in enumerate(v): ax[0].text(val + .004, yy[i] + (j - .5) * .38, f"{val:.3f}", va="center", fontsize=6)
ax[0].set_yticks(yy, ["Lifestyle only", "Lifestyle +\ndemographics", "Demographics +\nclinical", "All 21\nfeatures"]); ax[0].invert_yaxis()
ax[0].set_xlim(.6, .9); ax[0].set_xlabel("Test ROC-AUC (95% bootstrap CI)"); ax[0].legend(frameon=False, fontsize=6, loc="upper right")
ax[0].set_title("(a) Predictive value of feature groups")
imp = pd.Series({c: v["mean"] for c, v in out["perm_importance"].items()}).sort_values()
sd = pd.Series({c: v["sd"] for c, v in out["perm_importance"].items()})[imp.index]
colr = [GREEN if c in LIFESTYLE else (PURPLE if c in DEMOGRAPHIC else GREY) for c in imp.index]
ax[1].barh(range(len(imp)), imp.values, xerr=sd.values, color=colr, error_kw=dict(lw=.5))
ax[1].set_yticks(range(len(imp)), [LABEL[c] for c in imp.index], fontsize=6); ax[1].set_xlabel("Drop in ROC-AUC when permuted")
ax[1].set_title("(b) Permutation importance (tuned XGBoost)")
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=GREEN, label="Lifestyle"), Patch(color=PURPLE, label="Demographic"), Patch(color=GREY, label="Clinical / health")],
             frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(w_pad=1.3); fig.savefig(os.path.join(FIG, "m2_featuresets_importance.pdf")); plt.close(fig)

# calibration + threshold trade-off
fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.4))
for n, c in [("Logistic Regression", BLUE), ("XGBoost", ORANGE), ("XGBoost (tuned, weighted)", RED), ("Random Forest", GREEN)]:
    fr, mp = calibration_curve(y_te, scores[n], n_bins=10, strategy="quantile")
    ax[0].plot(mp, fr, "o-", ms=2.5, color=c, label=n.replace(" (tuned, weighted)", " (tuned, weighted)"))
ax[0].plot([0, 1], [0, 1], "k--", lw=.5); ax[0].set_xlabel("Mean predicted probability"); ax[0].set_ylabel("Observed fraction with diabetes")
ax[0].set_title("(a) Calibration (deciles)"); ax[0].legend(frameon=False, fontsize=6)
s = scores["XGBoost"]; ths = np.linspace(.02, .9, 120)
rec = [recall_score(y_te, s >= t) for t in ths]; pre = [precision_score(y_te, s >= t, zero_division=0) for t in ths]; f1v = [f1_score(y_te, s >= t) for t in ths]
ax[1].plot(ths, rec, color=RED, label="Recall"); ax[1].plot(ths, pre, color=BLUE, label="Precision"); ax[1].plot(ths, f1v, color="k", ls="--", label="F1")
ax[1].axvline(.5, color=GREY, lw=.6, ls=":"); ax[1].text(.51, .9, "default 0.5", fontsize=6, color=GREY)
tf1 = thr_res["XGBoost"]["max_F1"]["threshold"]; ax[1].axvline(tf1, color=GREEN, lw=.7, ls=":"); ax[1].text(tf1 + .01, .8, f"max-F1 ({tf1:.2f})", fontsize=6, color=GREEN)
ax[1].set_xlabel("Decision threshold"); ax[1].set_ylabel("Score"); ax[1].set_title("(b) Threshold trade-off (XGBoost)"); ax[1].legend(frameon=False, fontsize=6, loc="center right")
fig.tight_layout(w_pad=1.3); fig.savefig(os.path.join(FIG, "m3_calibration_threshold.pdf")); plt.close(fig)

print(json.dumps({k: out[k] for k in ["thresholds", "auc_ci", "feature_sets", "cv_auc", "with_duplicates", "perm_importance", "lr_coef"]}, indent=1, default=float))
for part in ["test", "train"]:
    print("\n==", part); print(pd.DataFrame({n: r[part] for n, r in res.items()}).T.round(4).to_string())
