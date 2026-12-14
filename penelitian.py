import json
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from xgboost import XGBClassifier

def read_group(path, group_name, has_nama=False):
    raw = pd.read_excel(path, header=None)
    data = raw.iloc[2:].copy().reset_index(drop=True)
    data.columns = range(data.shape[1])

    if has_nama:
        col_resp = 1
        col_pre  = list(range(2, 17))    # C-Q = Q1-Q15
        col_post = list(range(19, 27))   # T-AA = Q1-Q8
    else:
        col_resp = 0
        col_pre  = list(range(1, 16))    # B-P = Q1-Q15
        col_post = list(range(18, 26))   # S-Z = Q1-Q8

    col_att = [28, 29]                   # AC-AD = Agustus, September
    col_act = list(range(31, 36))        # AF-AJ = Kriteria 1-5

    out = pd.DataFrame()
    out['responder'] = data[col_resp].astype(str)

    pre  = data[col_pre].apply(pd.to_numeric, errors='coerce')
    pre  = pre.where((pre  >= 1) & (pre  <= 4))
    post = data[col_post].apply(pd.to_numeric, errors='coerce')
    post = post.where((post >= 1) & (post <= 4))
    att  = data[col_att].apply(pd.to_numeric, errors='coerce')
    act  = data[col_act].apply(pd.to_numeric, errors='coerce')
    act  = act.where((act  >= 1) & (act  <= 4))

    # mean(axis=1) NaN-aware: tidak bias kalau ada outlier yang difilter
    out['pre_item']   = pre.mean(axis=1)
    out['post_item']  = post.mean(axis=1)
    out['activity']   = act.sum(axis=1, min_count=1)  # skala 0-20
    out['attendance'] = att.sum(axis=1, min_count=1)  # skala 0-50
    out['gain']       = out['post_item'] - out['pre_item']
    out['group']      = group_name

    out = out.dropna(subset=['pre_item', 'post_item', 'attendance', 'activity'])
    return out

pmbg = read_group("Data penerima PMBG.xlsx",       "PMBG",     has_nama=False)
non  = read_group("Data Bukan penerima PMBG.xlsx", "Non-PMBG", has_nama=True)
df   = pd.concat([pmbg, non], ignore_index=True)

print(f"N PMBG = {len(pmbg)} | N Non-PMBG = {len(non)}")
print(f"Posttest PMBG    : mean={pmbg['post_item'].mean():.3f}  min={pmbg['post_item'].min():.3f}  max={pmbg['post_item'].max():.3f}")
print(f"Posttest Non-PMBG: mean={non['post_item'].mean():.3f}  min={non['post_item'].min():.3f}  max={non['post_item'].max():.3f}")
print(f"Activity PMBG    : mean={pmbg['activity'].mean():.3f}  max={pmbg['activity'].max():.0f} (harus ~20)")
print(f"Attendance PMBG  : mean={pmbg['attendance'].mean():.3f}  max={pmbg['attendance'].max():.0f} (harus ~50)")

# ---------- DESKRIPTIF ----------
def desc(s):
    s = s.dropna()
    return {"n": int(len(s)), "mean": round(float(s.mean()),3),
            "sd": round(float(s.std(ddof=1)),3),
            "min": round(float(s.min()),3), "max": round(float(s.max()),3)}

deskriptif = {
    "pmbg":     {k: desc(pmbg[k]) for k in ['pre_item','post_item','activity','attendance']},
    "non_pmbg": {k: desc(non[k])  for k in ['pre_item','post_item','activity','attendance']},
}

# ---------- UJI ASUMSI ----------
model = smf.ols("post_item ~ pre_item + C(group)", data=df).fit()
W, p_sw = stats.shapiro(model.resid)
L, p_lv = stats.levene(df[df['group']=='PMBG']['post_item'].dropna(),
                       df[df['group']=='Non-PMBG']['post_item'].dropna())
slopes = sm.stats.anova_lm(smf.ols("post_item ~ pre_item * C(group)", data=df).fit(), typ=2)
F_int = float(slopes.loc['pre_item:C(group)', 'F'])
p_int = float(slopes.loc['pre_item:C(group)', 'PR(>F)'])

# ---------- ANCOVA (jika asumsi terpenuhi) ----------
tbl = sm.stats.anova_lm(model, typ=2)
Fg  = float(tbl.loc['C(group)', 'F'])
pg  = float(tbl.loc['C(group)', 'PR(>F)'])
dfn = int(tbl.loc['C(group)', 'df'])
dfd = int(tbl.loc['Residual', 'df'])
ssg = float(tbl.loc['C(group)', 'sum_sq'])
ssr = float(tbl.loc['Residual', 'sum_sq'])
eta = ssg / (ssg + ssr)

# ---------- MODEL INTERAKSI (alternatif valid jika slopes gagal) ----------
model_int = smf.ols("post_item ~ pre_item * C(group)", data=df).fit()
tbl_int   = sm.stats.anova_lm(model_int, typ=2)
interaksi = {
    "F": round(float(tbl_int.loc['pre_item:C(group)','F']), 4),
    "p": float(tbl_int.loc['pre_item:C(group)','PR(>F)']),
    "eta_sq": round(float(tbl_int.loc['pre_item:C(group)','sum_sq'] /
                       tbl_int['sum_sq'].sum()), 4),
    "interpretasi": "Interaksi signifikan: efek PMBG bergantung pada level pretest (perlu simple slopes)"
}

# ---------- PAIRED T-TEST ----------
pm = pmbg.dropna(subset=['pre_item','post_item'])
t_p, p_p = stats.ttest_rel(pm['pre_item'], pm['post_item'])
d  = pm['post_item'] - pm['pre_item']
dz = float(d.mean() / d.std(ddof=1))

# ---------- INDEPENDENT T-TEST ----------
t_i, p_i = stats.ttest_ind(pmbg['post_item'].dropna(), non['post_item'].dropna(), equal_var=False)

# ---------- MACHINE LEARNING ----------
def ml(group_df):
    d = group_df.dropna(subset=['pre_item','activity','attendance','gain']).copy()
    med = d['gain'].median()
    d['label'] = (d['gain'] >= med).astype(int)
    X = d[['pre_item','activity','attendance']].values
    y = d['label'].values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    res = []
    for name, mdl in [
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=5,
                                                  random_state=42, class_weight='balanced')),
        ("XGBoost",       XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                        subsample=0.8, colsample_bytree=0.8,
                                        eval_metric='logloss', random_state=42))
    ]:
        pred = cross_val_predict(mdl, X, y, cv=cv)
        acc = accuracy_score(y, pred)
        _,_,f1,_ = precision_recall_fscore_support(y, pred, average='weighted', zero_division=0)
        res.append({"model": name, "accuracy": round(float(acc),4),
                    "f1_weighted": round(float(f1),4),
                    "n": int(len(y)), "median_gain": round(float(med),4)})
    return res

result = {
    "n": {"pmbg": len(pmbg), "non_pmbg": len(non)},
    "deskriptif": deskriptif,
    "uji_asumsi": {
        "normalitas_shapiro":   {"W": round(float(W),4), "p": float(p_sw),
                                 "status": "Terpenuhi" if p_sw > 0.05 else "Tidak terpenuhi"},
        "homogenitas_levene":   {"F": round(float(L),4), "p": float(p_lv),
                                 "status": "Terpenuhi" if p_lv > 0.05 else "Tidak terpenuhi"},
        "homogeneity_slopes":   {"F": round(F_int,4), "p": p_int,
                                 "status": "Terpenuhi" if p_int > 0.05 else "Tidak terpenuhi"}
    },
    "ancova": {"F": round(Fg,4), "df_num": dfn, "df_den": dfd,
               "p_value": pg, "partial_eta_squared": round(eta,4),
               "sig": "p < 0,001" if pg < 0.001 else ("p < 0,05" if pg < 0.05 else "tidak signifikan"),
               "valid": p_int > 0.05},
    "interaksi": interaksi,
    "paired_t_pmbg": {"t": round(float(t_p),4), "p": float(p_p), "cohen_dz": round(dz,4)},
    "independent_t_posttest": {"t": round(float(t_i),4), "p": float(p_i),
                                "mean_pmbg": round(float(pmbg['post_item'].mean()),3),
                                "mean_non":  round(float(non['post_item'].mean()),3)},
    "ml_pmbg": ml(pmbg)
}
print(json.dumps(result, ensure_ascii=False, indent=2))