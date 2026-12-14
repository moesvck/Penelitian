import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats


def read_group_fixed(path, group_name, is_pmbg=True):
    raw = pd.read_excel(path, header=None)
    data = raw.iloc[2:].copy()  # Mulai dari baris ke-3 (indeks 2)
    data.columns = range(len(data.columns))

    if is_pmbg:
        # Pre-Test Q1-Q15: indeks 1..15 (kolom B..P)
        # Post-Test Q1-Q8: indeks 18..25 (kolom S..Z)
        # Kehadiran: Agustus (28), September (29)
        # Aktivitas Kriteria 1-5: indeks 31..35 (kolom AF..AJ)
        pre_q = list(range(1, 16))
        post_q = list(range(18, 26))
        att_cols = [28, 29]
        act_cols = list(range(31, 36))
    else:
        # Non-PMBG punya kolom 'nama' di indeks 0, 'Responder' di indeks 1
        # Pre-Test Q1-Q15: indeks 2..16 (kolom C..Q)
        # Post-Test Q1-Q8: indeks 19..26 (kolom T..AA)
        # Kehadiran: Agustus (28), September (29)
        # Aktivitas Kriteria 1-5: indeks 31..35 (kolom AF..AJ)
        pre_q = list(range(2, 17))
        post_q = list(range(19, 27))
        att_cols = [28, 29]
        act_cols = list(range(31, 36))

    out = pd.DataFrame(index=data.index)
    out["pre_total"] = data[pre_q].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out["post_total"] = data[post_q].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out["attendance"] = data[att_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out["activity"] = data[act_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)

    out["pre_item"] = out["pre_total"] / 15.0
    out["post_item"] = out["post_total"] / 8.0
    out["gain"] = out["post_item"] - out["pre_item"]
    out["group"] = group_name

    return out.dropna(subset=["pre_total", "post_total", "attendance", "activity"])


# Gabungkan data
pmbg = read_group_fixed("Data penerima PMBG.xlsx", "PMBG", is_pmbg=True)
non = read_group_fixed("Data Bukan penerima PMBG.xlsx", "Non-PMBG", is_pmbg=False)
df = pd.concat([pmbg, non], ignore_index=True)

print(f"N PMBG = {len(pmbg)} | N Non-PMBG = {len(non)}")
print(f"Rata-rata Posttest PMBG: {pmbg['post_item'].mean():.4f}")
print(f"Rata-rata Posttest Non-PMBG: {non['post_item'].mean():.4f}")

# 1. Normalitas Residual (Shapiro-Wilk)
model_ancova = smf.ols("post_item ~ pre_item + C(group)", data=df).fit()
residuals = model_ancova.resid
shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(f"\nShapiro-Wilk: W = {shapiro_stat:.4f}, p = {shapiro_p:.4f}")

# 2. Homogenitas Varians (Levene's Test)
levene_stat, levene_p = stats.levene(
    df[df["group"] == "PMBG"]["post_item"],
    df[df["group"] == "Non-PMBG"]["post_item"],
)
print(f"Levene: F = {levene_stat:.4f}, p = {levene_p:.4f}")

# 3. Linearitas (Korelasi Pearson per kelompok)
corr_pmbg, p_pmbg = stats.pearsonr(
    df[df["group"] == "PMBG"]["pre_item"],
    df[df["group"] == "PMBG"]["post_item"],
)
corr_non, p_non = stats.pearsonr(
    df[df["group"] == "Non-PMBG"]["pre_item"],
    df[df["group"] == "Non-PMBG"]["post_item"],
)
print(f"Linearitas PMBG: r = {corr_pmbg:.4f}, p = {p_pmbg:.4f}")
print(f"Linearitas Non-PMBG: r = {corr_non:.4f}, p = {p_non:.4f}")

# 4. Homogeneity of Regression Slopes (Uji Interaksi)
model_slopes = smf.ols("post_item ~ pre_item * C(group)", data=df).fit()
anova_slopes = sm.stats.anova_lm(model_slopes, typ=2)
print("\nInteraksi pre_item:C(group):")
print(anova_slopes.loc["pre_item:C(group)", ["F", "PR(>F)"]])