from pathlib import Path
import pandas as pd, numpy as np
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
import matplotlib.pyplot as plt

df = pd.read_csv(Path(__file__).parents[1]/"data/raw/ehr_patient_level.csv")

# Logistic regression: hospitalization within follow-up
X = sm.add_constant(df[["treatA","age","diabetes","ckd","copd"]].astype(float))
y = df["event"].astype(int)
m = sm.Logit(y, X).fit(disp=False, maxiter=200)
tab = m.summary2().tables[1].reset_index().rename(columns={"index":"term"})
tab["OR"] = np.exp(tab["Coef."])
tab.to_csv(Path(__file__).parents[1]/"outputs/tables/logit_summary.csv", index=False)

# Cox PH using PHReg
Xcox = df[["treatA","age","diabetes","ckd","copd"]].astype(float)
ph = PHReg(endog=df["tte_days"].astype(float), exog=Xcox, status=df["event"].astype(int))
res = ph.fit(disp=False)
cox = res.summary().tables[1].reset_index().rename(columns={"index":"term"})
cox.to_csv(Path(__file__).parents[1]/"outputs/tables/cox_summary.csv", index=False)

# Simple KM curve by treatA (manual)
def km(time, event):
    dd = pd.DataFrame({"t":time,"e":event}).sort_values("t")
    surv = 1.0
    n = len(dd)
    T=[0.0]; S=[1.0]
    for t in np.sort(dd.t.unique()):
        d = ((dd.t==t)&(dd.e==1)).sum()
        c = ((dd.t==t)&(dd.e==0)).sum()
        if n>0 and d>0:
            surv *= (1 - d/n)
            T.append(float(t)); S.append(float(surv))
        n -= (d+c)
        if n<=0: break
    return np.array(T), np.array(S)

fig = plt.figure()
for g, label in [(0,"No treatment"),(1,"Treatment A")]:
    msk = df.treatA==g
    t,s = km(df.loc[msk,"tte_days"].values, df.loc[msk,"event"].values)
    plt.step(t,s,where="post",label=label)
plt.xlabel("Days"); plt.ylabel("Survival (no hospitalization)")
plt.title("KM curve by treatment")
plt.legend()
fig.savefig(Path(__file__).parents[1]/"outputs/figures/km_curve.png", dpi=200, bbox_inches="tight")
plt.close(fig)

(Path(__file__).parents[1]/"report/summary.md").write_text(
    f"# Summary\n\nN={len(df):,}\n\nEvent rate={df.event.mean():.3f}\n"
)
print("✅ outputs written")
