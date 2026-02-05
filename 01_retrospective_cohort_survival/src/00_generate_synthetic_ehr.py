import json
from pathlib import Path
import numpy as np, pandas as pd

cfg = json.loads((Path(__file__).parents[1]/"config.json").read_text())
np.random.seed(cfg["seed"])
n = cfg["n_patients"]
follow = cfg["followup_days"]

age = np.clip(np.random.normal(55, 16, n), 18, 90).astype(int)
sex = np.random.choice(["F","M"], n, p=[0.52,0.48])
diabetes = (np.random.rand(n) < (0.12 + 0.22*(age>60))).astype(int)
ckd = (np.random.rand(n) < (0.04 + 0.12*(age>65) + 0.10*diabetes)).astype(int)
copd = (np.random.rand(n) < (0.03 + 0.10*(age>65))).astype(int)

# exposure (confounded)
logit_A = -0.6 + 0.5*diabetes + 0.6*ckd + 0.15*(sex=="M")
pA = 1/(1+np.exp(-logit_A))
treatA = (np.random.rand(n) < pA).astype(int)

drug = np.where(treatA==1, "Treatment_A", "None")

# outcome (treatment protective)
logit_y = -3.0 + 0.04*(age-50) + 0.6*ckd + 0.3*diabetes + 0.25*copd - 0.18*treatA
pY = 1/(1+np.exp(-logit_y))
event = (np.random.rand(n) < pY).astype(int)
tte = np.where(event==1, np.random.exponential(scale=200, size=n), follow).clip(1, follow).astype(int)

df = pd.DataFrame({
    "patient_id": range(1,n+1),
    "age": age, "sex": sex,
    "diabetes": diabetes, "ckd": ckd, "copd": copd,
    "treatA": treatA, "drug": drug,
    "event": event, "tte_days": tte
})
out = Path(__file__).parents[1]/"data/raw"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out/"ehr_patient_level.csv", index=False)
print("✅ wrote data/raw/ehr_patient_level.csv")
