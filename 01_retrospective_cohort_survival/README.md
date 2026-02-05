# Project 1 — Retrospective Cohort + Survival Analysis (EHR)

Design a retrospective cohort on patient-level EHR-style data and estimate treatment association with hospitalization using logistic regression and Cox PH. Includes KM curve.

## How to run
```bash
pip install -r requirements.txt
python src/00_generate_synthetic_ehr.py
python src/01_analysis_survival_and_logit.py
```

## Outputs
- `outputs/tables/`
- `outputs/figures/`
- `report/`
