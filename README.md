# Causal Inference in Healthcare

A Streamlit app that estimates treatment effects on the IHDP dataset, separating causation from correlation in observational data. If the dataset is absent, it falls back to a built-in synthetic generator, so the repo runs standalone.

## Methods
- Propensity Score Matching (caliper)
- Inverse Probability Weighting
- Doubly Robust estimation
- T-learner ITE / CATE
- Difference-in-Differences (with placebo test)
- Bootstrap CIs and E-value sensitivity

## Pages
Input & Results · Dataset Overview · Model Diagnostics · Treatment Effect Analysis · Difference-in-Differences

## Run
```bash
pip install -r requirements.txt
streamlit run dashboard.py
```