import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, LinearRegression
from scipy import stats

st.set_page_config(page_title="Causal Inference Analysis", layout="wide")

# Data Loading
@st.cache_data
def load_data():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "Dataset", "balanced_ihdata.csv")
    try:
        data = pd.read_csv(path)
        data = data.loc[:, ~data.columns.str.contains("^Unnamed")]
        data["treatment"] = data["treatment"].astype(float)
        return data
    except FileNotFoundError:
        st.warning("balanced_ihdata.csv not found. Using synthetic data.")
        return create_synthetic_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return create_synthetic_data()


def create_synthetic_data(n=500, random_seed=42):
    np.random.seed(random_seed)
    data = pd.DataFrame({
        "treatment": np.concatenate([np.ones(n // 2), np.zeros(n // 2)]),
        "income": np.random.normal(50000, 10000, n),
        "birth_weight": np.random.normal(3000, 500, n),
        "parent_edu": np.random.randint(8, 18, n),
        "health_index": np.random.normal(70, 15, n),
        "housing_quality": np.random.normal(6, 2, n),
        "neighborhood_safety": np.random.normal(7, 2, n),
    })
    beta = np.array([0.5, 0.3, 0.8, 0.4, 0.6, 0.2])
    confounders = ["income", "birth_weight", "parent_edu", "health_index", "housing_quality", "neighborhood_safety"]
    X = data[confounders].values
    data["mu0"] = X.dot(beta) + np.random.normal(0, 1, n)
    data["mu1"] = data["mu0"] + 5 + 0.1 * data["income"] / 10000 + 0.2 * data["parent_edu"]
    data["outcome_factual"] = np.where(data["treatment"] == 1, data["mu1"], data["mu0"])
    data["outcome_counterfactual"] = np.where(data["treatment"] == 1, data["mu0"], data["mu1"])
    for i in range(11, 26):
        data[f"x{i}"] = np.random.normal(0, 1, n)
    return data


if "data" not in st.session_state or st.sidebar.button("Reset Data"):
    st.session_state.data = load_data()
    st.session_state.models_fitted = False

data = st.session_state.data
confounders = ["income", "birth_weight", "parent_edu", "health_index", "housing_quality", "neighborhood_safety"]

if "scaler" not in st.session_state:
    st.session_state.scaler = StandardScaler().fit(data[confounders])

#  Model Training

@st.cache_data(show_spinner=True)
def train_model(data, treatment_group, confounders):
    subset = data[data["treatment"] == treatment_group]
    X = subset[confounders]
    y = subset["outcome_factual"]
    X_scaled = StandardScaler().fit_transform(X)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    return model, r2_score(y, y_pred), mean_squared_error(y, y_pred)


def predict_outcome(model, input_data):
    try:
        scaled = st.session_state.scaler.transform(input_data)
        return model.predict(scaled)[0]
    except (NotFittedError, Exception) as e:
        st.error(f"Prediction error: {e}")
        return None


#  Causal Estimators ─

@st.cache_data
def calculate_ate(data):
    return data["mu1"].mean() - data["mu0"].mean()


def _fit_propensity(data, confounders):
    model = LogisticRegression(max_iter=1000)
    model.fit(data[confounders], data["treatment"])
    ps = model.predict_proba(data[confounders])[:, 1]
    return np.clip(ps, 1e-6, 1 - 1e-6), model


def propensity_score_matching(data, confounders, caliper=0.05):
    ps, ps_model = _fit_propensity(data, confounders)
    data = data.copy()
    data["_ps"] = ps

    treated = data[data["treatment"] == 1].reset_index(drop=True)
    control = data[data["treatment"] == 0].reset_index(drop=True)
    treated_ps = treated["_ps"].values
    control_ps = control["_ps"].values

    matched_ites = []
    matched_outcomes = []

    for i, tp in enumerate(treated_ps):
        distances = np.abs(control_ps - tp)
        idx = distances.argmin()
        if caliper is None or distances[idx] <= caliper:
            t_out = treated.loc[i, "outcome_factual"]
            c_out = control.loc[idx, "outcome_factual"]
            matched_ites.append(t_out - c_out)
            matched_outcomes.append((t_out, c_out))

    return {
        "matched_ate": np.mean(matched_ites),
        "matched_ites": matched_ites,
        "matched_outcomes": matched_outcomes,
        "n_matched": len(matched_ites),
        "ps": ps,
        "ps_model_coef": ps_model.coef_[0],
    }


def ipw_estimation(data, confounders):
    ps, _ = _fit_propensity(data, confounders)
    t = data["treatment"].values
    y = data["outcome_factual"].values
    weights = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    ate = np.mean(weights * t * y) / np.mean(weights * t) - \
          np.mean(weights * (1 - t) * y) / np.mean(weights * (1 - t))
    return {"ipw_ate": ate, "ps": ps}


def doubly_robust_estimation(data, confounders):
    ps, _ = _fit_propensity(data, confounders)

    om1 = LinearRegression().fit(
        data[data["treatment"] == 1][confounders],
        data[data["treatment"] == 1]["outcome_factual"],
    )
    om0 = LinearRegression().fit(
        data[data["treatment"] == 0][confounders],
        data[data["treatment"] == 0]["outcome_factual"],
    )

    X = data[confounders].values
    t = data["treatment"].values
    y = data["outcome_factual"].values
    mu1 = om1.predict(X)
    mu0 = om0.predict(X)

    dr = (t * (y - mu1) / ps - (1 - t) * (y - mu0) / (1 - ps) + mu1 - mu0)
    return {"doubly_robust_ate": np.mean(dr), "dr_estimates": dr.tolist()}


def bootstrap_ci(data, confounders, estimator_fn, key, n_boot=300, alpha=0.05):
    estimates = []
    n = len(data)
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        sample = data.iloc[rng.integers(0, n, n)].reset_index(drop=True)
        try:
            estimates.append(estimator_fn(sample, confounders)[key])
        except Exception:
            continue
    arr = np.array(estimates)
    return float(np.percentile(arr, 100 * alpha / 2)), float(np.percentile(arr, 100 * (1 - alpha / 2)))


#  Diagnostics─

def check_covariate_balance(data, confounders):
    rows = []
    for var in confounders:
        t = data[data["treatment"] == 1][var]
        c = data[data["treatment"] == 0][var]
        pooled_std = np.sqrt((t.var() + c.var()) / 2)
        smd = (t.mean() - c.mean()) / pooled_std if pooled_std > 0 else 0
        _, pval = stats.ttest_ind(t, c)
        rows.append({
            "Variable": var,
            "Treated Mean": round(t.mean(), 3),
            "Control Mean": round(c.mean(), 3),
            "Std Mean Diff": round(smd, 3),
            "p-value": round(pval, 4),
            "Balanced (|SMD|<0.1)": abs(smd) < 0.1,
        })
    return pd.DataFrame(rows)


#  Difference-in-Differences ─

@st.cache_data
def create_panel_data(data, random_seed=42):
    rng = np.random.default_rng(random_seed)
    noise_sd = data["outcome_factual"].std() * 0.15

    pre = data.copy()
    pre["post"] = 0
    pre["outcome"] = data["mu0"] + rng.normal(0, noise_sd, len(data))

    post = data.copy()
    post["post"] = 1
    post["outcome"] = data["outcome_factual"]

    panel = pd.concat([pre, post], ignore_index=True)
    panel["unit_id"] = list(range(len(data))) * 2
    return panel


def difference_in_differences(panel, confounders):
    panel = panel.copy()
    panel["treat_post"] = panel["treatment"] * panel["post"]

    # OLS DiD
    X = panel[["treatment", "post", "treat_post"]].copy()
    X.insert(0, "const", 1.0)
    y = panel["outcome"]
    beta, res, _, _ = np.linalg.lstsq(X.values, y.values, rcond=None)
    n, k = len(y), X.shape[1]
    sigma2 = res[0] / (n - k) if len(res) > 0 else np.var(y.values - X.values @ beta)
    cov = sigma2 * np.linalg.inv(X.values.T @ X.values)
    se = np.sqrt(np.diag(cov))

    did_ate = beta[3]
    did_se = se[3]
    t_stat = did_ate / did_se
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - k))
    ci_lo = did_ate - 1.96 * did_se
    ci_hi = did_ate + 1.96 * did_se

    # Parallel trends data: mean outcome per group per period
    trends = (
        panel.groupby(["post", "treatment"])["outcome"]
        .mean()
        .reset_index()
        .rename(columns={"outcome": "mean_outcome", "post": "period", "treatment": "group"})
    )

    # Placebo test: split pre-period in half, treat second half as "post"
    pre = panel[panel["post"] == 0].copy().reset_index(drop=True)
    pre["placebo_post"] = (pre.index >= len(pre) // 2).astype(float)
    pre["placebo_treat_post"] = pre["treatment"] * pre["placebo_post"]
    Xp = pre[["treatment", "placebo_post", "placebo_treat_post"]].copy()
    Xp.insert(0, "const", 1.0)
    yp = pre["outcome"]
    beta_p, _, _, _ = np.linalg.lstsq(Xp.values, yp.values, rcond=None)
    placebo_did = beta_p[3]

    return {
        "did_ate": did_ate,
        "did_se": did_se,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "t_stat": t_stat,
        "p_val": p_val,
        "coefs": {"const": beta[0], "treatment": beta[1], "post": beta[2], "treat×post (DiD)": beta[3]},
        "se_coefs": {"const": se[0], "treatment": se[1], "post": se[2], "treat×post (DiD)": se[3]},
        "trends": trends,
        "placebo_did": placebo_did,
    }


def evalue(ate, se):
    if se <= 0:
        return None
    rr = abs(ate / se)
    if rr <= 1:
        return None
    return round(rr + np.sqrt(rr ** 2 - rr), 3)


#  Session State / Model Init 

page = st.sidebar.radio(
    "Navigate",
    ["Input & Results", "Dataset Overview", "Model Diagnostics", "Treatment Effect Analysis", "Difference-in-Differences"],
)
n_treated = int((data["treatment"] == 1).sum())
n_control = int((data["treatment"] == 0).sum())
st.sidebar.write(f"Dataset: {len(data)} samples")
st.sidebar.write(f"- Treated: {n_treated}  |  Control: {n_control}")

try:
    if not st.session_state.get("models_fitted", False):
        with st.spinner("Training outcome models..."):
            st.session_state.treated_model, st.session_state.treated_r2, st.session_state.treated_mse = train_model(data, 1, confounders)
            st.session_state.control_model, st.session_state.control_r2, st.session_state.control_mse = train_model(data, 0, confounders)
            st.session_state.models_fitted = True
except Exception as e:
    st.error(f"Model training failed: {e}")
    st.session_state.models_fitted = False

#  Page: Input & Results ─

if page == "Input & Results":
    st.title("Causal Inference Analysis")

    col1, col2 = st.columns(2)
    with col1:
        income = st.slider("Income", float(data["income"].min()), float(data["income"].max()), float(data["income"].median()))
        birth_weight = st.slider("Birth Weight", float(data["birth_weight"].min()), float(data["birth_weight"].max()), float(data["birth_weight"].median()))
        parent_edu = st.slider("Parent Education", int(data["parent_edu"].min()), int(data["parent_edu"].max()), int(data["parent_edu"].median()))
    with col2:
        health_index = st.slider("Health Index", float(data["health_index"].min()), float(data["health_index"].max()), float(data["health_index"].median()))
        housing_quality = st.slider("Housing Quality", float(data["housing_quality"].min()), float(data["housing_quality"].max()), float(data["housing_quality"].median()))
        neighborhood_safety = st.slider("Neighborhood Safety", float(data["neighborhood_safety"].min()), float(data["neighborhood_safety"].max()), float(data["neighborhood_safety"].median()))

    treatment = st.radio("Treatment Applied?", ["Yes", "No"])
    treatment_value = 1 if treatment == "Yes" else 0

    if st.session_state.models_fitted:
        input_data = pd.DataFrame({
            "income": [income], "birth_weight": [birth_weight], "parent_edu": [parent_edu],
            "health_index": [health_index], "housing_quality": [housing_quality],
            "neighborhood_safety": [neighborhood_safety],
        })

        treated_outcome = predict_outcome(st.session_state.treated_model, input_data)
        control_outcome = predict_outcome(st.session_state.control_model, input_data)

        if treated_outcome is not None and control_outcome is not None:
            ite = treated_outcome - control_outcome
            factual = treated_outcome if treatment_value else control_outcome
            counterfactual = control_outcome if treatment_value else treated_outcome

            with st.spinner("Running causal estimators..."):
                psm = propensity_score_matching(data, confounders)
                ipw = ipw_estimation(data, confounders)
                dre = doubly_robust_estimation(data, confounders)
                panel = create_panel_data(data)
                did = difference_in_differences(panel, confounders)

            st.subheader("Individual Estimates")
            c1, c2, c3 = st.columns(3)
            c1.metric("Factual Outcome", f"{factual:.3f}")
            c2.metric("Counterfactual Outcome", f"{counterfactual:.3f}")
            c3.metric("Individual Treatment Effect", f"{ite:.3f}")

            st.subheader("Population ATE Estimates")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Oracle ATE (mu1-mu0)", f"{calculate_ate(data):.3f}")
            c2.metric("PSM ATE", f"{psm['matched_ate']:.3f}", help=f"Matched {psm['n_matched']} of {n_treated} treated units (caliper=0.05)")
            c3.metric("IPW ATE", f"{ipw['ipw_ate']:.3f}")
            c4.metric("Doubly Robust ATE", f"{dre['doubly_robust_ate']:.3f}")
            c5.metric("DiD ATE", f"{did['did_ate']:.3f}", help=f"p={did['p_val']:.4f}, 95% CI [{did['ci_lo']:.3f}, {did['ci_hi']:.3f}]")

            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(7, 4))
                sns.barplot(x=["Control", "Treated"], y=[control_outcome, treated_outcome], ax=ax, palette=["#4C72B0", "#DD8452"])
                ax.set_ylabel("Predicted Outcome")
                ax.set_title("Predicted Outcomes for Input Profile")
                st.pyplot(fig)

            with col2:
                mo = np.array(psm["matched_outcomes"])
                fig, ax = plt.subplots(figsize=(7, 4))
                sns.histplot(mo[:, 0], label="Treated", kde=True, ax=ax, color="#DD8452", alpha=0.6)
                sns.histplot(mo[:, 1], label="Control", kde=True, ax=ax, color="#4C72B0", alpha=0.6)
                ax.set_title("PSM Matched Outcomes Distribution")
                ax.legend()
                st.pyplot(fig)

            with st.expander("Bootstrap 95% Confidence Intervals (300 resamples)"):
                with st.spinner("Bootstrapping..."):
                    psm_lo, psm_hi = bootstrap_ci(data, confounders, propensity_score_matching, "matched_ate")
                    ipw_lo, ipw_hi = bootstrap_ci(data, confounders, ipw_estimation, "ipw_ate")
                    dre_lo, dre_hi = bootstrap_ci(data, confounders, doubly_robust_estimation, "doubly_robust_ate")
                ci_df = pd.DataFrame({
                    "Estimator": ["PSM", "IPW", "Doubly Robust", "DiD"],
                    "ATE": [psm["matched_ate"], ipw["ipw_ate"], dre["doubly_robust_ate"], did["did_ate"]],
                    "CI Lower": [psm_lo, ipw_lo, dre_lo, did["ci_lo"]],
                    "CI Upper": [psm_hi, ipw_hi, dre_hi, did["ci_hi"]],
                }).round(4)
                st.dataframe(ci_df, use_container_width=True)

                fig, ax = plt.subplots(figsize=(7, 3))
                for i, row in ci_df.iterrows():
                    ax.errorbar(row["ATE"], i, xerr=[[row["ATE"] - row["CI Lower"]], [row["CI Upper"] - row["ATE"]]], fmt="o", capsize=5, linewidth=2)
                ax.set_yticks(range(len(ci_df)))
                ax.set_yticklabels(ci_df["Estimator"])
                ax.axvline(0, color="gray", linestyle="--", linewidth=1)
                ax.set_xlabel("ATE")
                ax.set_title("ATE Estimates with 95% Bootstrap CI")
                st.pyplot(fig)

                dr_se = np.std(dre["dr_estimates"]) / np.sqrt(len(dre["dr_estimates"]))
                ev = evalue(dre["doubly_robust_ate"], dr_se)
                if ev:
                    st.info(f"E-value (Doubly Robust ATE): **{ev}** — An unmeasured confounder would need a risk-ratio association of at least {ev} with both treatment and outcome to explain away the observed effect.")

#  Page: Dataset Overview 

elif page == "Dataset Overview":
    st.title("Dataset Overview")
    st.dataframe(data.head(10), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Treatment Distribution")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.barplot(x=["Control", "Treated"], y=[n_control, n_treated], ax=ax, palette=["#4C72B0", "#DD8452"])
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with col2:
        st.subheader("Outcome Distribution")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.histplot(data=data, x="outcome_factual", hue="treatment", kde=True, ax=ax, palette={0: "#4C72B0", 1: "#DD8452"})
        ax.set_title("Outcome by Treatment Group")
        st.pyplot(fig)

    st.subheader("Covariate Balance (Pre-Matching)")
    balance_df = check_covariate_balance(data, confounders)
    st.dataframe(balance_df, use_container_width=True)

    # Love plot
    st.subheader("Love Plot — Standardized Mean Differences")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#2ca02c" if abs(v) < 0.1 else "#d62728" for v in balance_df["Std Mean Diff"]]
    ax.barh(balance_df["Variable"], balance_df["Std Mean Diff"], color=colors)
    ax.axvline(0.1, color="gray", linestyle="--", linewidth=1)
    ax.axvline(-0.1, color="gray", linestyle="--", linewidth=1)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Standardized Mean Difference")
    ax.set_title("Covariate Balance (green = |SMD| < 0.1)")
    st.pyplot(fig)

    st.subheader("Confounder Distributions by Treatment Group")
    cols = st.columns(2)
    for i, confounder in enumerate(confounders):
        with cols[i % 2]:
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.histplot(data=data, x=confounder, hue="treatment", common_norm=False,
                         element="step", palette={0: "#4C72B0", 1: "#DD8452"}, ax=ax)
            ax.set_title(confounder)
            st.pyplot(fig)

#  Page: Model Diagnostics ─

elif page == "Model Diagnostics":
    st.title("Model Diagnostics")

    if st.session_state.models_fitted:
        col1, col2 = st.columns(2)

        for col, label, model, r2, mse in [
            (col1, "Treated (T=1)", st.session_state.treated_model, st.session_state.treated_r2, st.session_state.treated_mse),
            (col2, "Control (T=0)", st.session_state.control_model, st.session_state.control_r2, st.session_state.control_mse),
        ]:
            with col:
                st.subheader(f"{label} Outcome Model")
                st.metric("R²", f"{r2:.4f}")
                st.metric("MSE", f"{mse:.4f}")
                if hasattr(model, "feature_importances_"):
                    imp_df = pd.DataFrame({"Feature": confounders, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.barplot(x="Importance", y="Feature", data=imp_df, ax=ax)
                    ax.set_title(f"Feature Importance — {label}")
                    st.pyplot(fig)

        st.subheader("Propensity Score Distribution (Common Support)")
        ps, _ = _fit_propensity(data, confounders)
        fig, ax = plt.subplots(figsize=(8, 4))
        treated_ps = ps[data["treatment"].values == 1]
        control_ps = ps[data["treatment"].values == 0]
        ax.hist(treated_ps, bins=40, alpha=0.6, label="Treated", color="#DD8452", density=True)
        ax.hist(control_ps, bins=40, alpha=0.6, label="Control", color="#4C72B0", density=True)
        ax.set_xlabel("Propensity Score")
        ax.set_title("Propensity Score Overlap (Common Support)")
        ax.legend()
        st.pyplot(fig)

        overlap_min = max(treated_ps.min(), control_ps.min())
        overlap_max = min(treated_ps.max(), control_ps.max())
        n_offsupp = ((ps < overlap_min) | (ps > overlap_max)).sum()
        st.info(f"Common support region: [{overlap_min:.3f}, {overlap_max:.3f}]. Units outside: {n_offsupp} ({100*n_offsupp/len(data):.1f}%)")
    else:
        st.warning("Models not fitted yet.")

#  Page: Treatment Effect Analysis 

elif page == "Treatment Effect Analysis":
    st.title("Treatment Effect Analysis")

    if not st.session_state.models_fitted:
        st.warning("Models not fitted yet.")
        st.stop()

    # ITE for every unit using T-learner (separate outcome models)
    scaler = st.session_state.scaler
    X_all = scaler.transform(data[confounders])
    ite_all = st.session_state.treated_model.predict(X_all) - st.session_state.control_model.predict(X_all)

    data_plot = data.copy()
    data_plot["ITE"] = ite_all

    st.subheader("ITE Distribution (T-Learner)")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(ite_all, bins=50, kde=True, ax=ax, color="#5A9BD5")
    ax.axvline(ite_all.mean(), color="red", linestyle="--", label=f"Mean ITE = {ite_all.mean():.3f}")
    ax.set_xlabel("Individual Treatment Effect")
    ax.set_title("Distribution of Estimated ITEs")
    ax.legend()
    st.pyplot(fig)

    col1, col2, col3 = st.columns(3)
    col1.metric("Mean ITE (CATE)", f"{ite_all.mean():.3f}")
    col2.metric("Std Dev ITE", f"{ite_all.std():.3f}")
    col3.metric("% Positive ITE", f"{(ite_all > 0).mean() * 100:.1f}%")

    st.subheader("Heterogeneous Treatment Effects by Subgroup")

    subgroup_var = st.selectbox("Subgroup variable", confounders)
    n_bins = st.slider("Number of bins", 2, 6, 4)

    data_plot["subgroup"] = pd.qcut(data_plot[subgroup_var], q=n_bins, duplicates="drop")
    cate_by_group = data_plot.groupby("subgroup", observed=True)["ITE"].agg(["mean", "std", "count"]).reset_index()
    cate_by_group.columns = ["Subgroup", "CATE", "Std", "N"]
    cate_by_group["SE"] = cate_by_group["Std"] / np.sqrt(cate_by_group["N"])

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(cate_by_group)), cate_by_group["CATE"],
           yerr=1.96 * cate_by_group["SE"], capsize=5,
           color="#5A9BD5", alpha=0.8, ecolor="black")
    ax.set_xticks(range(len(cate_by_group)))
    ax.set_xticklabels([str(s) for s in cate_by_group["Subgroup"]], rotation=30, ha="right")
    ax.set_ylabel("CATE")
    ax.set_title(f"CATE by {subgroup_var} quartile (±1.96 SE)")
    ax.axhline(ite_all.mean(), color="red", linestyle="--", linewidth=1, label="Overall mean ITE")
    ax.legend()
    st.pyplot(fig)

    st.dataframe(cate_by_group.round(4), use_container_width=True)

    st.subheader("ITE vs Confounder Scatter")
    scatter_var = st.selectbox("X-axis variable", confounders, key="scatter_var")
    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(data_plot[scatter_var], data_plot["ITE"], c=data_plot["treatment"],
                    cmap="coolwarm", alpha=0.4, s=15)
    plt.colorbar(sc, ax=ax, label="Treatment")
    ax.set_xlabel(scatter_var)
    ax.set_ylabel("ITE")
    ax.set_title(f"ITE vs {scatter_var}")
    # Lowess trend
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        trend = lowess(data_plot["ITE"], data_plot[scatter_var], frac=0.3)
        ax.plot(trend[:, 0], trend[:, 1], color="black", linewidth=2, label="LOWESS trend")
        ax.legend()
    except ImportError:
        pass
    st.pyplot(fig)

#  Page: Difference-in-Differences 

elif page == "Difference-in-Differences":
    st.title("Difference-in-Differences")
    st.caption("Quasi-experimental design — controls for time-invariant confounders and common time trends.")

    with st.spinner("Building panel and running DiD..."):
        panel = create_panel_data(data)
        did = difference_in_differences(panel, confounders)

    #  Key Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DiD ATE (β₃)", f"{did['did_ate']:.3f}")
    c2.metric("Std Error", f"{did['did_se']:.3f}")
    c3.metric("95% CI", f"[{did['ci_lo']:.3f}, {did['ci_hi']:.3f}]")
    c4.metric("p-value", f"{did['p_val']:.4f}")

    #  Regression Table
    st.subheader("OLS Regression Table")
    st.caption("outcome = β₀ + β₁·treatment + β₂·post + β₃·(treatment×post) + ε")
    reg_df = pd.DataFrame({
        "Coefficient": did["coefs"],
        "Std Error": did["se_coefs"],
    })
    reg_df["t-stat"] = reg_df["Coefficient"] / reg_df["Std Error"]
    reg_df["p-value"] = 2 * (1 - stats.t.cdf(abs(reg_df["t-stat"]), df=len(panel) - 4))
    st.dataframe(reg_df.round(4), use_container_width=True)

    #  Parallel Trends Plot
    st.subheader("Parallel Trends")

    trends = did["trends"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for grp, color, label in [(1, "#DD8452", "Treated"), (0, "#4C72B0", "Control")]:
        subset = trends[trends["group"] == grp].sort_values("period")
        ax.plot(subset["period"], subset["mean_outcome"], marker="o", color=color, label=label, linewidth=2)

    ctrl = trends[trends["group"] == 0].sort_values("period")
    trt_pre = float(trends[(trends["group"] == 1) & (trends["period"] == 0)]["mean_outcome"])
    ctrl_trend = float(ctrl[ctrl["period"] == 1]["mean_outcome"]) - float(ctrl[ctrl["period"] == 0]["mean_outcome"])
    ax.plot([0, 1], [trt_pre, trt_pre + ctrl_trend], linestyle="--", color="#DD8452",
            alpha=0.6, label="Treated counterfactual (parallel trend)")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pre", "Post"])
    ax.set_ylabel("Mean Outcome")
    ax.set_title("Mean Outcomes by Group and Period")
    ax.legend()
    st.pyplot(fig)

    #  Outcome distributions pre vs post
    st.subheader("Outcome Distributions: Pre vs Post by Group")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, grp, label in [(axes[0], 1, "Treated"), (axes[1], 0, "Control")]:
        pre_out = panel[(panel["treatment"] == grp) & (panel["post"] == 0)]["outcome"]
        post_out = panel[(panel["treatment"] == grp) & (panel["post"] == 1)]["outcome"]
        sns.kdeplot(pre_out, ax=ax, label="Pre", color="#4C72B0", fill=True, alpha=0.4)
        sns.kdeplot(post_out, ax=ax, label="Post", color="#DD8452", fill=True, alpha=0.4)
        ax.set_title(f"{label} Group")
        ax.legend()
    st.pyplot(fig)

    #  Placebo Test
    st.subheader("Placebo / Falsification Test")
    st.caption(
        "A DiD estimated entirely within the pre-period (where no treatment occurred) "
        "should be close to zero. A large placebo estimate suggests the parallel trends "
        "assumption may be violated."
    )
    c1, c2 = st.columns(2)
    c1.metric("Placebo DiD Estimate", f"{did['placebo_did']:.4f}")
    c2.metric("True DiD Estimate", f"{did['did_ate']:.4f}")

    ratio = abs(did["placebo_did"]) / abs(did["did_ate"]) if did["did_ate"] != 0 else float("inf")
    if ratio < 0.1:
        st.success(f"Placebo estimate is {ratio*100:.1f}% of true DiD — parallel trends assumption looks credible.")
    elif ratio < 0.25:
        st.warning(f"Placebo estimate is {ratio*100:.1f}% of true DiD — mild concern, interpret with care.")
    else:
        st.error(f"Placebo estimate is {ratio*100:.1f}% of true DiD — parallel trends assumption may be violated.")
