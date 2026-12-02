"""The Overfitters · CIS 412 · Credit score classifier (Streamlit deployment)."""
import json

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from prep import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET

st.set_page_config(page_title="Credit Score Classifier · The Overfitters", page_icon="💳", layout="wide")

GREEN, SLATE = "#5BC98C", "#222B2D"
CLASS_COLORS = {"Poor": "#D9534F", "Standard": "#E0A526", "Good": "#5BC98C"}
ORDER = ["Poor", "Standard", "Good"]
REVIEW_THRESHOLD = 0.30  # flag for human review when P(Poor) is at least this, even if Poor is not the top class

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1200px;}}
.hero {{background:{SLATE}; color:white; padding:1.4rem 1.8rem; border-radius:6px;
        border-bottom:6px solid {GREEN}; margin-bottom:1.2rem;}}
.hero h1 {{color:white; font-size:2rem; margin:0;}}
.hero p {{color:#C9D3D6; margin:.35rem 0 0 0;}}
.result {{border-radius:8px; padding:1.1rem 1.3rem; color:white;}}
.result h2 {{color:white; margin:0; font-size:2.1rem;}}
.result p {{margin:.2rem 0 0 0; font-size:1rem;}}
.action {{border-left:6px solid {GREEN}; background:#F3F7F5; padding:.9rem 1.1rem; border-radius:4px;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data
def load_assets():
    card = json.load(open("model_card.json"))
    sample = pd.read_csv("sample_customers.csv")
    return card, sample


model = load_model()
card, sample = load_assets()
CLASSES = list(model.classes_)


def score(frame: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(frame[FEATURES])
    out = pd.DataFrame(proba, columns=[f"P_{c}" for c in CLASSES], index=frame.index)
    out["Predicted"] = np.array(CLASSES)[proba.argmax(1)]
    out["Action"] = [decide(p, r) for p, r in zip(out["Predicted"], out["P_Poor"])]
    return out


def decide(pred, p_poor):
    if pred == "Poor":
        return "Refer to underwriter"
    if p_poor >= REVIEW_THRESHOLD:
        return "Manual review (Poor risk flag)"
    if pred == "Good":
        return "Fast track approval"
    return "Standard terms"


ACTION_TEXT = {
    "Refer to underwriter": "High risk profile. Send to a credit officer before any offer; consider a smaller limit, collateral or a cosigner.",
    "Manual review (Poor risk flag)": f"Not classified Poor, but the model gives at least a {REVIEW_THRESHOLD:.0%} chance of Poor. A person reviews before approval.",
    "Fast track approval": "Low risk profile. Eligible for faster approval and better terms, still subject to standard checks.",
    "Standard terms": "Typical risk profile. Proceed with the standard application process.",
}

# ---------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1>Credit Score Classifier</h1>
<p>The Overfitters · CIS 412 · Tuned random forest that sorts each customer's monthly snapshot into
Poor, Standard or Good to support (not replace) lending decisions.</p></div>""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Holdout accuracy (Jul–Aug)", f"{card['holdout_accuracy']:.1%}")
m2.metric("Macro F1", f"{card['holdout_macro_f1']:.3f}")
m3.metric("Poor recall", f"{card['poor_recall']:.1%}")
m4.metric("Training accuracy (Jan–Jun)", f"{card['train_accuracy']:.1%}")

tab1, tab2, tab3 = st.tabs(["Score a customer", "Score a batch", "Model card"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.caption("Start from a real July–August customer the model never trained on, then change any field to see how the score moves.")
    pick = st.radio("Start from", ["Typical Poor customer", "Typical Standard customer",
                                    "Typical Good customer", "Median values"], horizontal=True)
    if pick == "Median values":
        base = {c: card["numeric_stats"][c]["median"] for c in NUMERIC_FEATURES}
        base.update({c: sample[c].mode().iloc[0] for c in CATEGORICAL_FEATURES})
        true_label = None
    else:
        cls = pick.split()[1]
        pool = sample[sample[TARGET] == cls].copy()
        pool["conf"] = model.predict_proba(pool[FEATURES])[:, CLASSES.index(cls)]
        row = pool.sort_values("conf").iloc[len(pool) * 3 // 4]  # a clear but not extreme example
        base, true_label = row.to_dict(), cls

    def num(col, label, step=1.0, fmt=None):
        s = card["numeric_stats"][col]
        lo, hi = min(s["min"], base[col]), max(s["max"], base[col])
        return st.number_input(label, min_value=float(lo), max_value=float(hi),
                               value=float(base[col]), step=step, format=fmt, key=f"{pick}_{col}")

    def cat(col, label):
        opts = card["categories"][col]
        return st.selectbox(label, opts, index=opts.index(base[col]) if base[col] in opts else 0, key=f"{pick}_{col}")

    result_box = st.container()
    with st.form("one"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Payment behaviour**")
            v = {"Delay_from_due_date": num("Delay_from_due_date", "Days late on average", 1.0, "%.0f"),
                 "Num_of_Delayed_Payment": num("Num_of_Delayed_Payment", "Number of delayed payments", 1.0, "%.0f"),
                 "Payment_of_Min_Amount": cat("Payment_of_Min_Amount", "Pays only the minimum?"),
                 "Payment_Behaviour": cat("Payment_Behaviour", "Spending and payment pattern"),
                 "Credit_Mix": cat("Credit_Mix", "Credit mix"),
                 "Num_Credit_Inquiries": num("Num_Credit_Inquiries", "Credit inquiries", 1.0, "%.0f")}
        with c2:
            st.markdown("**Debt and credit**")
            v.update({"Outstanding_Debt": num("Outstanding_Debt", "Outstanding debt ($)", 50.0, "%.2f"),
                      "Interest_Rate": num("Interest_Rate", "Interest rate (%)", 1.0, "%.0f"),
                      "Num_Credit_Card": num("Num_Credit_Card", "Credit cards", 1.0, "%.0f"),
                      "Num_Bank_Accounts": num("Num_Bank_Accounts", "Bank accounts", 1.0, "%.0f"),
                      "Num_of_Loan": num("Num_of_Loan", "Loans", 1.0, "%.0f"),
                      "Changed_Credit_Limit": num("Changed_Credit_Limit", "Change in credit limit (%)", 0.5, "%.2f"),
                      "Credit_Utilization_Ratio": num("Credit_Utilization_Ratio", "Credit utilization (%)", 0.5, "%.2f"),
                      "Credit_History_Age_Months": num("Credit_History_Age_Months", "Credit history (months)", 1.0, "%.0f")})
        with c3:
            st.markdown("**Income and profile**")
            v.update({"Annual_Income": num("Annual_Income", "Annual income ($)", 1000.0, "%.2f"),
                      "Monthly_Inhand_Salary": num("Monthly_Inhand_Salary", "Monthly take home pay ($)", 100.0, "%.2f"),
                      "Total_EMI_per_month": num("Total_EMI_per_month", "Monthly loan payments ($)", 10.0, "%.2f"),
                      "Amount_invested_monthly": num("Amount_invested_monthly", "Invested per month ($)", 10.0, "%.2f"),
                      "Monthly_Balance": num("Monthly_Balance", "Monthly balance ($)", 10.0, "%.2f"),
                      "Age": num("Age", "Age", 1.0, "%.0f"),
                      "Occupation": cat("Occupation", "Occupation")})
        v["Month_Num"] = 8  # score as the most recent labeled month
        go = st.form_submit_button("Predict credit score", type="primary", width="stretch")

    res = score(pd.DataFrame([v])).iloc[0]
    pred = res["Predicted"]
    left, right = result_box.columns([1, 1.4])
    with left:
        st.markdown(f"""<div class="result" style="background:{CLASS_COLORS[pred]}">
        <p>Predicted credit score</p><h2>{pred}</h2>
        <p>Model confidence {res[f'P_{pred}']:.0%}</p></div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown(f"""<div class="action"><b>{res['Action']}</b><br>{ACTION_TEXT[res['Action']]}</div>""",
                    unsafe_allow_html=True)
        if true_label:
            st.caption(f"Actual label for this customer in the data: **{true_label}**")
    with right:
        pdf = pd.DataFrame({"Class": ORDER, "Probability": [res[f"P_{c}"] for c in ORDER]})
        bars = alt.Chart(pdf).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
            y=alt.Y("Class:N", sort=ORDER, title=None),
            color=alt.Color("Class:N", scale=alt.Scale(domain=ORDER, range=[CLASS_COLORS[c] for c in ORDER]), legend=None),
            tooltip=[alt.Tooltip("Probability:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"x": [REVIEW_THRESHOLD]})).mark_rule(strokeDash=[4, 4], color="#555").encode(x=alt.X("x:Q", title=None))
        st.altair_chart((bars + rule).properties(height=180, title="Probability of each class (dashed line: 30% Poor review flag)"),
                        width="stretch")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write("Score many customers at once, the way a lender would run the model on a monthly file.")
    up = st.file_uploader("Upload a CSV with the model's columns", type="csv")
    st.download_button("Download a template (300 sample customers)", sample.to_csv(index=False),
                       "sample_customers.csv", "text/csv")
    data = pd.read_csv(up) if up is not None else sample
    missing = [c for c in FEATURES if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        if up is None:
            st.info("Showing the built in sample: 300 July–August customers (100 of each class) held out from training.")
        out = pd.concat([data.reset_index(drop=True), score(data.reset_index(drop=True))], axis=1)
        a, b, c, d = st.columns(4)
        a.metric("Customers scored", len(out))
        b.metric("Refer to underwriter", int((out["Action"] == "Refer to underwriter").sum()))
        c.metric("Manual review flag", int((out["Action"] == "Manual review (Poor risk flag)").sum()))
        d.metric("Fast track", int((out["Action"] == "Fast track approval").sum()))
        if TARGET in out:
            acc = (out["Predicted"] == out[TARGET]).mean()
            st.caption(f"This file includes true labels: accuracy on it is **{acc:.1%}**.")
        cols = (["Customer_ID", "Month"] if "Customer_ID" in out else []) + \
               ([TARGET] if TARGET in out else []) + ["Predicted", "P_Poor", "P_Standard", "P_Good", "Action"]
        st.dataframe(out[cols].style.format({"P_Poor": "{:.0%}", "P_Standard": "{:.0%}", "P_Good": "{:.0%}"}),
                     width="stretch", height=360)
        st.download_button("Download scored file", out.to_csv(index=False), "scored_customers.csv", "text/csv",
                           type="primary")

# ---------------------------------------------------------------- tab 3
with tab3:
    l, r = st.columns(2)
    with l:
        st.subheader("Where it is right and wrong")
        cm = pd.DataFrame(card["confusion_matrix"], index=card["labels"], columns=card["labels"])
        long = cm.reset_index().melt("index", var_name="Predicted", value_name="Count").rename(columns={"index": "Actual"})
        heat = alt.Chart(long).mark_rect().encode(
            x=alt.X("Predicted:N", sort=ORDER, axis=alt.Axis(labelAngle=0)), y=alt.Y("Actual:N", sort=ORDER),
            color=alt.Color("Count:Q", scale=alt.Scale(scheme="greens"), legend=None))
        txt = alt.Chart(long).mark_text(fontSize=14).encode(
            x=alt.X("Predicted:N", sort=ORDER), y=alt.Y("Actual:N", sort=ORDER), text="Count:Q",
            color=alt.condition(alt.datum.Count > 5000, alt.value("white"), alt.value("black")))
        st.altair_chart((heat + txt).properties(height=300, title="July–August holdout (25,000 records)"),
                        width="stretch")
        st.caption(f"Costliest error: actual Poor predicted Good = **{card['poor_to_good']}** records.")
    with r:
        st.subheader("What drives the score")
        nice = {"Credit_Mix": "Credit mix", "Outstanding_Debt": "Outstanding debt", "Interest_Rate": "Interest rate",
                "Delay_from_due_date": "Days late", "Changed_Credit_Limit": "Change in credit limit",
                "Credit_History_Age_Months": "Credit history (months)", "Num_Credit_Card": "Credit cards",
                "Num_Credit_Inquiries": "Credit inquiries", "Num_Bank_Accounts": "Bank accounts",
                "Payment_of_Min_Amount": "Pays only minimum", "Num_of_Delayed_Payment": "Delayed payments",
                "Num_of_Loan": "Loans", "Annual_Income": "Annual income", "Monthly_Inhand_Salary": "Take home pay",
                "Total_EMI_per_month": "Monthly loan payments", "Monthly_Balance": "Monthly balance",
                "Credit_Utilization_Ratio": "Credit utilization", "Amount_invested_monthly": "Invested monthly",
                "Age": "Age", "Occupation": "Occupation", "Payment_Behaviour": "Payment pattern", "Month_Num": "Month"}
        imp = pd.DataFrame([(nice.get(k, k), v) for k, v in list(card["importance"].items())[:10]],
                           columns=["Feature", "Importance"])
        st.altair_chart(alt.Chart(imp).mark_bar(color=GREEN).encode(
            x=alt.X("Importance:Q", axis=alt.Axis(format="%")), y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False))
        ).properties(height=320, title="Top 10 features (random forest importance)"), width="stretch")

    st.subheader("How the model was built")
    st.markdown(f"""
* **Data:** Kaggle *Credit score classification* (100,000 monthly records, 12,500 customers, January–August).
* **Cleaning:** placeholder symbols and impossible values repaired from each customer's own history; credit history converted to months; IDs, names and SSNs excluded from features.
* **Split by time:** trained on {card['train_months']} ({card['n_train']:,} rows), tested on {card['holdout_months']} ({card['n_holdout']:,} rows) so the model is always judged on future months.
* **Model:** random forest, {card['params']['n_estimators']} trees, max depth {card['params']['max_depth']}, min {card['params']['min_samples_leaf']} records per leaf.
* **Decision rule:** predicted Poor → underwriter; any customer with P(Poor) ≥ {REVIEW_THRESHOLD:.0%} → manual review. On the holdout this catches about 80% of Poor customers instead of 73%.
""")
    st.subheader("Responsible use")
    st.markdown("""
* Decision support only: a credit officer makes the final call and every adverse decision gets a human review and a stated reason.
* Gap between training and holdout accuracy means performance must be re monitored as new labeled months arrive; retrain on a schedule.
* Predicts a credit score **category**, not whether a loan will be repaid.
* Age and occupation are inputs; before real use they should be audited for disparate impact and removed if they act as proxies for protected groups.
""")
    st.caption("Educational project for CIS 412 at ASU. Not for real lending decisions.")
