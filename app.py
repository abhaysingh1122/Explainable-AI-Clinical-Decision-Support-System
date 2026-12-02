"""Simple web front end for the XAI-CDSS backend.

Start it with:
    streamlit run app.py

Pick a test patient on the left. The page shows what the backend works out
for that patient: the predicted risk, the main factors, the reliability
score, the unusual-patient warning and the "what if" result.

Research prototype for demonstration only. Not for use with real patients.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from xaicdss import config, counterfactual, pipeline
from xaicdss.data import pretty

st.set_page_config(page_title="XAI-CDSS", layout="wide")

MODEL_NAMES = {"xgb": "XGBoost (complex)", "ebm": "EBM (readable)"}
DEMO_PATIENTS = {"Demo 1: high risk (#3923)": 3923, "Demo 2: low reliability (#10613)": 10613}


# ---------- 1. Connect to the backend (loaded once, then cached) ----------

@st.cache_resource
def load_system():
    return pipeline.load_system()


@st.cache_resource
def load_engine(kind):
    return pipeline.engine_for(load_system(), kind)


def show(v):
    """Print numbers without trailing zeros (13.0 -> 13)."""
    return f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v)


system = load_system()
space, test = system["space"], system["test"]


# ---------- 2. Sidebar: choose model and patient ----------

st.sidebar.title("XAI-CDSS")
st.sidebar.caption("Explainable AI for 30-day readmission of diabetic patients")
st.sidebar.warning("Research prototype. Not for clinical use.")

kind = st.sidebar.radio("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)

if "row" not in st.session_state:
    st.session_state.row = 3923
for label, number in DEMO_PATIENTS.items():
    if st.sidebar.button(label, use_container_width=True):
        st.session_state.row = number
if st.sidebar.button("Random patient", use_container_width=True):
    st.session_state.row = int(np.random.randint(len(test)))

row = st.sidebar.number_input("Or type a test patient number", 0, len(test) - 1,
                              key="row", step=1)
st.sidebar.caption(f"Test patients are numbered 0 to {len(test) - 1}. "
                   "The models never saw them during training.")


# ---------- 3. Ask the backend about this patient ----------

patient = test.iloc[[row]]
x = space.encode(patient)[0]
engine = load_engine(kind)
with st.spinner("Running SHAP, LIME and the other methods..."):
    a = engine.assess(x)
    what_if = counterfactual.search(engine.model, x)

st.title(f"Patient #{row}")
p = patient.iloc[0]
st.caption(f"{p['gender']}, age about {show(p['age_years'])} · "
           f"{show(p['time_in_hospital'])} days in hospital · "
           f"{show(p['num_medications'])} medications · model: {MODEL_NAMES[kind]}")


# ---------- 4. Risk and reliability ----------

col1, col2, col3 = st.columns(3)
col1.metric("Predicted 30-day readmission risk", f"{a.probability:.0%}")
col1.caption(f"Retrained models give {a.probability_range[0]:.0%} to {a.probability_range[1]:.0%}")
col2.metric("Explanation reliability", f"{a.score:.2f}  ({a.band})")
col2.caption("How much the explanation methods agree. 0 = not at all, 1 = fully")
col3.metric("How unusual is this patient", f"{a.ood_percentile:.0f} / 100")
col3.caption("Compared with the patients the model was trained on")

# Warnings
if a.band == "Low":
    st.error("Low reliability: the explanation methods disagree for this patient. "
             "Treat the reasons below with caution.")
if a.ood_percentile > 95:
    st.warning("Unusual patient: this patient is unlike most patients the model was "
               "trained on, so the prediction may be less dependable.")
if a.band != "Low" and a.ood_percentile <= 95:
    st.success("No warnings: the methods agree and this patient looks like the training data.")

with st.expander("How the reliability score is worked out"):
    st.write(f"Reliability = (agreement + overlap + stability) / 3 = "
             f"({a.agreement:.2f} + {a.overlap:.2f} + {a.stability:.2f}) / 3 = **{a.score:.2f}**")
    st.markdown(f"- **Agreement {a.agreement:.2f}**: do the methods rank the factors in a similar order?\n"
                f"- **Overlap {a.overlap:.2f}**: do they pick the same top-{config.TOP_K} factors?\n"
                f"- **Stability {a.stability:.2f}**: does the explanation stay the same when the model is retrained?")

st.divider()


# ---------- 5. Main factors ----------

left, right = st.columns(2)

with left:
    st.subheader("Main factors")
    st.caption("Average of all explanation methods. Red raises risk, green lowers it.")
    top = np.argsort(-np.abs(a.consensus))[:6]
    factors = pd.DataFrame({
        "Factor": [f"{pretty(space.features[j])} = {show(p[space.features[j]])}" for j in top],
        "Effect": [float(a.consensus[j]) for j in top],
    })
    factors["Direction"] = np.where(factors["Effect"] > 0, "Raises risk", "Lowers risk")
    chart = alt.Chart(factors).mark_bar().encode(
        x=alt.X("Effect", title="Effect on risk"),
        y=alt.Y("Factor", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("Direction", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                     range=["#d62728", "#2ca02c"])),
    )
    st.altair_chart(chart, use_container_width=True)
    if a.sign_conflicts:
        st.info("The methods disagree on whether these raise or lower risk: "
                + ", ".join(pretty(f) for f in a.sign_conflicts))

with right:
    st.subheader("Top 3 factors from each method")
    st.caption("If these lists differ a lot, the reliability score goes down.")
    st.table(pd.DataFrame({
        name: [pretty(space.features[j]) for j in np.argsort(-np.abs(attr))[:3]]
        for name, attr in a.attributions.items()
    }, index=["1st", "2nd", "3rd"]))

st.divider()


# ---------- 6. What if? ----------

st.subheader("What if?")
st.caption("Small realistic changes that would lower the predicted risk. "
           "This shows what the model is sensitive to. It is not treatment advice.")
if what_if:
    st.table(pd.DataFrame([{
        "Change": pretty(s["feature"]),
        "From": show(s["from"]),
        "To": show(s["to"]),
        "Risk after change": f"{s['risk_after']:.0%}",
    } for s in what_if]))
else:
    st.write("No realistic change to the adjustable factors lowers the predicted risk.")

st.divider()
with st.expander("Actual outcome (for checking the demo only)"):
    st.write("Readmitted within 30 days" if p["readmitted_30d"] else "Not readmitted within 30 days")
