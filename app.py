"""Web front end for the XAI-CDSS backend.

Start it with:
    streamlit run app.py
(or double-click run_app.bat on Windows)

Pages
    Home             what the system does and how to use it
    Patient records  dashboard of past patients plus any patients you add
    Patient report   risk, main reasons, reliability, unusual-patient check, what if
    Add patient      a form that saves a new patient and analyses them

Research prototype for demonstration only. Not for use with real patients.
"""

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from xaicdss import config, counterfactual, pipeline
from xaicdss.data import pretty

st.set_page_config(page_title="XAI-CDSS", page_icon="assets/logo.svg", layout="wide")

MODEL_NAMES = {"xgb": "XGBoost (complex)", "ebm": "EBM (readable)"}
MY_PATIENTS = config.ROOT / "data" / "my_patients.csv"   # patients added with the form

# Pastel colours used across the app
YELLOW, GREEN, PEACH, PINK, BLUE, LILAC = "#FFF3B8", "#D6F0D2", "#FFDCC2", "#F9D0D8", "#D4E8F7", "#E6DDF5"
RISK_UP, RISK_DOWN = "#F4A6A6", "#9ED3A8"


# ---------------------------------------------------------------------------
# 1. Look and feel
# ---------------------------------------------------------------------------

st.markdown(f"""
<style>
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, {GREEN} 0%, #FFF9DC 100%); }}
  h1, h2, h3 {{ color: #3B5245; }}
  .card {{ border-radius: 18px; padding: 16px 20px; margin-bottom: 10px; }}
  .card .label {{ font-size: 0.85rem; color: #5B6B60; }}
  .card .value {{ font-size: 2rem; font-weight: 700; color: #2F3E35; line-height: 1.2; }}
  .card .note {{ font-size: 0.8rem; color: #6B7A70; }}
  .banner {{ border-radius: 14px; padding: 12px 16px; margin: 6px 0 12px 0; color: #3B4A40; }}
  .step {{ border-radius: 18px; padding: 18px; min-height: 150px; color: #3B4A40; }}
  .step b {{ font-size: 1.05rem; }}
  .stButton > button, .stFormSubmitButton > button {{ border-radius: 12px; }}
</style>
""", unsafe_allow_html=True)


def card(label, value, note="", colour=YELLOW):
    st.markdown(f'<div class="card" style="background:{colour}"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def banner(text, colour):
    st.markdown(f'<div class="banner" style="background:{colour}">{text}</div>', unsafe_allow_html=True)


def show(v):
    """Print numbers without trailing zeros (13.0 -> 13)."""
    return f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v)


def risk_level(p):
    if p >= 0.30:
        return "High"
    if p >= 0.15:
        return "Medium"
    return "Low"


def reliability_band(r):
    bands = config.RELIABILITY_BANDS
    return "High" if r >= bands["high"] else "Moderate" if r >= bands["moderate"] else "Low"


# ---------------------------------------------------------------------------
# 2. Connect to the backend (loaded once, then kept in memory)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_system():
    return pipeline.load_system()


@st.cache_resource
def load_engine(kind):
    return pipeline.engine_for(load_system(), kind)


system = load_system()
space, test = system["space"], system["test"]


@st.cache_data
def past_patients(kind):
    """The 2,000 past patients already scored by the experiments (results/ folder)."""
    scores = pd.read_csv(config.RESULTS / f"patient_scores_{kind}.csv")
    info = test.iloc[scores["row"]].reset_index(drop=True)
    return pd.DataFrame({
        "ID": "#" + scores["row"].astype(str),
        "Name": "Record " + scores["row"].astype(str),
        "Age": info["age_years"].astype(int),
        "Gender": info["gender"],
        "Risk": scores["p"],
        "Reliability": scores["reliability"],
        "Unusual": scores["ood"],
        "Readmitted": np.where(scores["y"] == 1, "Yes", "No"),
        "Source": "Hospital record",
    })


def my_patients():
    if MY_PATIENTS.exists():
        return pd.read_csv(MY_PATIENTS, keep_default_na=False)  # keep "None" as text
    return pd.DataFrame()


def all_patients(kind):
    """Past patients and the patients you added, in one table."""
    past = past_patients(kind)
    mine = my_patients()
    if mine.empty:
        return past
    added = pd.DataFrame({
        "ID": mine["id"], "Name": mine["name"], "Age": mine["age_years"].astype(int),
        "Gender": mine["gender"], "Risk": mine[f"risk_{kind}"],
        "Reliability": mine[f"reliability_{kind}"], "Unusual": mine["unusual"],
        "Readmitted": "Unknown", "Source": "Added by you",
    })
    return pd.concat([added, past], ignore_index=True)


def patient_row(pid):
    """Return the patient's record (a one-row table) for an ID like '#3923' or 'N-1'."""
    if pid.startswith("#"):
        return test.iloc[[int(pid[1:])]]
    mine = my_patients()
    return mine[mine["id"] == pid]


def analyse(patient, kind):
    x = space.encode(patient)[0]
    engine = load_engine(kind)
    return engine.assess(x), counterfactual.search(engine.model, x)


def open_report(pid):
    st.session_state.selected = pid
    st.switch_page(report_page)


# ---------------------------------------------------------------------------
# 3. Sidebar
# ---------------------------------------------------------------------------

st.logo("assets/logo.svg", size="large")
with st.sidebar:
    st.markdown("### XAI-CDSS")
    st.caption("Explainable AI that predicts if a diabetic patient will come back "
               "to hospital within 30 days.")
    kind = st.radio("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get, key="kind",
                    help="XGBoost is slightly more accurate. EBM is easier to read. "
                         "Both give similar results.")
    st.caption("Research prototype. Not for clinical use.")


# ---------------------------------------------------------------------------
# 4. Pages
# ---------------------------------------------------------------------------

def home():
    left, right = st.columns([1, 6], vertical_alignment="center")
    left.image("assets/logo.svg", width=120)
    right.title("Explainable readmission risk")
    right.write("For each diabetic patient, the system predicts the chance of coming back to "
                "hospital within 30 days, explains **why**, and tells you **how far to trust** "
                "that explanation.")

    data = all_patients(kind)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Patients in records", f"{len(data):,}", "past records + added by you", YELLOW)
    with c2:
        card("High risk", f"{(data['Risk'] >= 0.30).sum():,}", "chance of 30% or more", PEACH)
    with c3:
        card("Low reliability", f"{(data['Reliability'] < config.RELIABILITY_BANDS['moderate']).sum():,}",
             "explanation methods disagree", PINK)
    with c4:
        card("Added by you", f"{(data['Source'] == 'Added by you').sum():,}", "saved new patients", GREEN)

    st.subheader("How to use it")
    steps = [
        (GREEN, "1. Look at past patients", "Open <b>Patient records</b>. It lists real, anonymous "
         "hospital records that the model never saw while learning. Filter them and click one."),
        (YELLOW, "2. Read the report", "<b>Patient report</b> shows the chance of readmission, the "
         "main reasons, a reliability score and what could lower the risk."),
        (BLUE, "3. Add a new patient", "<b>Add patient</b> is a form. Fill in what you know and "
         "press Save. The patient is saved to your records and analysed at once."),
    ]
    for col, (colour, title, text) in zip(st.columns(3), steps):
        col.markdown(f'<div class="step" style="background:{colour}"><b>{title}</b><br><br>{text}</div>',
                     unsafe_allow_html=True)

    st.write("")
    c1, c2, c3 = st.columns(3)
    if c1.button("📋 Open patient records", width="stretch", type="primary"):
        st.switch_page(records_page)
    if c2.button("🔎 See an example report (#3923)", width="stretch"):
        open_report("#3923")
    if c3.button("➕ Add a new patient", width="stretch"):
        st.switch_page(add_page)

    with st.expander("What does the reliability score mean?"):
        st.write("Every prediction is explained by three different methods (SHAP, LIME and "
                 "ablation). Reliability = (agreement + overlap + stability) / 3.")
        st.markdown("- **High** (0.75 or more): the methods agree, so the reasons can be trusted more.\n"
                    "- **Moderate** (0.65 to 0.75): some disagreement.\n"
                    "- **Low** (below 0.65): the methods disagree, so treat the reasons with caution.")


def records():
    st.title("Patient records")
    st.caption("2,000 past hospital records (anonymous, from the UCI diabetes dataset, never used "
               "to train the model) plus any patients you added. **Click a row to open the report.**")

    data = all_patients(kind)
    data["Risk level"] = data["Risk"].map(risk_level)
    data["Reliability band"] = data["Reliability"].map(reliability_band)

    f1, f2, f3, f4 = st.columns([2, 2, 2, 3])
    levels = f1.pills("Risk level", ["High", "Medium", "Low"], selection_mode="multi",
                      default=["High", "Medium", "Low"])
    bands = f2.pills("Reliability", ["High", "Moderate", "Low"], selection_mode="multi",
                     default=["High", "Moderate", "Low"])
    source = f3.selectbox("Show", ["All patients", "Added by you", "Hospital record"])
    search = f4.text_input("Search by ID or name", placeholder="e.g. 3923")

    view = data[data["Risk level"].isin(levels) & data["Reliability band"].isin(bands)]
    if source != "All patients":
        view = view[view["Source"] == source]
    if search:
        s = search.strip().lstrip("#").lower()
        view = view[view["ID"].str.lower().str.contains(s, regex=False)
                    | view["Name"].str.lower().str.contains(s, regex=False)]
    view = view.sort_values("Risk", ascending=False)
    view["Chance"] = (view["Risk"] * 100).round()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Patients shown", f"{len(view):,}", "", YELLOW)
    with c2:
        card("Average chance", f"{view['Risk'].mean():.0%}" if len(view) else "-", "", GREEN)
    with c3:
        card("High risk", f"{(view['Risk level'] == 'High').sum():,}", "", PEACH)
    with c4:
        card("Low reliability", f"{(view['Reliability band'] == 'Low').sum():,}", "", PINK)

    table, chart = st.columns([3, 1])
    with table:
        event = st.dataframe(
            view[["ID", "Name", "Age", "Gender", "Chance", "Risk level", "Reliability",
                  "Reliability band", "Unusual", "Readmitted", "Source"]],
            hide_index=True, width="stretch", height=460,
            on_select="rerun", selection_mode="single-row",
            column_config={
                "Chance": st.column_config.ProgressColumn("Chance", format="%d%%",
                                                          min_value=0, max_value=100),
                "Reliability": st.column_config.NumberColumn(format="%.2f"),
                "Unusual": st.column_config.NumberColumn("Unusual (0-100)", format="%d"),
                "Readmitted": st.column_config.TextColumn("Actually readmitted"),
            })
        if event.selection.rows:
            open_report(view.iloc[event.selection.rows[0]]["ID"])
    with chart:
        counts = (view["Risk level"].value_counts().reindex(["Low", "Medium", "High"])
                  .fillna(0).rename_axis("Risk level").reset_index(name="Patients"))
        st.altair_chart(alt.Chart(counts, title="Patients by risk level").mark_bar(
            cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("Risk level", sort=["Low", "Medium", "High"], title=None,
                    axis=alt.Axis(labelAngle=0)),
            y="Patients",
            color=alt.Color("Risk level", legend=None, scale=alt.Scale(
                domain=["Low", "Medium", "High"], range=[RISK_DOWN, "#F7D774", RISK_UP]))),
            width="stretch")
        st.caption("Low: under 15%. Medium: 15 to 30%. High: 30% or more. "
                   "On average about 11% of patients come back.")


def report():
    data = all_patients(kind)
    ids = list(data["ID"])
    if st.session_state.get("selected") not in ids:
        st.session_state.selected = "#3923"
    names = dict(zip(data["ID"], data["Name"]))
    pid = st.selectbox("Patient", ids, key="selected", format_func=lambda i: f"{i}  ·  {names[i]}")
    patient = patient_row(pid)
    p = patient.iloc[0]
    with st.spinner("Explaining with SHAP, LIME and ablation..."):
        a, what_if = analyse(patient, kind)

    st.title(names[pid])
    st.caption(f"{p['gender']}, age about {show(p['age_years'])} · {show(p['time_in_hospital'])} days "
               f"in hospital · {show(p['number_inpatient'])} hospital stays in the past year · "
               f"model: {MODEL_NAMES[kind]}")

    # Risk, reliability and unusual-patient check
    level = risk_level(a.probability)
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Chance of readmission within 30 days", f"{a.probability:.0%}",
             f"{level} risk · retrained models give {a.probability_range[0]:.0%} to "
             f"{a.probability_range[1]:.0%}", {"High": PEACH, "Medium": YELLOW, "Low": GREEN}[level])
    with c2:
        card("Can we trust the explanation?", f"{a.band} ({a.score:.2f})",
             "how much the explanation methods agree, 0 to 1",
             {"High": GREEN, "Moderate": YELLOW, "Low": PINK}[a.band])
    with c3:
        card("How unusual is this patient", f"{a.ood_percentile:.0f} / 100",
             "compared with the patients the model learned from", BLUE)

    if a.band == "Low":
        banner("⚠️ <b>Low reliability.</b> The explanation methods disagree for this patient. "
               "Treat the reasons below with caution and rely more on clinical judgement.", PINK)
    if a.ood_percentile > 95:
        banner("⚠️ <b>Unusual patient.</b> This patient is unlike most patients the model learned "
               "from, so the prediction may be less dependable.", PEACH)
    if a.band != "Low" and a.ood_percentile <= 95:
        banner("✅ <b>No warnings.</b> The methods agree and this patient looks like the "
               "patients the model learned from.", GREEN)

    with st.expander("How is the reliability score worked out?"):
        st.write(f"Reliability = (agreement + overlap + stability) / 3 = "
                 f"({a.agreement:.2f} + {a.overlap:.2f} + {a.stability:.2f}) / 3 = **{a.score:.2f}**")
        st.markdown(f"- **Agreement {a.agreement:.2f}**: do the methods rank the reasons in a similar order?\n"
                    f"- **Overlap {a.overlap:.2f}**: do they pick the same top {config.TOP_K} reasons?\n"
                    f"- **Stability {a.stability:.2f}**: does the explanation stay the same when the "
                    f"model is retrained?")

    # Main reasons
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Main reasons")
        st.caption("Average of all explanation methods. Pink raises the risk, green lowers it.")
        top = np.argsort(-np.abs(a.consensus))[:6]
        factors = pd.DataFrame({
            "Reason": [f"{pretty(space.features[j])} = {show(p[space.features[j]])}" for j in top],
            "Effect": [float(a.consensus[j]) for j in top],
        })
        factors["Direction"] = np.where(factors["Effect"] > 0, "Raises risk", "Lowers risk")
        st.altair_chart(alt.Chart(factors).mark_bar(cornerRadius=6).encode(
            x=alt.X("Effect", title="Effect on risk"),
            y=alt.Y("Reason", sort=None, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Direction", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                         range=[RISK_UP, RISK_DOWN]),
                            legend=alt.Legend(orient="bottom", title=None))),
            width="stretch")
        if a.sign_conflicts:
            banner("The methods disagree on whether these raise or lower the risk: "
                   + ", ".join(pretty(f) for f in a.sign_conflicts), LILAC)
    with right:
        st.subheader("Top 3 reasons from each method")
        st.caption("The more these lists differ, the lower the reliability.")
        st.table(pd.DataFrame({
            name: [pretty(space.features[j]) for j in np.argsort(-np.abs(attr))[:3]]
            for name, attr in a.attributions.items()
        }, index=["1st", "2nd", "3rd"]))

    # What if?
    st.subheader("What if?")
    st.caption("Realistic changes that would lower the predicted risk. This shows what the model "
               "reacts to. It is not treatment advice.")
    if what_if:
        st.table(pd.DataFrame([{
            "Change": pretty(s["feature"]), "From": show(s["from"]), "To": show(s["to"]),
            "Chance after change": f"{s['risk_after']:.0%}",
        } for s in what_if]))
    else:
        st.write("No realistic change to the adjustable factors lowers the predicted risk.")

    if "readmitted_30d" in patient:
        with st.expander("What really happened (for checking the demo)"):
            st.write("This patient **was readmitted** within 30 days." if p["readmitted_30d"]
                     else "This patient was **not readmitted** within 30 days.")


# ---------- Add patient: the form ----------

CHOICES = {   # plain-English labels for some drop-down options
    "max_glu_serum": {"None": "Not tested", "Norm": "Normal", ">200": "Above 200", ">300": "Above 300"},
    "A1Cresult": {"None": "Not tested", "Norm": "Normal", ">7": "Above 7%", ">8": "Above 8%"},
    "change": {"No": "No", "Ch": "Yes"},
}


def typical_patient():
    """Starting values for the form: the most common value of every field."""
    t = test[space.features]
    values = {c: float(t[c].median()) for c in space.numeric}
    values.update({c: t[c].astype(str).mode()[0] for c in space.categorical})
    return values


def number_field(col, f, default):
    lo, hi = int(test[f].min()), int(test[f].max())
    return col.number_input(pretty(f), lo, hi, int(default), step=1)


def choice_field(col, f, default):
    options, labels = space.levels[f], CHOICES.get(f, {})
    return col.selectbox(pretty(f), options, index=options.index(default),
                         format_func=lambda v: labels.get(v, v))


def save_patient(values, name):
    """Analyse the patient with both models and add them to data/my_patients.csv."""
    mine = my_patients()
    number = 1 if mine.empty else int(mine["id"].str[2:].astype(int).max()) + 1
    row = {"id": f"N-{number}", "name": name or f"New patient {number}",
           "added": datetime.now().strftime("%Y-%m-%d %H:%M"), **values}
    patient = pd.DataFrame([row])
    for k in MODEL_NAMES:
        a, _ = analyse(patient, k)
        row[f"risk_{k}"], row[f"reliability_{k}"] = a.probability, a.score
        row["unusual"] = a.ood_percentile
    MY_PATIENTS.parent.mkdir(exist_ok=True)
    pd.concat([mine, pd.DataFrame([row])], ignore_index=True).to_csv(MY_PATIENTS, index=False)
    return row["id"]


def add_patient():
    st.title("Add a new patient")
    banner("<b>What happens when you save?</b> The patient is stored in your records "
           "(<code>data/my_patients.csv</code>) and the trained model analyses them straight away. "
           "The model does <b>not</b> learn from new patients or change because of them. "
           "The form starts with a typical patient, so change only what you know.", BLUE)

    d = typical_patient()
    with st.form("patient_form"):
        name = st.text_input("Patient name or label", placeholder="e.g. Demo patient A")

        st.markdown("##### 👤 About the patient")
        c1, c2, c3 = st.columns(3)
        v = {"age_years": c1.selectbox("Age (years)", list(range(5, 100, 10)), index=6,
                                       format_func=lambda a: f"{a - 5} to {a + 5}"),
             "gender": choice_field(c2, "gender", d["gender"]),
             "race": choice_field(c3, "race", d["race"])}

        st.markdown("##### 🗓️ Past year")
        c1, c2, c3 = st.columns(3)
        for col, f in zip((c1, c2, c3), ("number_inpatient", "number_emergency", "number_outpatient")):
            v[f] = number_field(col, f, d[f])

        st.markdown("##### 🏥 This hospital stay")
        c1, c2, c3 = st.columns(3)
        for i, f in enumerate(["time_in_hospital", "num_lab_procedures", "num_procedures",
                               "num_medications", "number_diagnoses"]):
            v[f] = number_field((c1, c2, c3)[i % 3], f, d[f])
        for i, f in enumerate(["admission_type", "admission_source", "medical_specialty",
                               "diag_1_group", "diag_2_group", "diag_3_group"]):
            v[f] = choice_field((c1, c2, c3)[(i + 2) % 3], f, d[f])

        st.markdown("##### 🧪 Tests and diabetes medicines")
        c1, c2, c3 = st.columns(3)
        for i, f in enumerate(["max_glu_serum", "A1Cresult", "insulin", "metformin",
                               "diabetesMed", "change"]):
            v[f] = choice_field((c1, c2, c3)[i % 3], f, d[f])
        for i, f in enumerate(["n_diabetes_meds", "n_med_changes"]):
            v[f] = number_field((c1, c2, c3)[i % 3], f, d[f])

        st.markdown("##### 🏠 Discharge plan")
        v["discharge_disposition"] = choice_field(st, "discharge_disposition", d["discharge_disposition"])

        saved = st.form_submit_button("Save and analyse", type="primary", width="stretch")

    if saved:
        with st.spinner("Saving and analysing..."):
            pid = save_patient(v, name.strip())
        open_report(pid)

    mine = my_patients()
    if not mine.empty:
        st.subheader("Patients you added")
        mine["risk_xgb"] = (mine["risk_xgb"] * 100).round()
        st.dataframe(mine[["id", "name", "added", "risk_xgb", "reliability_xgb"]].rename(columns={
            "id": "ID", "name": "Name", "added": "Added", "risk_xgb": "Chance (XGBoost)",
            "reliability_xgb": "Reliability (XGBoost)"}), hide_index=True, width="stretch",
            column_config={"Chance (XGBoost)": st.column_config.NumberColumn(format="%d%%"),
                           "Reliability (XGBoost)": st.column_config.NumberColumn(format="%.2f")})
        if st.button("Delete all patients I added"):
            MY_PATIENTS.unlink()
            st.rerun()


# ---------------------------------------------------------------------------
# 5. Navigation (the menu in the sidebar)
# ---------------------------------------------------------------------------

home_page = st.Page(home, title="Home", icon="🏠", default=True)
records_page = st.Page(records, title="Patient records", icon="📋", url_path="records")
report_page = st.Page(report, title="Patient report", icon="🔎", url_path="report")
add_page = st.Page(add_patient, title="Add patient", icon="➕", url_path="add")
st.navigation([home_page, records_page, report_page, add_page]).run()
