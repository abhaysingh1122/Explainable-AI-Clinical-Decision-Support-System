# XAI-CDSS: Explainable AI for Clinical Decision Support

B.Tech major project, IILM University (2026-27): *An Explainable AI Framework for Clinical Decision Support Systems*.

The system predicts whether a diabetic patient will be **readmitted to hospital within 30 days**, explains the prediction with several methods, and gives a **reliability score** that says how much those explanations can be trusted for that patient.

> Research prototype for demonstration only. Do not use with real patients.

For a plain-language walkthrough you can present from, see **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**. To see what every file does, read **[docs/FILES_EXPLAINED.md](docs/FILES_EXPLAINED.md)**.

## Quick start

Needs Python 3.11 or newer.

**Easiest (Windows):** double-click `run_app.bat` to open the web front end in your browser, or `run.bat` for the terminal version. The first run installs the packages; after that it explains the two demo patients in the terminal.

Or run it yourself:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py               # open the web front end (http://localhost:8501)
python run.py                      # explain the two demo patients (terminal)
python run.py --patient 3923       # explain one test patient (0 to 14814)
python run.py --random             # explain a random test patient
python run.py --model ebm          # use the readable EBM instead of XGBoost
python run.py --train              # rebuild data split and models (about 6 min)
python run.py --experiments        # rerun RQ1, RQ2, RQ3 (about 25 min)
python run.py --test               # run the automatic tests
```

The trained system (`artifacts/system.joblib`) and all results are already included, so nothing needs training. If the saved models can't be loaded (usually a library version mismatch), `run.py` rebuilds them automatically.

## The front end

`app.py` is a web front end with a pastel theme and four pages (menu on the left):

- **Home**: what the system does, key numbers, and how to use it in three steps.
- **Patient records**: a dashboard of 2,000 past hospital records (from the test set, never used for training) plus any patients you add. Filter by risk level or reliability, search by ID, and click a row to open its report.
- **Patient report**: the chance of readmission within 30 days, the main reasons, the reliability score with a warning when it is Low, the unusual-patient warning, the "what if" result, and (for past records) what really happened.
- **Add patient**: a form for a new patient. Saving stores the patient in `data/my_patients.csv` and analyses them straight away. The model does not learn from new patients.

Switch between XGBoost and EBM in the sidebar. The page calls the same backend code as `run.py`, so the numbers match the terminal output. The theme is in `.streamlit/config.toml` and the logo in `assets/logo.svg`.

## Project layout

```
data/raw/diabetic_data.csv   UCI Diabetes 130-US Hospitals (1999-2008), CC BY 4.0
xaicdss/
  data.py            cleaning, features, patient-level split, leakage check
  models.py          EBM (readable), XGBoost (complex), logistic regression, calibration
  explainers.py      SHAP, LIME, EBM terms, ablation behind one interface
  reliability.py     agreement, overlap, stability -> reliability score; unusual-patient detector
  counterfactual.py  "what if" search over adjustable factors
  pipeline.py        runs everything and saves artifacts/system.joblib
  experiments/
    rq1_rq3.py       do methods disagree? does disagreement warn of errors?
    rq2_synthetic.py what happens when two features are very similar?
app.py               web front end (Streamlit), connected to the backend
assets/logo.svg      the XAI logo
.streamlit/          front-end theme (pastel colours)
run_app.bat          double-click launcher for the front end on Windows
run.py               one-file entry point for the whole backend
run.bat              double-click launcher for Windows (sets everything up)
tests/               automatic tests (leakage, encoding, score maths)
results/             every table and figure the experiments produce
docs/                plain-language guide, file-by-file guide, model card
```

## Headline results

See `results/` for the full tables.

| Question | Result |
|---|---|
| Cost of readability | EBM AUROC 0.674 vs XGBoost 0.680. Difference 0.006, 95% CI -0.001 to 0.013, not significant |
| RQ1: do methods disagree? | Yes. Top-5 factor lists overlap only 43% (XGBoost) and 53% (EBM) on average |
| RQ2: similar features | Credit wrongly given to a fake, correlated feature rises from about 1% to 14% as correlation goes 0 to 0.99, but the methods keep agreeing with each other |
| RQ3: is disagreement a warning? | Not for errors: reliability is almost the same for right and wrong predictions (XGBoost p = 0.18, AUROC 0.52). But it is clearly lower for unusual patients (r = -0.28, p < 0.001) |

## Data

The UCI Diabetes 130-US Hospitals dataset: 101,766 encounters, 71,518 patients. After removing encounters that ended in death or hospice (they cannot be readmitted) and 3 records with unknown gender, 99,340 encounters remain. `weight` is dropped (97% missing). The target is readmission within 30 days (11.4%).
