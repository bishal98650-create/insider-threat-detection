# Insider Threat Monitor

A Python/Streamlit prototype for prioritizing suspicious employee activity using synthetic daily activity, personal behavioural baselines, context-aware risk scoring and Isolation Forest.

## Provenance and scope

This repository contains an independent, simplified, AI-assisted reconstruction of the faculty-project concept, not a copy of the original dashboard archive or the original faculty scoring algorithm. The supplied archive omitted its original fresh-data scorer and report generator. This version generates a new synthetic dataset from scratch; it does not use the original saved CSVs or evaluation results. No real employee data are included.

## Run locally

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python evaluate.py
python -m streamlit run app.py
```

Windows users can also double-click Start_Dashboard.bat.

## Architecture

- core.py: reproducible synthetic daily activity, robust personal baseline (median/MAD), six weighted behaviour signals, approved-ticket and department-peer adjustments, separate Isolation Forest anomaly scores, ranked investigation queue.
- app.py: Streamlit overview, department filters, employee drill-down, score comparison, CSV export and methodology.
- evaluate.py: ROC-AUC against synthetic scenario labels; labels never enter the scorer.
- test_core.py: tests for shape, score bounds, context adjustment and seeded reproducibility.

The default dataset covers 60 fabricated employees across six departments, 62 baseline days and 30 review days (5,520 user-day records in total). It includes five simulated attack users and five approved-activity users. Generated CSVs and evaluation JSON are saved under outputs/ by the evaluation command.

## Local verification

The four core unit tests passed on the development environment with the default seed. Local synthetic evaluation produced ROC-AUC of approximately 1.000 for context-aware risk, 0.982 for behaviour-only risk and 0.822 for the separate Isolation Forest signal. These results are from this reconstruction only, are not evidence of production performance, and may vary with dependency versions or seed. The Streamlit UI was not runtime-tested in that environment because Streamlit was unavailable.

## Limitations and responsible use

This demonstration works on generated daily aggregates, not live audit events. The context model uses tickets and department-wide deviations, and does not implement the original faculty project's complete ten-signal model or HR notice weighting. Risk scores prioritize human review; they do not establish intent or prove misconduct. Do not use this prototype for employment decisions. Before operational deployment, validate on authorized data, protect privacy, implement access controls and auditability, and evaluate false positives.
