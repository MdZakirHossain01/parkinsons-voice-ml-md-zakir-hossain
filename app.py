"""Streamlit viewer for saved results: streamlit run app.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

from parkinsons_voice_ml import DISCLAIMER

st.set_page_config(page_title="Parkinson's voice study: results", layout="wide")
st.title("Speech-based Parkinson's disease classification: saved results")
st.warning(DISCLAIMER)

results_file = ROOT / "tables" / "table_08_held_out_test_metrics.csv"
if not results_file.is_file():
    st.info("No results yet. Run: python -m parkinsons_voice_ml.cli run-all")
    st.stop()

test = pd.read_csv(results_file)
protocol = st.selectbox("Evaluation protocol", list(dict.fromkeys(test.protocol)))
feature_set = st.radio("Feature set", list(dict.fromkeys(test.feature_set)), horizontal=True)
if protocol == "smote_before_split":
    st.error("Leaky diagnostic: synthetic rows reach the test set. Not a performance estimate.")
block = test[(test.protocol == protocol) & (test.feature_set == feature_set)]
metrics = ["accuracy", "sensitivity", "specificity", "f1", "roc_auc"]
st.subheader("Held-out metrics, mean over seeds")
st.dataframe(block.groupby("model", sort=False)[metrics].mean().style.format("{:.3f}"))
st.subheader("Per seed")
st.dataframe(block[["model", "seed", *metrics, "tn", "fp", "fn", "tp"]], hide_index=True)
for figure in sorted((ROOT / "figures").glob("*.png")):
    st.image(str(figure), caption=figure.name)
