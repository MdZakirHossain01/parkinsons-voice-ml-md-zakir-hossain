PY ?= python

install:
	$(PY) -m pip install -e ".[dev,app]"

download:
	$(PY) -m parkinsons_voice_ml.cli download

validate:
	$(PY) -m parkinsons_voice_ml.cli validate

reproduce:
	$(PY) -m parkinsons_voice_ml.cli run-all

test:
	$(PY) -m compileall -q src app.py
	$(PY) -m pytest -q

app:
	$(PY) -m streamlit run app.py
