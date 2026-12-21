.PHONY: install data test check-gold eval app

install:
	python -m pip install -e ".[dev,app]"

data:
	python -m scout_agent.etl --out data/scout.db

test:
	python -m pytest -q

check-gold:
	scout eval --check-gold

eval:
	scout eval --workers 4

app:
	streamlit run app/streamlit_app.py
