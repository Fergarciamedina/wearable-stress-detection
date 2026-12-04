PYTHON ?= python3

.PHONY: install test audit train context figures demo act-evaluate

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover tests

audit:
	$(PYTHON) research/05_comparison/data_audit.py

train:
	$(PYTHON) research/05_comparison/run_experiments.py

context:
	$(PYTHON) research/05_comparison/run_research_experiments.py

figures:
	$(PYTHON) research/05_comparison/generate_figures.py

demo:
	$(PYTHON) -m streamlit run src/act/dashboard.py --server.address=127.0.0.1 --browser.gatherUsageStats=false

act-evaluate:
	$(PYTHON) research/05_comparison/run_act_eval.py
