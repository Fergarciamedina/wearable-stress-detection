PYTHON ?= python3

.PHONY: install test audit train context figures demo act-evaluate

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover tests

audit:
	$(PYTHON) -m research.benchmark.data_audit

train:
	$(PYTHON) -m research.benchmark.run_experiments

context:
	$(PYTHON) -m research.run_research_experiments

figures:
	$(PYTHON) -m research.benchmark.generate_figures

demo:
	$(PYTHON) -m streamlit run src/act/dashboard.py --server.address=127.0.0.1 --browser.gatherUsageStats=false

act-evaluate:
	$(PYTHON) -m research.benchmark.run_act_eval
