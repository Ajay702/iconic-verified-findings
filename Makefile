PY ?= python3
ENGINE = PYTHONPATH=engine $(PY) -m flagcap

.PHONY: test train evaluate gate report check all

test:
	$(PY) -m unittest discover -s tests

train:        ## retrain all models from ContractNLI train (about 2.5 min)
	$(ENGINE) train

evaluate:     ## 200 random calibration/test splits
	$(ENGINE) evaluate

gate:         ## fail if the real false-flag rate exceeds alpha
	$(ENGINE) gate

report:       ## export web/src/data/report.json
	$(ENGINE) report

check: test evaluate gate   ## the CI gate: unit tests + re-run evaluation + guarantee check
	npm run build

all: train evaluate gate report
	npm run build
