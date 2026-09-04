# RecoverIQ — developer tasks.
#
#   make setup      install runtime + dev dependencies
#   make all        run the full pipeline (eval -> explain -> safety -> dashboard)
#   make agent      run the agentic execution layer end to end
#   make test       run the test suite
#   make app        launch the Streamlit dashboard
#   make clean      remove generated artifacts
.PHONY: setup install eval explain safety dashboard agent all app test lint clean help

PY ?= python

help:
	@echo "RecoverIQ targets:"
	@echo "  setup      install runtime + dev dependencies"
	@echo "  eval       Stage 2 — metrics + charts (evaluate.py)"
	@echo "  explain    Stage 3 — AI explanations (explain.py)"
	@echo "  safety     Stage 5 — safety + audit trail (safety_demo.py)"
	@echo "  dashboard  Stage 4 — standalone HTML dashboard (build_dashboard.py)"
	@echo "  agent      Agent layer — end-to-end execution (agent_demo.py)"
	@echo "  all        run eval + explain + safety + dashboard, in order"
	@echo "  app        launch the Streamlit control room"
	@echo "  test       run the pytest suite"
	@echo "  clean      delete generated artifacts"

setup install:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

eval:
	$(PY) evaluate.py

explain:
	$(PY) explain.py

safety:
	$(PY) safety_demo.py

dashboard:
	$(PY) build_dashboard.py

agent:
	$(PY) agent_demo.py

all: eval explain safety dashboard agent
	@echo "All artifacts generated in data/ and results/."

app:
	streamlit run app.py

test:
	$(PY) -m pytest -q

clean:
	rm -f data/*.csv results/*.png results/*.csv results/*.json results/*.html \
	      results/agent_trace.md
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
	@echo "Cleaned generated artifacts and caches."
