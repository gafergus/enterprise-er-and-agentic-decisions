.PHONY: test eval ablation compile-config demo-mcp serve-api serve-mcp

PYTHON ?= .venv/bin/python

test:
	$(PYTHON) -m pytest -v

compile-config:
	$(PYTHON) -m enterprise_er.offline_compiler --output config/er_config.yaml

eval:
	$(PYTHON) -m enterprise_er.evals --mode progressive

ablation:
	$(PYTHON) -m enterprise_er.evals --mode ablation

demo-mcp:
	$(PYTHON) -m enterprise_er.mcp_system_demo

serve-api:
	$(PYTHON) -m uvicorn enterprise_er.api:app --host 127.0.0.1 --port 8000

serve-web: serve-api

serve-mcp:
	$(PYTHON) -m enterprise_er.mcp_server
