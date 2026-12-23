# LatentBridge — Comandos de DX (CPU-only & Reprodução)
SHELL := /usr/bin/env bash
PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
RUFF ?= $(shell command -v ruff 2>/dev/null || ([ -x .venv/bin/ruff ] && echo .venv/bin/ruff) || echo ruff)
DATA_ROOT ?= .

.DEFAULT_GOAL := help
.PHONY: help setup demo test lint figures audit

help: ## Mostra todos os comandos disponíveis
	@echo "LatentBridge — Alvos disponíveis:"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-12s %s\n", $$1, $$2}'

setup: ## Instala engine/ e benchmarks/ em modo editável com dependências [dev] (apenas CPU)
	$(PYTHON) -m pip install -e ".[dev]"
	@echo ""
	@echo "Instalação CPU concluída! Para GPU NVIDIA RTX 5090 (sm_120), use:"
	@echo "  bash benchmarks/scripts/setup_rtx5090.sh"

demo: ## Quickstart 100% CPU (< 5s): Cross-Attention vs MLP-Pool, K=32->4, alpha=0 e métricas auditadas
	PYTHONPATH=engine:benchmarks $(PYTHON) examples/01_bridge_quickstart.py
	PYTHONPATH=engine:benchmarks $(PYTHON) examples/02_explore_metrics.py --section summary

test: ## Executa a suíte completa de testes unitários offline em CPU
	PYTHONPATH=engine:benchmarks $(PYTHON) -m pytest tests/unit/ -v

lint: ## Executa verificação estática e ordenação de imports com Ruff
	$(RUFF) check engine benchmarks examples tests

figures: ## Regenera a figura de arquitetura (e figuras do artigo se DATA_ROOT/outputs existir)
	PYTHONPATH=engine:benchmarks $(PYTHON) benchmarks/scripts/generate_architecture_figure.py
	@if [ -d "$(DATA_ROOT)/outputs/libero_goal_gen_v1" ]; then \
		PYTHONPATH=engine:benchmarks $(PYTHON) benchmarks/scripts/generate_paper_figures.py --lang both; \
	else \
		echo "[figures] Nota: outputs/ bruto não encontrado em DATA_ROOT=$(DATA_ROOT)."; \
		echo "[figures] As 8 figuras auditadas já estão disponíveis em results/figures/."; \
	fi

audit: ## Valida relatórios JSON auditados (ou reexecuta auditoria completa se DATA_ROOT/outputs existir)
	@if [ -d "$(DATA_ROOT)/outputs/libero_goal_gen_v1" ] && [ -d "$(DATA_ROOT)/checkpoints" ]; then \
		PYTHONPATH=engine:benchmarks $(PYTHON) benchmarks/scripts/audit_paper_facts.py; \
	else \
		PYTHONPATH=engine:benchmarks $(PYTHON) examples/02_explore_metrics.py --section all --verify-only; \
	fi
