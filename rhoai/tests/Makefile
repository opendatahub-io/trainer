.PHONY: unit-test
unit-test: ## Run support package and notebook fixture unit tests.
	go test ./common/...
	python3 -m pytest -q trainer/resources/

.PHONY: sync-agents-config
sync-agents-config: ## Sync AI agent skills and rules from ai/ to .claude/ and .cursor/
	@uv run ./hack/sync_agents_config.py

.PHONY: verify-agents-config
verify-agents-config: ## Verify AI agent config is in sync with ai/
	@./hack/verify-agents-config.sh
