PYTHON ?= python3
IMAGE ?= ghcr.io/llm-d/kvpoold
# The image tag deploy/daemonset.yaml names, so a local build is the image the
# manifest pulls. ci-release.yaml publishes the same image tag from the git tag
# kvpoold-$(TAG).
TAG ?= v0.1.0

.PHONY: help test lint fmt docker-build manifests

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

test: ## Run the unit tests
	$(PYTHON) -m pytest tests/ -q

lint: ## Check lint and formatting
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

fmt: ## Fix lint and format the code
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

docker-build: ## Build the server's image, from this directory as the context
	docker build -f Dockerfile -t $(IMAGE):$(TAG) .

# kubeconform's default schema set has no OpenShift resources: it fails on the
# SecurityContextConstraints kind. So the Kubernetes manifests are checked
# against their schemas, and openshift-scc.yaml only for parsing and for the
# kinds it holds.
manifests: ## Check the deploy manifests: schemas, and the OpenShift file's kinds
	kubeconform -strict -summary -kubernetes-version 1.31.0 \
	  -ignore-filename-pattern 'openshift-scc\.yaml' deploy/
	$(PYTHON) -c "import yaml; \
	docs = [d for d in yaml.safe_load_all(open('deploy/openshift-scc.yaml')) if d]; \
	kinds = [d['kind'] for d in docs]; \
	assert kinds == ['SecurityContextConstraints', 'ClusterRole', 'RoleBinding'], kinds; \
	print('deploy/openshift-scc.yaml:', ', '.join(kinds))"
