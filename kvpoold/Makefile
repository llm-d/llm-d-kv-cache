PYTHON ?= python3
IMAGE ?= ghcr.io/llm-d/kvpoold
# The image tag deploy/daemonset.yaml names, so a local build is the image the
# manifest pulls. ci-release-kvpoold.yaml publishes the same image tag from
# the git tag kvpoold-$(TAG).
TAG ?= v0.2.0

# A test deployment of the working tree (docs/deployment.md, Testing a branch).
# DEV_IMAGE is a registry you can push to; DEV_REPO and DEV_REF are the GitHub
# repository and commit the engine installs the kvpoold package from, which
# default to origin and HEAD, so push the branch before `make dev-deploy`.
DEV_IMAGE ?=
DEV_TAG ?= dev-$(shell git rev-parse --short HEAD)
DEV_REPO ?= $(shell git remote get-url origin | sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$$##')
DEV_REF ?= $(shell git rev-parse HEAD)

.PHONY: help test lint fmt docker-build docker-push dev-image dev-deploy manifests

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

docker-push: ## Push the image docker-build built
	docker push $(IMAGE):$(TAG)

dev-image: ## Build and push the working tree's image to DEV_IMAGE:DEV_TAG
	@test -n "$(DEV_IMAGE)" || { echo "set DEV_IMAGE, e.g. DEV_IMAGE=quay.io/<you>/kvpoold"; exit 1; }
	$(MAKE) docker-build docker-push IMAGE=$(DEV_IMAGE) TAG=$(DEV_TAG)

# dev/kustomization.yaml reads its values from dev/dev.env, which git ignores.
dev-deploy: ## Apply deploy/ with the server from DEV_IMAGE:DEV_TAG and the engine's package from DEV_REPO at DEV_REF
	@test -n "$(DEV_IMAGE)" || { echo "set DEV_IMAGE, e.g. DEV_IMAGE=quay.io/<you>/kvpoold"; exit 1; }
	printf 'IMAGE=%s\nKVPOOLD_REPO=%s\nKVPOOLD_REF=%s\n' \
		"$(DEV_IMAGE):$(DEV_TAG)" "$(DEV_REPO)" "$(DEV_REF)" > dev/dev.env
	oc apply -k dev/

# kubeconform's default schema set has no OpenShift resources: it fails on the
# SecurityContextConstraints kind. So the kustomization's output is checked
# against its schemas, and openshift-scc.yaml only for parsing and for the
# kinds it holds.
manifests: ## Check the deploy manifests: schemas, and the OpenShift file's kinds
	kustomize build deploy/ | kubeconform -strict -summary -kubernetes-version 1.31.0 -
	$(PYTHON) -c "import yaml; \
	docs = [d for d in yaml.safe_load_all(open('deploy/openshift-scc.yaml')) if d]; \
	kinds = [d['kind'] for d in docs]; \
	assert kinds == ['SecurityContextConstraints', 'ClusterRole', 'RoleBinding'], kinds; \
	print('deploy/openshift-scc.yaml:', ', '.join(kinds))"
