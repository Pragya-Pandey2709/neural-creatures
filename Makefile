# Neural Creatures. Python via uv (.venv), site is static files in web/.
PY := .venv/bin/python
PORT ?= 8790

.PHONY: setup test lint train eval export fixture serve parity bench pages all

setup:            ## create .venv with pinned deps
	uv sync

test:             ## Python unit tests (model, hash RNG, shader-maths transcription)
	$(PY) -m pytest -q

lint:
	.venv/bin/ruff check nca tests

train:            ## train the axolotl on MPS (resumable; ~2 h on a shared M1)
	$(PY) -u -m nca.train --out checkpoints/axolotl

export:           ## write web/models/axolotl.{json,bin}
	$(PY) -m nca.export --ckpt checkpoints/axolotl/model.pt --name axolotl

eval:             ## measured results -> results/axolotl/metrics.json + filmstrips
	$(PY) -m nca.evaluate --ckpt checkpoints/axolotl/model.pt --out results/axolotl

fixture:          ## regenerate the shader parity fixture from PyTorch
	$(PY) -m nca.fixture $(if $(wildcard checkpoints/axolotl/model.pt),--ckpt checkpoints/axolotl/model.pt) \
	  $(if $(wildcard checkpoints/m2v2b/m2v2b/model.pt),--genome-ckpt checkpoints/m2v2b/m2v2b/model.pt)

serve:            ## local static server for web/
	$(PY) -m http.server $(PORT) --bind 127.0.0.1 --directory web

parity:           ## open the WGSL-vs-PyTorch parity test in a WebGPU browser
	@echo "Run 'make serve' and open http://localhost:$(PORT)/test/parity.html"

bench:            ## open the GPU kernel benchmark (results: docs/ENGINEERING.md)
	@echo "Run 'make serve' and open http://localhost:$(PORT)/bench.html"

pages:            ## publish web/ (committed files only) to the gh-pages branch that GitHub Pages serves
	tree=$$(git rev-parse HEAD:web) && \
	parent=$$(git rev-parse -q --verify origin/gh-pages || true) && \
	commit=$$(git commit-tree $$tree $${parent:+-p $$parent} -m "Site from $$(git rev-parse --short HEAD)") && \
	git push origin $$commit:refs/heads/gh-pages

all: test lint
