# Disable all built in rules
.SUFFIXES:
MAKEFLAGS += --no-builtin-rules

# Allow bash syntax
SHELL := /bin/bash

test ::
	OMP_NUM_THREADS=1 uv run pytest tests -n 8 --dist worksteal


venv ::
	@if ! command -v uv &> /dev/null; then \
		echo "Installing uv..."; \
		curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1 || { echo "Error: Failed to install uv"; exit 1; }; \
		echo "uv installed successfully"; \
	fi
	@if [ ! -d .venv ]; then \
		echo "Creating virtual environment..."; \
		uv venv > /dev/null 2>&1 || { echo "Error: Failed to create venv"; exit 1; }; \
		echo "Virtual environment created"; \
	fi

compile :: venv
	@./tools/check_compile.sh
	@uv pip uninstall . > /dev/null 2>&1 || true
	@echo "Installing package..."
	@rm -rf build dist src/*.egg-info
	@rm -f ./src/ember/fortran.*.so ./src/ember/_meshfort.*.so ./src/ember/_implicit_kernels.*.so ./src/ember/_march_kernels.*.so ./src/ember/_visc_kernels.*.so ./src/ember/_cells_kernels.*.so ./src/ember/_transport_kernels.*.so
	@uv pip install -e . --force-reinstall > /dev/null  || { echo "Error: Package installation failed"; exit 1; }
	@echo "Package installed successfully"

docs ::
	uv run sphinx-build -W -b html docs docs/_build/html

# Every example at once, each on one thread: joblib would otherwise share the
# cores out among its workers. To rerun examples that have not changed, add
# O='-D sphinx_gallery_conf.run_stale_examples=True'
docs-full ::
	OMP_NUM_THREADS=1 uv run sphinx-build -W -b html -j 10 -D sphinx_gallery_conf.filename_pattern='.*\.py' $(O) docs docs/_build/html

docs-clean ::
	rm -rf docs/_build
