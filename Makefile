# Build everything from the raw data: figures, tables, numbers and all PDFs.
#   make test      unit tests
#   make data      run E1-E4 (2-3 hours on 4 CPU cores)
#   make figures   figures/tables/numbers from code/data -> paper/generated, supplement/generated
#   make pdf       paper (main.pdf), paper + appendix (submission.pdf), supplement, notes
#   make release   code + data bundle in release/
PY ?= python3
PAPER_ENGINE ?= $(if $(shell command -v latexmk),latexmk,tectonic)
ifeq ($(PAPER_ENGINE),tectonic)
PDFLATEX = tectonic --keep-intermediates --keep-logs $(TECTONIC_FLAGS)
XELATEX = $(PDFLATEX)
else
PDFLATEX = latexmk -pdf -interaction=nonstopmode -halt-on-error
XELATEX = latexmk -xelatex -interaction=nonstopmode -halt-on-error
endif

.PHONY: all test data figures pdf release clean

all: figures pdf release

test:
	cd code && $(PY) -m pytest -q tests

data:
	cd code && $(PY) experiments/e1_exhaustive.py
	cd code && $(PY) experiments/e1e_languages.py
	cd code && $(PY) experiments/e2_production.py
	cd code && $(PY) experiments/e2b_semantics.py
	cd code && $(PY) experiments/e2c_monotone.py
	cd code && $(PY) experiments/e3_probe.py
	cd code && $(PY) experiments/e4_train.py

figures:
	cd code && $(PY) figures/make_figures.py
	mkdir -p paper/generated supplement/generated
	cp code/figures/out/* paper/generated/
	cp code/figures/out/* supplement/generated/
	cd code/figures && $(PDFLATEX) preview.tex

pdf: figures
	cd paper && $(PDFLATEX) main.tex
	cd supplement && $(PDFLATEX) supplement.tex
	cd paper && $(PDFLATEX) main.tex
	cd paper && $(PDFLATEX) submission.tex
	cd docs && $(XELATEX) process.tex
	cd docs && $(XELATEX) nextsteps.tex

release: figures
	$(PY) code/tools/make_release.py

clean:
	cd paper && latexmk -C main.tex && latexmk -C submission.tex
	cd supplement && latexmk -C supplement.tex
	cd docs && latexmk -C process.tex && latexmk -C nextsteps.tex
