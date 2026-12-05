# Build everything from the raw data: figures, tables, numbers and all PDFs.
#   make test      unit tests
#   make data      run E1-E4 (about 3 hours on 4 CPU cores)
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

TITLE = What Tokenizers Count - The Spectrum of Byte-Pair Encoding
TITLE_ZH = 分词器在数什么 - 字节对编码的谱

.PHONY: all test data figures pdf release deliverables clean

all: figures pdf release deliverables

test:
	cd code && $(PY) -m pytest -q tests

data:
	cd code && $(PY) experiments/e1_exhaustive.py
	cd code && $(PY) experiments/e1e_languages.py
	cd code && $(PY) experiments/e1f_moduli.py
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

# final files under their titles, with checksums
deliverables:
	mkdir -p deliverables
	cp paper/main.pdf "deliverables/$(TITLE).pdf"
	cp paper/submission.pdf "deliverables/$(TITLE) (with Appendix).pdf"
	cp supplement/supplement.pdf "deliverables/$(TITLE) (Supplementary Material).pdf"
	cp docs/process.pdf "deliverables/$(TITLE_ZH)（研究问题、证明与实验记录）.pdf"
	cp docs/nextsteps.pdf "deliverables/$(TITLE_ZH)（复现与投稿手册）.pdf"
	cp release/tokcount-code-data.zip "deliverables/$(TITLE) (Code and Data).zip"
	cd deliverables && sha256sum *.pdf *.zip > MANIFEST.sha256

clean:
	cd paper && latexmk -C main.tex && latexmk -C submission.tex
	cd supplement && latexmk -C supplement.tex
	cd docs && latexmk -C process.tex && latexmk -C nextsteps.tex
