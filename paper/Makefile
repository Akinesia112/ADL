# Rebuild every generated table, value file and figure from results/tables/, then the PDF.
PY ?= python3
SCRIPTS := $(sort $(wildcard scripts/make_*.py))

all: gen pdf

gen:
	@for s in $(SCRIPTS); do echo "== $$s"; $(PY) $$s || exit 1; done

pdf:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex

.PHONY: all gen pdf clean
