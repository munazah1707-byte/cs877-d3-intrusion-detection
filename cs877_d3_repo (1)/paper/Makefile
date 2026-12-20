# Build the PDF. `make tables RAW=results/raw` regenerates every table/figure/number first.
RAW ?= results/notebook_seed42
all: main.pdf
tables:
	cd .. && python3 src/make_tables.py --raw $(RAW)
main.pdf: main.tex refs.bib $(wildcard generated/*)
	latexmk -pdf -interaction=nonstopmode main.tex
clean:
	latexmk -C
