PYTHON ?= python3
TEX = pdflatex
BIB = bibtex
SRC = paper
TEXFLAGS = -interaction=nonstopmode -halt-on-error

.PHONY: all figures experiments reproduce clean distclean

all: $(SRC).pdf

# Re-generate every figure from the bundled JSON artifacts in data/
figures:
	$(PYTHON) scripts/plot_all.py

# Re-run every experiment end-to-end (uses cached embeddings; pulls more if you've
# called 01_compute_embeddings.py with API keys configured)
experiments:
	$(PYTHON) scripts/02_headline_2x2.py
	$(PYTHON) scripts/03_dimensional_collapse.py
	$(PYTHON) scripts/04_encoder_zoo.py
	$(PYTHON) scripts/05_anchor_scaling.py
	$(PYTHON) scripts/06_pas_floor_ablation.py
	$(PYTHON) scripts/07_domain_holdout.py
	$(PYTHON) scripts/08_negative_control.py
	$(PYTHON) scripts/09_narrowing_dstar.py
	$(PYTHON) scripts/10_capability_convergence.py
	$(PYTHON) scripts/11_platonic_score.py

# Full reproduction: experiments + figures
reproduce:
	$(PYTHON) scripts/reproduce_all.py

$(SRC).pdf: $(SRC).tex references.bib
	$(TEX) $(TEXFLAGS) $(SRC)
	$(BIB) $(SRC) || true
	$(TEX) $(TEXFLAGS) $(SRC)
	$(TEX) $(TEXFLAGS) $(SRC)

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz

distclean: clean
	rm -f $(SRC).pdf
