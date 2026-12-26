# The commands of this repository. `uv` is the only requirement.
.PHONY: notebooks solutions book test tablet lab

CHAPTERS = 01 02 03 04 05 06 07 08 09 11 12 10 13 14

notebooks:            ## make the prompt and solution notebooks from notebooks_src/, without a run
	uv run python tools/make_notebooks.py

solutions:            ## execute each solution notebook and write results/*.json (two hours or more, on an Apple M series GPU)
	for c in $(CHAPTERS); do uv run python tools/make_notebooks.py $$c --run || exit 1; done

book:                 ## make book/index.html from book/chapters/ and results/
	python3 book/build.py

test: book            ## check the fragments, and test the single-page app
	python3 book/build.py --check
	cd book/test && npm install --no-fund --no-audit && npm test

tablet:               ## make dist/context-engineering-by-hand.pdf for a reMarkable
	uv run book/tablet.py

lab:                  ## make lab/data/: the warehouse of the invented studio, in four formats
	uv run lab/make_data.py
