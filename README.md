# Context Engineering Training

A hands-on curriculum about the text that you put in front of a language model: how to
write it, how to find it, what it costs, and how to know that your change was an
improvement. It covers prompts, prompt caching, BM25, RAG, reranking, fine-tuning, LoRA,
tool calls, MCP, A2A and agent patterns, two complete projects, and the
context layer that keeps the facts of a company correct. At the end, your own AI builds three
products from a brief, and a referee tests them.

**Read the book online: [dcaponi.github.io/context-engineering-training](https://dcaponi.github.io/context-engineering-training/)**

Two halves that are meant to be used together:

- **The notebooks**: fourteen lessons. Each one is a pair: a **prompt** notebook with guided
  `TODO`s and tests, and a **solution** notebook that is complete and already executed.
- **The book**: a companion that you keep open next to the notebooks. It explains the
  mechanisms, has interactive figures, and sets pencil-and-paper exercises with worked
  solutions. Each chapter also has a question of a job interview, with a discussion.
  A second edition for the reMarkable 2 has space to write under each question.

**No API key, and no GPU is required.** The experiments use small open models on your own
computer. With 16 GB of memory it is comfortable. A GPU (Apple M series or CUDA) makes the
long notebooks faster.

---

## It is an anthology

You can open most chapters alone. But the order has a reason, and each part answers the
question that the part before it leaves open.

| Part | Chapters |
|---|---|
| **I. Prompt** | 01 Prompt engineering · 02 Prompt caching |
| **II. Retrieve** | 03 BM25 · 04 RAG and RAGAS · 05 Hybrid search and reranking |
| **III. Adapt** | 06 Fine-tuning · 07 LoRA and QLoRA |
| **IV. Act** | 08 Tool calls, MCP and A2A · 09 Agentic patterns |
| **V. Decide and build** | 10 Choosing the right pattern · 11 Document extraction · 12 A personal assistant |
| **VI. Maintain** | 13 The context layer |
| **VII. Practice** | 14 The brief and the proof: build with your AI · 15 Real products on the same data |

### Which chapters first?

| Your goal | Read in this order |
|---|---|
| Write better prompts | 01 → 02 → 10 |
| Answer questions about our documents | 01 → 03 → 04 → 05 |
| Decrease the model bill | 02 → 10 → 06 |
| Decide if we must train a model | 01 → 06 → 07 → 10 |
| Build an agent | 01 → 08 → 09 → 12 |
| Answer questions about a data warehouse | 01 → 08 → 13 |
| Let an AI write the code, and know if it works | 01 → 14 |
| Select a data assistant | 13 → 15 |
| Process invoices, forms or contracts | 01 → 09 → 11 |
| Select an architecture this week | 10, and then the chapters that it names |

The hard dependencies are 03 → 04 → 05, 06 → 07, and 08 → 09 → 11 and 12. Chapter 13 needs only 01 and 08.
Chapter 14 needs 01, and 15 needs 13.

---

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # installs everything into .venv
open book/index.html                      # the book, straight from the file system
uv run jupyter lab                        # then open 01_prompt_engineering/prompt.ipynb
```

- **Disk**: about 1.5 GB for the packages (more on Linux, where PyTorch includes CUDA), and
  about 5 GB for the models. They are downloaded at the first use.
- **Memory**: Qwen3 1.7B needs about 4 GB. On a small computer, use the smaller model:
  `CTX_MODEL=Qwen/Qwen3-0.6B uv run jupyter lab`. Your numbers will then differ from the book.
- **Time**: each answer of the model is stored in `data/llm_cache/`, so the second run of a
  cell takes seconds.

---

## What each chapter builds

| Notebook | You build | And you measure |
|---|---|---|
| `01_prompt_engineering` | a test harness, five versions of one prompt, constrained decoding | if a difference is real or noise; if "think step by step" helps |
| `02_prompt_caching` | a prefix cache for a real model, and a price calculator | the time that the cache saves; which edits destroy it |
| `03_bm25` | a tokenizer, an inverted index, the formula, nDCG | your score against the published one; what each part of the formula is worth |
| `04_rag_and_ragas` | embeddings, chunks, a pipeline that can refuse, the four RAGAS metrics | the error of the judge; which metric notices which fault |
| `05_hybrid_search_reranking` | two fusions and a reranker | an interval for each step, the ceiling, the latency |
| `06_fine_tuning` | a masked example, a training loop, the DPO loss | data size; facts in the weights; what the model forgets |
| `07_lora_and_qlora` | a LoRA layer, a merge, NF4, QLoRA | the rank, the 4-bit error, the agreement with `peft` |
| `08_tools_mcp_a2a` | a tool loop, an MCP server and client, an A2A agent | descriptions, errors, long tool lists, an attack through a tool |
| `09_agentic_patterns` | seven patterns for one job, a router, an orchestrator | accuracy, calls and tokens of each |
| `10_choosing_a_pattern` | five small calculations and a decision function | price per correct answer, break-even points, a cascade |
| `11_document_extraction` | from PDF to a payment decision | complete documents, coverage and precision |
| `12_personal_assistant` | an agenda, an interpreter, a policy, a log with undo | unsafe actions against needless questions |
| `13_the_context_layer` | a semantic layer, a query inspection, detectors for old data and old code, a release gate, a compiled layer with versions | the value of each fact, against a placebo; what a changed meaning breaks |
| `14_the_brief_and_the_proof` | correct answers from sources that disagree, a judge, bad products that test the judge | what each test is worth, and the chance to pass by luck |

---

## The lab: data and projects

[`lab/`](lab/README.md) contains an invented game studio: a warehouse with 450,000 events (DuckDB, SQLite,
Parquet, CSV), the code of its app in two versions, a wiki with old pages, definitions and support tickets.

- **Build:** three briefs for your coding agent, and a referee with hidden cases.
- **Run:** Chapter 15 loads the same data into real products: an MCP server and an open-source context layer on your
  computer, then MotherDuck, Hex, Omni, Databricks Free Edition, and DataBryte with a BigQuery sandbox.

```bash
make lab
uv run lab/kit.py a ~/my-ask
```

---

## The tablet edition

The same book for a pen: the page has the size of the reMarkable 2 screen, each exercise has
space to write, and the worked answers are at the end of each chapter, with links both ways.

```bash
uv run book/tablet.py           # writes dist/context-engineering-by-hand.pdf
```

It needs Google Chrome or Chromium to print the pages. `dist/` is not in git. To put the file
on the tablet, use one of these:

- Drag the PDF into the reMarkable desktop app.
- Connect the cable, turn on **Settings → Storage → USB web interface**, open
  <http://10.11.99.1>, and drop the file there. From a shell:
  `curl -F "file=@dist/context-engineering-by-hand.pdf;type=application/pdf" http://10.11.99.1/upload`

It is a PDF and not an EPUB, because a change of the text size moves the text of an EPUB. Your
ink would then no longer be next to the question.

---

## How the numbers get into the book

The measurements in the book are not typed by hand. A solution notebook calls
`record("ch03", ndcg=…)`, which writes `results/ch03.json`. A chapter contains
`{{ch03.ndcg:.3f}}`, and `book/build.py` fills it in. The build stops if a number is missing.

Read the numbers with care. They come from **small** models, and many tests have 24 to 60 cases.
The mechanisms transfer to large models. The levels do not.

Some boxes show production code for paid models or for libraries that are not installed here.
The text says each time that the notebook does not run it.

## Change something

```bash
make notebooks      # notebooks_src/NN_*.py -> prompt.ipynb (and an empty solution)
make solutions      # execute all solutions and write results/ (two hours or more)
make book           # book/chapters/ + results/ -> book/index.html
make test           # cross-references, exercises, and the single-page app in jsdom
make lab            # the data of the invented studio
make tablet         # the PDF
```

Edit `notebooks_src/` and `book/chapters/`, and not the generated files. A prompt notebook with
uncommitted changes is never overwritten, because those changes are probably your work.

`.github/workflows/pages.yml` builds the book and publishes it to GitHub Pages at each push to
`main`. In a fork, first turn on **Settings → Pages → Source → GitHub Actions**. That page is public.

```
book/               chapters, the build script, styles, widgets, tests, the tablet edition
ctx/                the shared code: model access, search, training, the Larkfield world
data/               the handbook, questions, tasks and labels (all written for this repository)
notebooks_src/      one source file per chapter for both notebooks
results/            the measured numbers
tools/              make_notebooks.py and show.py
```

## License

MIT for the code and the text. The data sets that the notebooks download have their own licenses,
and SciFact does not permit commercial use. See [LICENSE](LICENSE).
