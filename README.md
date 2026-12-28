# Context Engineering Training

Three pamphlets and 15 notebooks about the text that you put in front of a language model: how to write it,
how to find it, what it costs, how to keep it true, and how to know that your change was an improvement.
Each pamphlet ends with an interview round for AI engineers and forward deployed engineers.

**Read online: [dcaponi.github.io/context-engineering-training](https://dcaponi.github.io/context-engineering-training/)**

| Pamphlet | Chapters | It ends with |
|---|---|---|
| **1. Prompts and Retrieval** | prompts · prompt caching and the KV cache · BM25 · RAG and RAGAS · hybrid search and reranking · fine-tuning and LoRA | the technical round |
| **2. Agentic Patterns** | tools, MCP and A2A · patterns · choosing a pattern · document extraction · a personal assistant | the system design round |
| **3. The Context Layer** | what it is · keep it true · what the industry builds · the brief and the proof · real products | the customer round |

Most chapters also contain a real case with its source: a bank that reversed 45 job cuts, a trading company that lost
460 million dollars in 45 minutes, scanners that changed the numbers in a table of costs.

You can read them in any order. The first page of each one says which chapters to read for your goal.
The interview rounds have 62 short questions, and each chapter has one or two longer ones with a folded discussion.

The **notebooks** are the workshop behind the text. Each lesson is a pair: a **prompt** notebook with guided `TODO`s
and tests, and a **solution** notebook that is complete and already executed.

**No API key, and no GPU is required.** The experiments use small open models on your own
computer. With 16 GB of memory it is comfortable. A GPU (Apple M series or CUDA) makes the
long notebooks faster.

---

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # installs everything into .venv
open book/index.html                      # the pamphlets, straight from the file system
uv run jupyter lab                        # then open 01_prompt_engineering/prompt.ipynb
```

- **Disk**: about 1.5 GB for the packages (more on Linux, where PyTorch includes CUDA), and
  about 5 GB for the models. They are downloaded at the first use.
- **Memory**: Qwen3 1.7B needs about 4 GB. On a small computer, use the smaller model:
  `CTX_MODEL=Qwen/Qwen3-0.6B uv run jupyter lab`. Your numbers will then differ from the text.
- **Time**: each answer of the model is stored in `data/llm_cache/`, so the second run of a
  cell takes seconds.

---

## What each notebook builds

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
| `15_inside_the_transformer` | a look at the KV cache of a real model, and a LoRA training with a proof | which tensors changed: with the freeze, and without it |

---

## The lab: data and projects

[`lab/`](lab/README.md) contains an invented game studio: a warehouse with 450,000 events (DuckDB, SQLite,
Parquet, CSV), the code of its app in two versions, a wiki with old pages, definitions and support tickets.

- **Build:** three briefs for your coding agent, and a referee with hidden questions.
- **Run:** the chapter "Real Products" loads the same data into real products: an MCP server and an open-source context layer on your
  computer, then MotherDuck, Hex, Omni, Databricks Free Edition, and DataBryte with a BigQuery sandbox.

```bash
make lab
uv run lab/kit.py a ~/my-ask
```

---

## The tablet edition

One PDF for each pamphlet, with pages of the size of the reMarkable 2 screen. In an interview round, all short questions
come first, and their answers follow. So you can write your own answer before you see ours.

```bash
uv run book/tablet.py           # writes dist/1-prompts-and-rag.pdf, 2-agents.pdf and 3-context-layer.pdf
```

It needs Google Chrome or Chromium to print the pages. `dist/` is not in git. To put the files
on the tablet, drag them into the reMarkable desktop app.

---

## How the numbers get into the text

The measurements are not typed by hand. A solution notebook calls
`record("ch03", ndcg=…)`, which writes `results/ch03.json`. A chapter contains
`{{ch03.ndcg:.3f}}`, and `book/build.py` fills it in. The build stops if a number is missing.
Chapter numbers are not typed either: a chapter says `Chapter [[rag]]`, and the script writes the number and the link.

Read the numbers with care. They come from **small** models, and many tests have only 24 to 60 questions, messages or invoices.
The mechanisms transfer to large models. The levels do not.

Some boxes show production code for paid models or for libraries that are not installed here.
The text says each time that the notebook does not run it.

## Change something

```bash
make notebooks      # notebooks_src/NN_*.py -> prompt.ipynb (and an empty solution)
make solutions      # execute all solutions and write results/ (two hours or more)
make book           # book/chapters/ + results/ -> the cover and three pages
make test           # links, questions, and the pages in jsdom
make lab            # the data of the invented studio
make tablet         # the three PDFs
```

Edit `notebooks_src/` and `book/chapters/`. The other files are generated. A prompt notebook with
uncommitted changes is never overwritten, because those changes are probably your work.

`.github/workflows/pages.yml` builds the pamphlets and publishes them to GitHub Pages at each push to
`main`. In a fork, first turn on **Settings → Pages → Source → GitHub Actions**. That page is public.

```
book/               the text of the three pamphlets, the build script, styles, widgets, tests, the tablet edition
ctx/                the shared code: model access, search, training, the Larkfield world
data/               the handbook, questions, tasks and labels (all written for this repository)
notebooks_src/      one source file per lesson for both notebooks
results/            the measured numbers
tools/              make_notebooks.py and show.py
```

## License

MIT for the code and the text. The data sets that the notebooks download have their own licenses,
and SciFact does not permit commercial use. See [LICENSE](LICENSE).
