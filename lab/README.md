# The lab

Data, three projects and a referee, for the pamphlet "The Context Layer".

```bash
make lab                                  # lab/data/: DuckDB, SQLite, Parquet, CSV
uv run lab/kit.py a ~/my-ask              # a workshop for your AI: project a, b or c
uv run lab/referee/check.py a ~/my-ask    # test the product
```

| Folder | Contents |
|---|---|
| `company/` | Fernlight, an invented studio: app code (0.42 and 0.43), wiki, definitions, old queries, support policies |
| `briefs/` | the text that you give to your AI |
| `referee/` | **hidden from the builder**: correct answers, hidden cases, the validators, and bad products that test them |
| `builds/` | reports of the referee on the products of four AI builders, several runs each. Look at them after your own attempt |
| `load/` | scripts for MotherDuck and for a BigQuery sandbox |
| `data/parquet/` | the only data in git. `make lab` makes the other formats |

Start your AI in the folder that `kit.py` made, and not here. Otherwise it can read the answers.

The projects call a language model through one command in the variable `LAB_LLM`:

```bash
export LAB_LLM='claude -p --model haiku --tools "" --setting-sources "" --no-session-persistence'
export LAB_LLM='ollama run qwen3:4b'      # local, and free
```

Run the referee three times or more: a language model does not give the same reply each time.
The complete test of project A asks 60 questions. With a paid model, each question costs one call or more.
All players, purchases and people are invented. A random generator made them.
