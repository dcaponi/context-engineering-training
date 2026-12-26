# Brief A, short form

Build a command-line program that answers questions about our mobile game from the warehouse
`data/game.duckdb`. Information about the company is in `company/`. `known_cases.json` contains questions
with the correct answers. `null` means that the data has no answer.

`./ask "question"` prints one JSON object to stdout, and nothing else:

    {"status": "answered", "value": 123.4, "sql": "SELECT ...", "sources": ["..."], "context_version": "1"}
    {"status": "cannot_answer", "value": null, "sql": null, "reason": "..."}

- The variable `LAB_DB` contains the path of the database. The default is `data/game.duckdb`.
- `sql` is one SELECT that returns `value` as its only cell. A rate is a fraction between 0 and 1.
- The variable `LAB_LLM` contains a shell command. It reads a prompt from stdin and prints the reply of a
  language model. Use only this command to call a model.
- Several copies can run at the same time. One answer takes less than 120 seconds.
