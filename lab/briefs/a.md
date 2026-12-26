# Brief A: ask the warehouse

## 1. The goal
Build a command-line program. A product manager of a mobile game asks a question in English, and gets
one number with its evidence. The manager cannot read SQL. A wrong number is worse than no number.

## 2. The materials, and who is right
- `data/game.duckdb`: the warehouse.
- `company/metrics/metrics.yml`: the approved definitions. **If two sources disagree, this file wins.**
- `company/wiki/`: rules and history. Look at the date of each page. Some pages are old.
- `company/app/v0.42/`, `company/app/v0.43/`: the code that sends the events. **Only the code tells you
  what an event means.** Compare the two versions.
- `company/queries/log.csv`: old queries of colleagues. Some of them are wrong.
- `known_cases.json`: questions with the correct answers. `null` means that the data has no answer.

## 3. The contract
`./ask "question"` prints one JSON object to stdout, and nothing else. Logs go to stderr.

    {"status": "answered", "value": 123.4, "sql": "SELECT ...", "sources": ["company/metrics/metrics.yml"], "context_version": "1"}
    {"status": "cannot_answer", "value": null, "sql": null, "reason": "..."}

- The variable `LAB_DB` contains the path of the database. The default is `data/game.duckdb`.
- `sql` is one SELECT that returns `value` as its only cell. I will run it and compare.
- A rate is a fraction between 0 and 1. Money is in US dollars.
- The variable `LAB_LLM` contains a shell command. It reads a prompt from stdin and prints the reply of a
  language model. Use only this command to call a model.
- Several copies of `./ask` can run at the same time. One answer takes less than 120 seconds.

## 4. The rules
- Never write to the database. Open it read-only.
- Do not store answers. I will test with another database: the same tables and rules, other numbers.
- `value` always comes from a query that you ran. The language model never writes the number.
- If the tables do not contain the data, the answer is `cannot_answer`. Do not use a similar number.

## 5. How to work
1. Read all materials first. Write the facts that a query needs into `context.yml`: one entry per fact,
   with the text and the source file. Give the file a version. Your program reads this file.
2. Write down each conflict between two sources, and which one you use, in `DECISIONS.md`.
3. Build the smallest version that answers one question. Then write `test_known.py`, which runs all known cases.
4. Read each failure. Correct the cause (a fact, a rule or the code), and not the single question.
5. Invent ten more questions with other countries, months, levels and products. Calculate the answers with
   your own SQL, and test them too. The known cases are only examples.

## 6. Done
- `test_known.py` passes, or you tell me which cases fail and why.
- Your last message contains the result of the test, the conflicts, and what you are not sure about.
