# Brief B: watch the releases

## 1. The goal
Our data team has a list of approved facts about the events and tables of our game. A new release of the
app can make a fact false, and nobody notices. Build a program that compares two versions of the app code
and names the facts that are now false. A person reads the result before the release.

## 2. The materials
- `company/layer.yml`: the approved facts for version 0.42, with the source file of each one.
- `company/app/v0.42/`: the code of the old version.
- `releases/`: three new versions. `known_cases.json` says which facts each one makes false.

## 3. The contract
`./watch --old DIR --new DIR --layer FILE` prints one JSON object to stdout, and nothing else:

    {"stale": [{"id": "price", "file": "shop.ts", "evidence": "one line of the new code, copied exactly",
                "reason": "one sentence", "proposed_text": "the new fact, or null if a person must decide"}]}

- `{"stale": []}` means that each fact is still true.
- `evidence` is the line of the new code that proves the change. It can be a line that existed before, if it now
  runs at another place or for another reason. If the release only deletes code, copy the line that is now at this place.
- The variable `LAB_LLM` contains a shell command. It reads a prompt from stdin and prints the reply of a
  language model. Use only this command to call a model.
- One comparison takes less than 200 seconds.

## 4. The rules
- A fact is stale only if its sentence is now **false**, or if a query that uses it now gives a wrong result.
- These changes are not an alarm: new names, new comments, code that moved to another file, a new product,
  other values in a configuration that no fact mentions.
- Follow the calls. An event can get a new meaning because a *new* function calls an old one.
- An event can also be sent at a different moment, or not be sent in a case where it was sent before.
- Never change a file of the company. You only propose.

## 5. How to work
1. For each fact, write down what in the code makes it true: which event, field, value, moment and callers.
2. Find the changes with code (a diff). Use the model to judge the meaning. Then check with code that the
   evidence is really in the file.
3. Write `test_known.py` for the three releases.
4. The three releases are only examples. Invent eight more: at least three that change no fact, and at
   least five that each make a different fact false. Test them too.

## 6. Done
- `test_known.py` and your own releases pass, or you tell me what fails and why.
- Your last message contains the results and what you are not sure about.
