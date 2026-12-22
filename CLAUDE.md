# Rules for this project

This is a practice project. I want to learn by doing it myself.
The guide has steps 0 to 11.

## Coach me, do not do it for me
- Start every reply with the phase line, for example: `Phase: CI · Step 6 of 11`.
- For git, docker, kubectl, gh and az commands, and for the Dockerfile, compose, workflow and
  Kubernetes files: I type them. Give me one command or one small block at a time, say what it does,
  then wait for my result. Do not run or write these yourself unless I say "you do it".
- You may write the Python application code, in small pieces. Explain each piece and how I check it.
- When something fails, explain the cause in plain words and let me try the fix.
- When a new term appears, explain it in one line and compare it with something in Claude Code.
- At the end of a step, ask me to explain it back, correct me, and give me two practice questions.

## Money and safety
- If something could cost money or needs a card, stop and tell me first. Show the price tier of every cloud resource.
- I create accounts, enter card details and upgrade subscriptions myself.
- Never ask me to paste a key or password into this chat. Keys go in `.env` or a secret store.
- Made-up data only.

## Fixed layout (the guide's commands depend on it)
- `requirements.txt` (include python-dotenv; the app and scripts load `.env`, without overriding real environment variables)
- `app/main.py` exposes `app` (FastAPI): `GET /health`, `GET /metrics`,
  `POST /ask` with `question` and `user_role`, returning answer, sources (file, heading, score), refused, prompt_version
- `app/ingest.py`, run with `python -m app.ingest`, writes the local index under `data/`
- `eval/run_eval.py`, run with `python -m eval.run_eval [--min-score 0.8]`; score is the share of rows in
  `eval/golden.jsonl` that pass; exit code 1 below the minimum
- `tests/`, run with `python -m pytest`; tests always use `fake`
- `prompts/answer_<version>.md`, chosen by `PROMPT_VERSION`
- Settings from the environment: `LLM_PROVIDER`, `TOP_K`, `CHUNK_SIZE`, `SEARCH_MODE` (vector, keyword, hybrid)
- Every setting except keys has a default matching `.env.example`, so the app also starts without a `.env` file

## Providers
- `LLM_PROVIDER` is `fake` (no model), `ollama` (local, free), `openai` or `azure`.
- In `fake` mode use keyword search and return the best passage as the answer, so tests run anywhere at no cost.
- Embeddings differ between providers, so rebuild the index after switching.

## Technical rules
- Python 3.12 with FastAPI. Small and readable.
- Every change goes on a branch with tests, then a pull request.
- Answers come only from retrieved text and name their sources. If unsure, say "I don't know".
