# Bank policy assistant (practice project)

A small assistant that answers staff questions from policy documents and shows its sources.
The bank, "Harbour Demo Bank", and every policy here are made up. Never add real bank, employer or customer data.

## Start
1. Open a terminal in this folder and run `claude`.
2. Say "I am at step 0" and follow the step-by-step guide. You type the commands; Claude Code coaches.

## What is here
- `CLAUDE.md`: the rules Claude Code follows in this project
- `policies/`: the made-up documents the assistant answers from
- `eval/golden.jsonl`: questions with the expected source and fact
- `eval/attacks/`: things the assistant must resist
- `.env.example`: settings; copy to `.env`, which is never committed
- `prompts/`: the answering prompt, one file per version
