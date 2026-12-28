"""An OpenAI model that decides when to call our API as a tool: python agent.py "question"

Start the API first: LLM_PROVIDER=openai uvicorn app.main:app
"""

import json
import sys
import urllib.error
import urllib.request

from app import config, openai_client
from app.guardrails import mask

API_URL = "http://localhost:8000/ask"
# The code decides the role, never the model, or it could talk its way into credit files
USER_ROLE = "staff"
MAX_ROUNDS = 5

INSTRUCTIONS = (
    "You help bank staff. For any question about bank policy, use the ask_policy_assistant tool "
    "and answer only from what it returns, naming the source. If it says it does not know, say so."
)

TOOL = {
    "type": "function",
    "function": {
        "name": "ask_policy_assistant",
        "description": "Look up an answer in the bank's policy documents.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "The policy question"}},
            "required": ["question"],
        },
    },
}


def ask_policy_assistant(question: str) -> str:
    """The tool itself: a POST to our own REST API."""
    request = urllib.request.Request(
        API_URL,
        data=json.dumps({"question": question, "user_role": USER_ROLE}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read().decode()
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot call {API_URL} ({error}). Is uvicorn running?") from error


def run(question: str) -> str:
    """Let the model call the tool until it is ready to answer."""
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": mask(question)},
    ]
    for _ in range(MAX_ROUNDS):
        body = {
            "model": config.OPENAI_CHAT_MODEL,
            "messages": messages,
            "tools": [TOOL],
            "reasoning_effort": "none",  # needed for tools on this endpoint
        }
        message = openai_client.post("/chat/completions", body)["choices"][0]["message"]
        calls = message.get("tool_calls")
        if not calls:
            return message["content"]
        messages.append(message)
        for call in calls:
            asked = json.loads(call["function"]["arguments"])["question"]
            print(f"TOOL CALL: ask_policy_assistant({asked!r})")
            result = ask_policy_assistant(asked)
            print(f"TOOL RESULT: {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    raise RuntimeError("The model kept calling the tool and never answered")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python agent.py "question"')
    try:
        print(f"ANSWER: {run(sys.argv[1])}")
    except RuntimeError as error:
        sys.exit(f"Could not run: {error}")


if __name__ == "__main__":
    main()
