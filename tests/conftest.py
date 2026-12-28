import os

# Set before the app is imported, so a local .env cannot switch tests to a real model.
os.environ["LLM_PROVIDER"] = "fake"
os.environ["SEARCH_BACKEND"] = "local"
os.environ["CONTENT_SAFETY"] = "auto"
