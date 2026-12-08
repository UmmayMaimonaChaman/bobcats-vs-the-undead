"""STEP 1 · Talk to a language model on your own laptop.          (run: python step1_model.py)

A language model is a function: a conversation goes in, the next message comes out. No eyes, no hands.
"""
import json, os, urllib.request

MODEL = os.environ.get("AGENT_MODEL", "phi3:mini")      # any name from `ollama list`

def llm(messages):
    """Send the conversation to the model running on this laptop; return its reply as text."""
    req = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                                 json.dumps({"model": MODEL, "messages": messages}).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]

# 1. It talks.
print("A:", llm([{"role": "user", "content": "Say hello in one sentence."}]), "\n")

# 2. It cannot see your files.
print("B:", llm([{"role": "user", "content":
      "The file bites.csv in this folder has daily zombie bites on campus for 120 days. On which day of the week are zombies most active?"}]), "\n")

# 3. It can read what you paste, but it cannot compute over many rows reliably.
rows = open("bites.csv").read().splitlines()
print("C:", llm([{"role": "user", "content":
      "Here are the first ten rows of bites.csv:\n" + "\n".join(rows[:11]) + "\nWhat is the total of these ten numbers? Show the arithmetic."}]))
print("\nLesson: a model has no eyes and no hands. To work on data it needs a tool, and a loop that runs it.")
