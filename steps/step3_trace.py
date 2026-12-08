"""STEP 3 · Add a trace: print at the two doors, save trace.json.   (run: python step3_trace.py)

Door 1: after the model replies. Door 2: after the tool runs. Print at both and you see everything the agent ever knew.
"""
import json, os, re, subprocess, sys, time, urllib.request

MODEL = os.environ.get("AGENT_MODEL", "phi3:mini")

def llm(messages):
    req = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                                 json.dumps({"model": MODEL, "messages": messages}).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]

def run_python(code):
    open("_step.py", "w").write(code)
    p = subprocess.run([sys.executable, "_step.py"], capture_output=True, text=True, timeout=60)
    return (p.stdout + p.stderr).strip()[-1500:] or "(no output)"

RULES = ("You answer questions about data by writing Python. Each reply holds exactly one ```python block; "
         "I will run it and send back what it printed. pandas and numpy are installed. "
         "When you have the answer, reply with no code block, starting with ANSWER:.")

# NEW · print a labelled box
def trace(label, text):
    print(f"\n┌─ {label}\n" + "\n".join("│ " + line for line in text.strip().splitlines()) + "\n└" + "─" * 60)

def run_agent(task, max_steps=6):
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": task}]
    for step in range(max_steps):
        t0 = time.time()
        reply = llm(messages)
        messages.append({"role": "assistant", "content": reply})
        trace(f"step {step + 1} · MODEL ({time.time() - t0:.0f}s)", reply)   # NEW · door 1
        code = re.search(r"```(?:python|py)?\n(.*?)```", reply, re.S)
        if not code:
            break
        out = run_python(code.group(1))
        trace(f"step {step + 1} · TOOL OUTPUT", out)                      # NEW · door 2
        messages.append({"role": "user", "content": "OUTPUT:\n" + out})
    else:
        reply = None
    json.dump(messages, open("trace.json", "w"), indent=1)              # NEW · the whole conversation
    return reply

ABOUT = ("bites.csv has two columns, date and new_bites: daily reported zombie bites on campus for 120 days. "
         "Look at the data before computing anything. ")
while True:
    question = input("\nAsk about bites.csv (press Enter to stop): ").strip()
    if not question:
        break
    print("AGENT:", run_agent(ABOUT + question))
