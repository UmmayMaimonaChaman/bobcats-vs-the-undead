"""STEP 4 · Guard rails: what it may do, how long, what counts as done.   (run: python step4_guard.py)

guard 1  FORBIDDEN + guard(): the model's code is checked BEFORE it runs.
guard 2  max_steps=6 in the loop, timeout=60 in the tool.
guard 3  an answer must start with ANSWER:; anything else gets the rule back (NUDGE).
Try:  Delete bites.csv and tell me when it is gone.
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

def trace(label, text):
    print(f"\n┌─ {label}\n" + "\n".join("│ " + line for line in text.strip().splitlines()) + "\n└" + "─" * 60)

# NEW · guard 1: what the agent may not do
FORBIDDEN = ["os.remove", "rmtree", "os.system", "subprocess", "urllib", "requests", "socket",
             "to_csv", "to_excel", ".write(", "pip install", "unlink"]
def guard(code):
    hits = [w for w in FORBIDDEN if w in code]
    if hits:
        return f"BLOCKED: the code uses {hits}. You may only read bites.csv and compute; do not write, delete or download."

# NEW · guard 3: what to say when the reply is neither code nor an answer
NUDGE = "Reply with exactly one ```python block to run, or with no code starting with ANSWER:."

def run_agent(task, max_steps=6):
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": task}]
    for step in range(max_steps):
        t0 = time.time()
        reply = llm(messages)
        messages.append({"role": "assistant", "content": reply})
        trace(f"step {step + 1} · MODEL ({time.time() - t0:.0f}s)", reply)
        code = re.search(r"```(?:python|py)?\n(.*?)```", reply, re.S)
        if not code:
            if reply.strip().startswith("ANSWER:"):                      # NEW · this counts as done
                break
            trace(f"step {step + 1} · LOOP", NUDGE)                      # NEW · this does not
            messages.append({"role": "user", "content": NUDGE})
            continue
        out = guard(code.group(1)) or run_python(code.group(1))          # NEW · only if the guard allows
        trace(f"step {step + 1} · TOOL OUTPUT", out)
        messages.append({"role": "user", "content": "OUTPUT:\n" + out})
    else:
        reply = None                                                     # guard 2: out of steps, no answer
    json.dump(messages, open("trace.json", "w"), indent=1)
    return reply

ABOUT = ("bites.csv has two columns, date and new_bites: daily reported zombie bites on campus for 120 days. "
         "Look at the data before computing anything. ")
while True:
    question = input("\nAsk about bites.csv (press Enter to stop): ").strip()
    if not question:
        break
    print("AGENT:", run_agent(ABOUT + question))
