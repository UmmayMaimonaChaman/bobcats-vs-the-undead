"""STEP 2 · Make it an agent: one tool, three rules, one loop.      (run: python step2_agent.py)

New (marked NEW): run_python, RULES, run_agent, and a prompt. The model never runs anything: it writes code, the loop runs it.
"""
import json, os, re, subprocess, sys, urllib.request

MODEL = os.environ.get("AGENT_MODEL", "phi3:mini")

def llm(messages):
    req = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                                 json.dumps({"model": MODEL, "messages": messages}).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]

# NEW · the one tool: run a piece of Python, hand back what it printed (errors included)
def run_python(code):
    open("_step.py", "w").write(code)
    p = subprocess.run([sys.executable, "_step.py"], capture_output=True, text=True, timeout=60)
    return (p.stdout + p.stderr).strip()[-1500:] or "(no output)"

# NEW · the rules, in English. A reply with a code block means "run this"; a reply without one is the answer.
RULES = ("You answer questions about data by writing Python. Each reply holds exactly one ```python block; "
         "I will run it and send back what it printed. pandas and numpy are installed. "
         "When you have the answer, reply with no code block, starting with ANSWER:.")

# NEW · the loop: decide, read, act, feed back
def run_agent(task, max_steps=6):
    messages = [{"role": "system", "content": RULES}, {"role": "user", "content": task}]
    for step in range(max_steps):
        reply = llm(messages)                                            # 1. the model decides
        messages.append({"role": "assistant", "content": reply})
        code = re.search(r"```(?:python|py)?\n(.*?)```", reply, re.S)    # 2. we read its decision
        if not code:
            return reply                                                 #    no code block: that is the answer
        out = run_python(code.group(1))                                  # 3. we act
        messages.append({"role": "user", "content": "OUTPUT:\n" + out})  # 4. the result goes back in
    return None                                                          # out of steps: no answer, not a guess

# NEW · ask it things
ABOUT = ("bites.csv has two columns, date and new_bites: daily reported zombie bites on campus for 120 days. "
         "Look at the data before computing anything. ")
while True:
    question = input("\nAsk about bites.csv (press Enter to stop): ").strip()
    if not question:
        break
    print("AGENT:", run_agent(ABOUT + question))
