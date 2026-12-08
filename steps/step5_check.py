"""STEP 5 · Check it against something that is not the agent.          (run: python step5_check.py)

New (marked NEW): a few lines of pandas at the end, written by hand, BEFORE you believe the agent.
Non-interactive:  python step5_check.py "Which day of the week has the most bites?"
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

FORBIDDEN = ["os.remove", "rmtree", "os.system", "subprocess", "urllib", "requests", "socket",
             "to_csv", "to_excel", ".write(", "pip install", "unlink"]
def guard(code):
    hits = [w for w in FORBIDDEN if w in code]
    if hits:
        return f"BLOCKED: the code uses {hits}. You may only read bites.csv and compute; do not write, delete or download."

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
            if reply.strip().startswith("ANSWER:"):
                break
            trace(f"step {step + 1} · LOOP", NUDGE)
            messages.append({"role": "user", "content": NUDGE})
            continue
        out = guard(code.group(1)) or run_python(code.group(1))
        trace(f"step {step + 1} · TOOL OUTPUT", out)
        messages.append({"role": "user", "content": "OUTPUT:\n" + out})
    else:
        reply = None
    json.dump(messages, open("trace.json", "w"), indent=1)
    return reply

ABOUT = ("bites.csv has two columns, date and new_bites: daily reported zombie bites on campus for 120 days. "
         "Look at the data before computing anything. ")
questions = sys.argv[1:] or iter(lambda: input("\nAsk about bites.csv (press Enter to stop): ").strip(), "")
for question in questions:
    print("AGENT:", run_agent(ABOUT + question))

# NEW · the check, written by hand, before you believe anything the agent said
import pandas as pd
df = pd.read_csv("bites.csv", parse_dates=["date"]).dropna()
busiest = df.loc[df.new_bites.idxmax()]
by_day = df.groupby(df.date.dt.day_name()).new_bites.mean().round(0)
weekly = df.set_index("date").new_bites.asfreq("D").interpolate().rolling(7, center=True).mean()
print(f"\nCHECK: total = {int(df.new_bites.sum())} over {len(df)} reported days ({120 - len(df)} blank); "
      f"busiest raw day = {busiest.date.date()} ({busiest.date.day_name()}, {int(busiest.new_bites)}); "
      f"7-day-average peak = {weekly.idxmax().date()}")
print("CHECK: mean by weekday =", by_day.to_dict(), "<- a REPORTING pattern (weekend backlog filed on Monday), not zombie behaviour")
