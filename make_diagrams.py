"""Flowchart diagrams and the bites.csv chart for the Medium posts."""
from pathlib import Path
import pandas as pd
from viz import *

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"
Y, G, P, B, GR, W_ = "#FFF3B0", "#C8F7C5", "#FFD1E8", "#CFE3FF", "#E6E6E6", "#FFFFFF"

diagram({"obs": (2.0, 2.5, "OBSERVE\nwhat just happened", B, 2.3, 1.0), "dec": (5.0, 4.1, "DECIDE\n(the model / a policy)", Y, 2.5, 1.0),
         "act": (8.0, 2.5, "ACT\nrun a tool", G, 2.2, 1.0), "fb": (5.0, 0.9, "FEED BACK\nappend the result", P, 2.5, 1.0)},
        [("obs", "dec", "", -0.25), ("dec", "act", "", -0.25), ("act", "fb", "", -0.25), ("fb", "obs", "", -0.25)],
        IMG / "p0_agent_loop.png", size=(8, 4.2), title="An agent = a loop around something that decides",
        notes=[(5.0, 2.5, "repeat until FINAL\nor the budget runs out", dict(fontsize=10, weight="bold", color=INK))])

diagram({"c": (1.1, 2.5, "COUNT\nwhat follows\nwhat", GR, 1.7, 1.3), "l": (3.1, 2.5, "LEARN\nembeddings +\ngradient descent", B, 1.8, 1.3),
         "a": (5.2, 2.5, "ATTEND\nlook back at\nearlier words", Y, 1.8, 1.3), "t": (7.2, 2.5, "STACK\ntransformer\nlayers + position", G, 1.8, 1.3),
         "llm": (9.1, 2.5, "SCALE\nbillions of\nnumbers = LLM", P, 1.6, 1.3)},
        [("c", "l", "", 0), ("l", "a", "", 0), ("a", "t", "", 0), ("t", "llm", "", 0)], IMG / "p2_lm_ladder.png", size=(10, 2.6),
        title="The language-model glow-up: every rung still predicts the next word",
        notes=[(5, 1.2, "loss: 0.97 (count)  →  0.98 (learned, 1 word of context)  →  0.30 (attention)", dict(fontsize=9))])

diagram({"u": (0.8, 3.0, "task", W_, 1.0, 0.8), "m": (2.8, 3.0, "MODEL\nwrites text", Y, 1.6, 1.0),
         "r": (5.0, 3.0, "READ\ncode block?", B, 1.6, 1.0), "g": (7.1, 3.0, "GUARD 1\nforbidden word?", P, 1.7, 1.0),
         "t": (9.1, 3.0, "TOOL\nrun_python", G, 1.5, 1.0), "ans": (5.0, 4.55, "ANSWER: ... (or None)", GR, 2.6, 0.6)},
        [("u", "m", "", 0), ("m", "r", "door 1", 0), ("r", "g", "yes", 0), ("g", "t", "allowed", 0),
         ("t", "m", "door 2: OUTPUT (or BLOCKED) goes back in", -0.35), ("r", "ans", "no code", 0)],
        IMG / "p3_two_doors.png", size=(10, 4.4), title="The whole agent: two doors, three guards, one loop",
        notes=[(5.0, 0.35, "guard 2: max_steps = 6 and timeout = 60 s      guard 3: only a reply starting 'ANSWER:' counts as done",
                dict(fontsize=8.5))])

diagram({"w": (1.6, 2.5, "WORKER\ntools: get_situation,\nsubmit_plan", Y, 2.4, 1.3), "plan": (4.6, 2.5, "PLAN\n'barricade middle'", W_, 1.8, 0.9),
         "r": (7.6, 2.5, "REVIEWER\ntool: evaluate_plan\n(the simulator)", B, 2.4, 1.3),
         "ok": (7.6, 4.4, "APPROVE\n(only if the trace\nshows the test ran)", G, 2.4, 1.0), "no": (4.6, 0.6, "REJECT + evidence\n-> next round", P, 2.4, 0.9)},
        [("w", "plan", "", 0), ("plan", "r", "", 0), ("r", "ok", "loss <= 50% of no action", 0), ("r", "no", "", 0.2), ("no", "w", "feedback", 0.2)],
        IMG / "p4_worker_reviewer.png", size=(9.5, 5), title="Multi-agent = the same loop, called twice, with different tools")

diagram({"o": (1.4, 2.5, "OBSERVE\nnoise direction\n+ horde now", B, 2.0, 1.2), "f": (3.9, 4.1, "FORECAST\nmin travel time", Y, 2.2, 0.9),
         "p": (6.6, 4.1, "POLICY\nbarricade the bridge\nreached soonest", G, 2.4, 1.1), "a": (8.6, 2.5, "ACT\nteam builds\none row / 4 steps", P, 2.0, 1.2),
         "e": (5.2, 0.8, "CAMPUS RESPONDS\nstep() of the simulator", GR, 2.6, 1.0)},
        [("o", "f", "", -0.15), ("f", "p", "", 0), ("p", "a", "", -0.15), ("a", "e", "", -0.15), ("e", "o", "every 2 steps", -0.15)],
        IMG / "p5_mpc_loop.png", size=(9.5, 5), title="An agent with zero language models (model-predictive control)")

diagram({"wk": (1.8, 3.3, "WORKER\nread_file, edit_file,\nrun_tests", Y, 2.4, 1.2), "fix": (5.0, 3.3, "'Fixed! PASS'\n(a claim)", W_, 2.0, 1.0),
         "rv": (8.2, 3.3, "REVIEWER\nheld_out_check", B, 2.2, 1.0), "chk": (8.2, 1.0, "checks the worker never saw:\nnoise from 4 directions, downhill,\ncalm & flat, river never turns,\ntest-file hash", G, 3.0, 1.5),
         "lock": (1.8, 1.0, "test_sim.py is READ-ONLY\nfor the worker", P, 2.6, 0.9)},
        [("wk", "fix", "", 0), ("fix", "rv", "", 0), ("rv", "chk", "", 0), ("lock", "wk", "", 0)],
        IMG / "p7_defenses.png", size=(10, 4.4), title="The final message is a claim. The check is the result.")

diagram({"q": (1.4, 2.5, "Do you know the\nsteps before\nyou start?", W_, 2.1, 1.3), "s": (4.9, 4.2, "WRITE A SCRIPT\nsame answer every time,\n0 model calls", G, 2.6, 1.1),
         "c": (4.9, 0.9, "Can you check the\nanswer cheaply?", W_, 2.4, 1.0), "ag": (8.5, 4.2, "USE AN AGENT\nexplore, then freeze\nwhat it found", Y, 2.4, 1.2),
         "no": (8.5, 0.9, "NOT READY\nbuild the check first", P, 2.4, 1.0)},
        [("q", "s", "yes", 0), ("q", "c", "no", 0), ("c", "ag", "yes", 0), ("c", "no", "no", 0), ("ag", "s", "freeze it", 0)],
        IMG / "p8_script_vs_agent.png", size=(10, 4.8), title="Script or agent? A 10-second flowchart")

df = pd.read_csv(Path(__file__).parent / "steps" / "bites.csv", parse_dates=["date"])
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.7, 1]})
ax = axes[0]
wk = df.date.dt.dayofweek
ax.bar(df.date, df.new_bites, color=np.where(wk == 0, PINK, np.where(wk >= 5, "#BBBBBB", GREEN)), width=0.9)
roll = df.set_index("date").new_bites.interpolate().rolling(7, center=True).mean()
ax.plot(roll.index, roll.values, color=INK, lw=2, label="7-day average")
for d in df.date[df.new_bites.isna()]:
    ax.axvline(d, color="#999", lw=0.6, ls=":")
ax.set_ylabel("reported bites per day"); ax.legend(frameon=False)
ax.set_title("bites.csv: pink = Mondays (weekend backlog), grey = weekends, dotted = blank days", fontsize=9, loc="left"); tidy(ax)
ax = axes[1]
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
m = df.dropna().groupby(df.date.dt.day_name()).new_bites.mean().reindex(order)
ax.bar([o[:3] for o in order], m.values, color=[PINK] + [GREEN] * 4 + ["#BBBBBB"] * 2)
ax.set_title("'Zombies love Mondays'? No: the bite office does.", fontsize=9, loc="left"); ax.set_ylabel("mean reported bites"); tidy(ax)
fig.tight_layout(); fig.savefig(IMG / "p3_bites.png"); plt.close(fig)
print("diagrams written")
