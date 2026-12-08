"""Part B · An agent from scratch: one call, tools, the loop, a budget and a trace. Then a live model, then a toy model."""
import re, random, sys
import numpy as np
from campus_sim import *
from agent_core import *

QUESTION = ("A zombie horde is moving toward the middle bridge. At what time step will it get there, and how uncertain "
            "is that? Do not guess: get tonight's conditions, then run the outbreak simulator with them. "
            "Report the median arrival step and the 10th to 90th percentile range.")

def get_conditions():
    """Tonight's conditions: how loud the noise is, which direction it comes from, and the panic level."""
    return f"noise = {NOISE:g}; noise_toward = {TOWARD}; panic = {PANIC:g}"

def run_ensemble(noise, noise_toward, panic, members=100):
    """Run the outbreak simulator `members` times under the given conditions and report when the horde reaches the middle bridge."""
    toward = str(noise_toward).strip().upper()
    if toward not in COMPASS:
        return f"ERROR: noise_toward must be one of {', '.join(COMPASS)}"
    b = simulate(n=int(members), noise=float(str(noise).split()[0]), toward=toward, panic=float(panic), seed=11)
    a = bridge_arrival(b, "middle"); hit = np.isfinite(a)
    if not hit.any():
        return f"the horde reached the middle bridge in 0 of {len(a)} runs"
    p10, p50, p90 = np.percentile(a[hit], [10, 50, 90])
    return (f"the horde reached the middle bridge in {hit.sum()} of {len(a)} runs; "
            f"arrival step: 10th percentile {p10:.0f}, median {p50:.0f}, 90th percentile {p90:.0f}")

TOOLS_B = {"get_conditions": get_conditions, "run_ensemble": run_ensemble}

def _run(m):
    v = dict(re.findall(r"(\w+) = ([\w.]+)", last_obs(m)))
    return tool_call("Run the simulator with exactly these conditions.", "run_ensemble",
                     noise=v["noise"], noise_toward=v["noise_toward"], panic=v["panic"], members=100)
def _final(m):
    f = re.search(r"in (\d+) of (\d+) runs.*10th percentile (\d+), median (\d+), 90th percentile (\d+)", last_obs(m))
    r, n, p10, p50, p90 = f.groups()
    return final("The ensemble gives the distribution.",
                 f"Median arrival at step {p50}; 10th to 90th percentile {p10} to {p90}. The horde reached the bridge in {r} of {n} simulated runs.")
SCRIPT_B = [tool_call("I need tonight's conditions first.", "get_conditions"), _run, _final]

if __name__ == "__main__":
    print("STEP 1 · one model call, no tools (scripted):")
    print(ScriptedLLM(["Zombies typically shamble at about 1 block per step, so roughly 12 steps."])([{"role": "user", "content": QUESTION}]))

    print("\nSTEP 2 · the model asks for a tool; nothing runs it:")
    reply = ScriptedLLM(SCRIPT_B)([{"role": "system", "content": system_prompt(TOOLS_B)}, {"role": "user", "content": QUESTION}])
    print(reply); print("parsed:", parse_reply(reply))

    print("\nSTEP 3+4 · the loop, with a budget and a trace (scripted model):")
    llm = ScriptedLLM(SCRIPT_B); answer, trace = run_agent(llm, TOOLS_B, QUESTION)
    show_trace(trace); print("\nANSWER:", answer, f"({llm.calls} model calls)")

    ens = np.load("_ensemble.npy"); a = bridge_arrival(ens, "middle"); h = np.isfinite(a)
    print(f"\nCHECK (independent 200-run ensemble, different seed): median {np.median(a[h]):.0f}; "
          f"10th–90th {np.percentile(a[h], 10):.0f} to {np.percentile(a[h], 90):.0f}; reached in {h.sum()} of {len(a)}")

    print("\nTOY MODEL IN THE LOOP (bigram model from Part A):")
    log = ("the horde started at the chem lab west of the river at dusk . the team blocked the middle bridge before the horde "
           "reached the river . the horde stopped at the river . the library did not fall .").split()
    fol = {}
    for x, y in zip(log, log[1:]):
        fol.setdefault(x, []).append(y)
    rnd = random.Random(0)
    def tiny(messages, n=14):
        w, out = messages[-1]["content"].split()[-1], []
        for _ in range(n):
            w = rnd.choice(fol.get(w, log)); out.append(w)
        return " ".join(out)
    answer, trace = run_agent(tiny, TOOLS_B, QUESTION, max_steps=3); show_trace(trace, 120); print("ANSWER:", answer)

    if "live" in sys.argv:
        print(f"\nLIVE MODEL ({MODEL} via Ollama):")
        llm = OllamaLLM(); answer, trace = run_agent(llm, TOOLS_B, QUESTION, max_steps=6)
        show_trace(trace, 600); print("\nANSWER:", answer, f"({llm.calls} model calls)")
