"""Part C · Two agents: a worker proposes which bridge to barricade, a reviewer tests the plan in the simulator.
Twist: with ONE bridge allowed, no plan passes the reviewer's rule. The agents cannot fix a badly posed question; a person can."""
import re
from pathlib import Path
from viz import *
from agent_core import *

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"
PLAN = {}
LIMIT = {"n": 1}

def get_situation():
    """Describe the campus: the horde, the noise, the bridges, the library, and what the team can do."""
    return (f"Grid 48x72. The outbreak started at row {ZERO[0]}, col {ZERO[1]}, west of a river. Concert noise {NOISE:g} toward "
            f"{TOWARD}; panic {PANIC:g}. The river can be crossed only at three bridges: north (rows 6-9), middle (rows 22-25), "
            f"south (rows 38-41). The library (36 survivors) is east of the river at rows 31-36, cols 54-59. "
            f"The team can barricade {'exactly one bridge' if LIMIT['n'] == 1 else 'at most two bridges'}.")

def submit_plan(bridges):
    """Submit the bridge(s) the team should barricade, comma-separated: north, middle, south."""
    names = tuple(b.strip() for b in str(bridges).split(",") if b.strip())
    if any(b not in BRIDGES for b in names):
        return f"ERROR: unknown bridge in {names}"
    if len(names) > LIMIT["n"]:
        return f"ERROR: the team can barricade at most {LIMIT['n']} bridge(s)"
    PLAN["bridges"] = names
    return f"plan recorded: barricade {' + '.join(names)}"

def outcome(barricaded=(), n=100, seed=21):
    lost = survivors_lost(simulate(n=n, barricaded=barricaded, seed=seed))
    return int((lost > 0).sum()), n, float(lost.mean())

def evaluate_plan(bridges):
    """Simulate 100 outbreaks with those bridges barricaded and 100 with no action; report survivors bitten in each case."""
    names = tuple(b.strip() for b in str(bridges).split(",") if b.strip())
    k, n, mean = outcome(names); k0, _, mean0 = outcome()
    lo, hi = wilson(k, n)
    return (f"barricade {' + '.join(names)}: library breached in {k} of {n} runs (95% CI {lo:.0%} to {hi:.0%}), {mean:.1f} survivors bitten on average. "
            f"no action: breached in {k0} of {n} runs, {mean0:.1f} bitten on average. The plan's average loss is {mean / mean0:.0%} of no action.")

WORKER_TOOLS, REVIEWER_TOOLS = {"get_situation": get_situation, "submit_plan": submit_plan}, {"evaluate_plan": evaluate_plan}
WORKER_TASK = "Decide which bridge(s) to barricade to protect the library. Call get_situation, then submit_plan, then give your reason in one sentence as FINAL."
REQUIRED_CUT = 0.5
REVIEW_TASK = ("A colleague proposes barricading: {bridges}. Their reason: {why}\nDo not rely on the reasoning. Test the plan with "
               "evaluate_plan. Approve only if the average survivors bitten under the plan is at most {limit:.0%} of no action. "
               "Answer FINAL: APPROVE or FINAL: REJECT, followed by the evidence.")

def run_workflow(worker, reviewer, max_rounds=3):
    feedback = ""
    for rnd in range(1, max_rounds + 1):
        PLAN.clear()
        why, _ = run_agent(worker, WORKER_TOOLS, WORKER_TASK + feedback)
        if "bridges" not in PLAN:
            print(f"round {rnd}\n  worker  : no plan submitted. {why}"); feedback = "\nLast time you did not call submit_plan. Call it."; continue
        plan = ", ".join(PLAN["bridges"])
        verdict, review = run_agent(reviewer, REVIEWER_TOOLS, REVIEW_TASK.format(bridges=plan, why=why, limit=REQUIRED_CUT))
        tested = any(t["tool"] == "evaluate_plan" for t in review)
        print(f"round {rnd}\n  worker  : barricade {plan}. {why}\n  reviewer: {verdict}" + ("" if tested else "\n  (reviewer never ran evaluate_plan: verdict ignored)"))
        if tested and (verdict or "").upper().startswith("APPROVE"):
            return PLAN["bridges"]
        feedback = f"\nYour previous plan ({plan}) was rejected by a reviewer: {verdict}"
    return None

def _review_test(m):
    return tool_call("Test the plan instead of judging the argument.", "evaluate_plan",
                     bridges=re.search(r"barricading: ([\w, ]+)\.", m[1]["content"]).group(1))
def _review_verdict(m):
    plan_mean, base_mean = [float(x) for x in re.findall(r"([\d.]+) (?:survivors )?bitten on average", last_obs(m))]
    return final("The simulation decides.", ("APPROVE. " if plan_mean <= REQUIRED_CUT * base_mean else "REJECT. ") + last_obs(m).split("\n", 1)[1])
REVIEWER_SCRIPT = [_review_test, _review_verdict] * 4

WORKER_ONE = [
    tool_call("Read the situation first.", "get_situation"),
    tool_call("The library is south-east; the south bridge is nearest to it.", "submit_plan", bridges="south"),
    final("Plan submitted.", "The south bridge is the closest route to the library."),
    tool_call("South barely helped. The outbreak starts level with the middle bridge, so block that.", "submit_plan", bridges="middle"),
    final("Plan revised.", "The horde reaches the middle bridge first."),
    tool_call("Middle alone was not enough either; maybe the north route matters.", "submit_plan", bridges="north"),
    final("Plan revised again.", "Blocking north cuts the long way round."),
]
WORKER_TWO = [
    tool_call("Read the situation; this time two bridges are allowed.", "get_situation"),
    tool_call("Middle is reached first and south is reached one step later; block both.", "submit_plan", bridges="middle, south"),
    final("Plan submitted.", "The horde reaches middle (~step 27) and south (~step 28) almost together, so block both."),
]

if __name__ == "__main__":
    print("=== the team may barricade ONE bridge ===")
    print("approved plan:", run_workflow(ScriptedLLM(WORKER_ONE), ScriptedLLM(REVIEWER_SCRIPT)))
    LIMIT["n"] = 2
    print("\n=== a person rewrites the question: AT MOST TWO bridges ===")
    print("approved plan:", run_workflow(ScriptedLLM(WORKER_TWO), ScriptedLLM(REVIEWER_SCRIPT)))

    options = {"no action": (), "north": ("north",), "middle": ("middle",), "south": ("south",),
               "north + middle": ("north", "middle"), "north + south": ("north", "south"), "middle + south": ("middle", "south")}
    rows = []
    for label, b in options.items():
        k, n, mean = outcome(b, n=150, seed=31); lo, hi = wilson(k, n)
        rows.append((label, k / n, lo, hi, mean))
        print(f"{label:15s} breached {k / n:4.0%} (95% CI {lo:.0%}-{hi:.0%}); {mean:4.1f} bitten on average")
    fig, ax = plt.subplots(figsize=(7.6, 3.3)); y = np.arange(len(rows))[::-1]
    for yi, (label, p, lo, hi, mean) in zip(y, rows):
        col = PINK if label == "middle + south" else BLUE
        ax.hlines(yi, lo, hi, color=col, lw=2); ax.scatter(p, yi, s=70, color=col, edgecolor="white", lw=1.5, zorder=3)
        ax.text(1.04, yi, f"{mean:.1f} of 36 bitten on average", va="center", fontsize=8, color="#555")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 1.5); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("chance the library is breached (dot: estimate; line: 95% Wilson interval)", loc="left")
    ax.set_title("Every plan, tested the same way (150 runs each)", fontsize=9, loc="left"); tidy(ax, grid="x"); ax.spines["bottom"].set_bounds(0, 1)
    fig.tight_layout(); fig.savefig(IMG / "p4_plans_ci.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0))
    for ax, b, title in zip(axes, (("middle",), ("middle", "south")), ("Rejected: middle only", "Approved: middle + south")):
        draw(ax, simulate(n=1, barricaded=b, seed=1)[0], HORIZON, barricade(*b), f"{title} (one run, step {HORIZON})")
    legend(fig, barricades=True); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(IMG / "p4_plan_maps.png"); plt.close(fig)
