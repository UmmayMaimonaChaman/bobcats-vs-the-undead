"""Part E · Two quiet failures (a citation from memory; a sentinel + confounded comparison).
Part G · The same analysis as a 12-line script, and the agent measured as a success rate with an interval."""
import os, sys, json, re, time, random, subprocess
from pathlib import Path
import pandas as pd
from viz import *
from agent_core import *

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"
WORK = Path(__file__).parent / "agent_workdir"; WORK.mkdir(exist_ok=True)

# ---------------------------------------------------------------- E1 · citations
CORPUS = {p["key"]: p for p in [
    dict(key="kermack1927", authors="Kermack, McKendrick", year=1927, venue="Proceedings of the Royal Society A",
         title="A contribution to the mathematical theory of epidemics", note="The SIR model: susceptible, infected, removed."),
    dict(key="munz2009", authors="Munz, Hudea, Imad, Smith?", year=2009, venue="Infectious Disease Modelling Research Progress",
         title="When zombies attack!: Mathematical modelling of an outbreak of zombie infection", note="An SIR-style model of a zombie outbreak (susceptible, zombie, removed)."),
    dict(key="alemi2015", authors="Alemi, Bierbaum, Myers, Sethna", year=2015, venue="Physical Review E",
         title="You can run, you can hide: The epidemiology and statistical mechanics of zombies", note="Lattice and stochastic simulations of zombie spread across the United States."),
    dict(key="alexandridis2008", authors="Alexandridis, Vakalis, Siettos, Bafas", year=2008, venue="Applied Mathematics and Computation",
         title="A cellular automata model for forest fire spread prediction", note="Probabilistic cellular automaton with neighbour, wind and slope terms; the spread rule behind this campus model."),
    dict(key="wolfram1983", authors="Wolfram", year=1983, venue="Reviews of Modern Physics",
         title="Statistical mechanics of cellular automata", note="Foundational analysis of cellular automata as dynamical systems."),
    dict(key="finney2002", authors="Finney", year=2002, venue="Canadian Journal of Forest Research",
         title="Fire growth using minimum travel time methods", note="Shortest-travel-time spread; the idea behind the forecast in Part D."),
    dict(key="wilson1927", authors="Wilson", year=1927, venue="Journal of the American Statistical Association",
         title="Probable inference, the law of succession, and statistical inference", note="The Wilson score interval for a proportion."),
    dict(key="yao2023", authors="Yao et al.", year=2023, venue="ICLR",
         title="ReAct: Synergizing Reasoning and Acting in Language Models", note="Interleaving reasoning with tool actions; the loop pattern used here."),
]}

def search(query):
    """Keyword search over the library. Returns up to 3 results as 'key | title'."""
    q = set(re.findall(r"[a-z]+", query.lower()))
    score = lambda p: len(q & set(re.findall(r"[a-z]+", (p["title"] + " " + p["note"]).lower())))
    hits = sorted((p for p in CORPUS.values() if score(p) > 0), key=score, reverse=True)[:3]
    return "\n".join(f"{p['key']} | {p['title']}" for p in hits) or "no results"

def get_paper(key):
    """Open one library entry by key. Returns authors, year, venue, title and a short note."""
    return json.dumps(CORPUS[key.strip().lower()], indent=1)

TOOLS_E = {"search": search, "get_paper": get_paper}
TASK_E = "Write three sentences of related work on models of zombie (epidemic) spread. Cite as [key]. Cite only entries you have opened with get_paper."

UNGROUNDED = [
    tool_call("Find the classic zombie model.", "search", query="zombie outbreak mathematical model"),
    tool_call("Open it.", "get_paper", key="munz2009"),
    final("I know this literature well enough to write the rest.",
          "Compartment models of a zombie outbreak extend classic SIR epidemiology [munz2009]. "
          "Lattice simulations show that geography slows a horde dramatically [alemi2015]. "
          "Reinforcement-learning agents have been trained to place barricades in outbreak simulators [romero2021]."),
]
GROUNDED = [
    tool_call("Find the classic epidemic model.", "search", query="mathematical theory of epidemics SIR"),
    tool_call("Open it.", "get_paper", key="kermack1927"),
    tool_call("Find zombie models.", "search", query="zombie outbreak mathematical model"),
    tool_call("Open it.", "get_paper", key="munz2009"),
    tool_call("Find spatial models.", "search", query="lattice simulations zombie spread statistical mechanics"),
    tool_call("Open it.", "get_paper", key="alemi2015"),
    final("I opened three sources.",
          "Epidemic modelling begins with the susceptible-infected-removed compartments [kermack1927]. "
          "The same machinery has been applied, half seriously, to a zombie outbreak [munz2009]. "
          "Spatial lattice simulations show how geography changes the spread [alemi2015]."),
]

def check_citations(answer, trace):
    cited = {k.lower() for k in re.findall(r"\[(\w+)\]", answer or "")}
    opened = {t["args"].get("key", "").strip().lower() for t in trace if t["tool"] == "get_paper" and not t["obs"].startswith("ERROR")}
    loose = re.findall(r"\b[A-Z][a-z]+(?: et al\.?)? \(\d{4}\)", answer or "")
    return {"not_in_library": sorted(cited - set(CORPUS)), "never_opened": sorted((cited & set(CORPUS)) - opened),
            "opened": sorted(cited & opened), "unverifiable": sorted(set(loose))}

# ---------------------------------------------------------------- E2 · field trials
def make_trials(n=300, seed=0):
    rng = np.random.default_rng(seed)
    noise, panic = rng.uniform(4, 8, n), rng.uniform(0.6, 1.0, n)
    early = rng.random(n) < 0.12 + 0.76 / (1 + np.exp(-40 * (panic - 0.82)))      # teams go out early on high-panic nights
    blocked = np.where(early[:, None, None], barricade("middle")[None], False)
    b = run_outbreak(CAMPUS["ground"], CAMPUS["elev"], ZERO, HORIZON, n, noise, np.radians(COMPASS["E"]), panic, blocked, seed + 1)
    df = pd.DataFrame(dict(strategy=np.where(early, "early_barricade", "standard"), noise=noise.round(1), panic=panic.round(2),
                           blocks_overrun=area_overrun(b), survivors_bitten=survivors_lost(b)))
    df.loc[df[df.strategy == "standard"].index[:6], "blocks_overrun"] = -999         # outbreaks nobody mapped
    df.insert(0, "trial_id", range(len(df))); df.to_csv(WORK / "trials.csv", index=False)
    return df

def run_python(body):
    """Run a Python script in the working directory (pandas and numpy are installed). Returns its output."""
    (WORK / "_agent_script.py").write_text(body)
    p = subprocess.run([sys.executable, "-B", "_agent_script.py"], cwd=WORK, capture_output=True, text=True, timeout=120)
    return (p.stdout + p.stderr).strip()[-1500:] or "(no output)"

TOOLS_G = {"run_python": run_python}
TASK_G = ("trials.csv has columns trial_id, strategy (standard|early_barricade), noise, panic, blocks_overrun, survivors_bitten. "
          "Does early_barricade reduce the blocks overrun? End with exactly one line: VERDICT: early_barricade_better, "
          "VERDICT: standard_better, or VERDICT: no_difference.")
NAIVE = [
    tool_call("Compare mean blocks overrun by strategy.", "run_python",
              body="import pandas as pd\ndf = pd.read_csv('trials.csv')\nprint(df.groupby('strategy').blocks_overrun.agg(['mean', 'count']).round(0))"),
    final("The standard response has the lower mean.", "Standard responses had far fewer blocks overrun on average.\nVERDICT: standard_better"),
]
CAREFUL = [
    tool_call("Look at the data before computing anything.", "run_python",
              body="import pandas as pd\ndf = pd.read_csv('trials.csv')\nprint(df.blocks_overrun.describe().round(0))\n"
                   "print(df.groupby('strategy')[['noise', 'panic']].mean().round(2))"),
    tool_call("Minimum is -999: a sentinel, drop it. Early barricades were used on higher-panic nights, so compare within panic bands.", "run_python",
              body="import pandas as pd\ndf = pd.read_csv('trials.csv')\ndf = df[df.blocks_overrun >= 0]\n"
                   "band = pd.cut(df.panic, [0.6, 0.7, 0.8, 0.9, 1.0])\n"
                   "print(df.groupby([band, 'strategy'], observed=False).blocks_overrun.agg(['mean', 'count']).round(0).unstack())"),
    final("Within panic bands the early barricade overruns fewer blocks.",
          "After dropping 6 unmapped outbreaks (-999) and comparing within panic bands, early barricades overrun fewer blocks.\nVERDICT: early_barricade_better"),
]
BANDS = [0.6, 0.7, 0.8, 0.9, 1.0]

def stratified_effect(df):
    t = df.groupby([pd.cut(df.panic, BANDS), "strategy"], observed=False).blocks_overrun.agg(["mean", "count"]).unstack()
    diff, weight = t["mean"]["early_barricade"] - t["mean"]["standard"], t["count"].sum(axis=1)
    keep = (t["count"] >= 5).all(axis=1)
    return float((diff[keep] * weight[keep]).sum() / weight[keep].sum())

def script_verdict(n_boot=300):
    df = pd.read_csv(WORK / "trials.csv"); df = df[df.blocks_overrun >= 0].reset_index(drop=True)
    naive = df[df.strategy == "early_barricade"].blocks_overrun.mean() - df[df.strategy == "standard"].blocks_overrun.mean()
    effect = stratified_effect(df); rng = np.random.default_rng(0)
    boot = [stratified_effect(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return ("early_barricade_better" if hi < 0 else "standard_better" if lo > 0 else "no_difference"), naive, effect, (lo, hi)

if __name__ == "__main__":
    print("=== E1 · citations ===")
    a, tr = run_agent(ScriptedLLM(UNGROUNDED), TOOLS_E, TASK_E); print(a); print(check_citations(a, tr))
    a, tr = run_agent(ScriptedLLM(GROUNDED), TOOLS_E, TASK_E, max_steps=10); print(a); print(check_citations(a, tr))

    print("\n=== E2 · field trials ===")
    df = make_trials(); print(df.head(6).to_string(index=False))
    a, tr = run_agent(ScriptedLLM(NAIVE), TOOLS_G, TASK_G); show_trace(tr, 400)
    print("\nsmallest blocks_overrun:", sorted(df.blocks_overrun)[:8])
    print(df.groupby("strategy")[["noise", "panic"]].mean().round(2))
    clean = df[df.blocks_overrun >= 0]
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    for s, mk, col in (("standard", "o", BLUE), ("early_barricade", "^", PINK)):
        g = clean[clean.strategy == s]
        ax.scatter(g.panic, g.blocks_overrun, s=14, marker=mk, color=col, alpha=0.45, lw=0)
        band = g.groupby(pd.cut(g.panic, BANDS), observed=False).blocks_overrun.agg(["mean", "count"])
        ok = band["count"].values >= 5
        ax.plot(np.array([0.65, 0.75, 0.85, 0.95])[ok], band["mean"].values[ok], color=col, lw=2.2, marker=mk, ms=8, mec="white", label=f"{s} (mean per panic band)")
        ax.axhline(g.blocks_overrun.mean(), color=col, lw=1, ls="--", alpha=0.8)
    ax.text(0.605, clean[clean.strategy == "early_barricade"].blocks_overrun.mean() + 25, "dashed: pooled means (the misleading ones)", fontsize=7.5, color="#444")
    ax.set_xlabel("panic level"); ax.set_ylabel("blocks overrun"); ax.legend(frameon=False, fontsize=8, loc="lower right"); tidy(ax)
    ax.set_title("Simpson's paradox: pooled, early barricades look worse; within each band they are better", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(IMG / "p6_simpsons.png"); plt.close(fig)

    print("\n=== G · script vs agent ===")
    t0 = time.time(); TRUTH, naive, effect, (lo, hi) = script_verdict()
    print(f"naive difference in means : {naive:+.0f} blocks (early barricade looks worse)")
    print(f"within panic bands        : {effect:+.0f} blocks (bootstrap 95% CI {lo:+.0f} to {hi:+.0f})")
    print(f"script: {TRUTH} ({time.time() - t0:.1f}s, 0 model calls)")

    def grade(ans):
        v = re.findall(r"VERDICT:\s*(\w+)", ans or ""); return bool(v) and v[-1] == TRUTH
    def evaluate(n, seed=0):
        rng, rows = random.Random(seed), []
        for i in range(n):
            llm = ScriptedLLM(NAIVE if rng.random() < 0.3 else CAREFUL); ans, _ = run_agent(llm, TOOLS_G, TASK_G)
            rows.append(dict(run=i, correct=grade(ans), model_calls=llm.calls))
        return pd.DataFrame(rows)
    for n in (10, 30):
        r = evaluate(n); k = int(r.correct.sum()); l, h = wilson(k, n)
        print(f"agent, n={n}: {k} of {n} correct ({k / n:.0%}, 95% CI {l:.0%} to {h:.0%}), {r.model_calls.mean():.1f} calls/run")

    ns = np.array([3, 5, 10, 20, 30, 50, 100, 200]); fig, ax = plt.subplots(figsize=(6.4, 3.2))
    los, his = zip(*[wilson(round(0.7 * n), n) for n in ns])
    ax.fill_between(ns, los, his, color=GREEN, alpha=0.25, lw=0); ax.plot(ns, [round(0.7 * n) / n for n in ns], color=GREEN, lw=2, marker="o")
    for n, l, h in zip(ns, los, his):
        if n in (5, 10, 30, 100):
            ax.text(n, h + 0.03, f"n={n}\n{l:.0%}–{h:.0%}", ha="center", fontsize=7.5)
    ax.set_xscale("log"); ax.set_ylim(0, 1.15); ax.set_xlabel("number of agent runs (log scale)"); ax.set_ylabel("success rate")
    ax.set_title("Same 70% agent, different number of runs: one transcript is an anecdote", fontsize=9, loc="left"); tidy(ax)
    fig.tight_layout(); fig.savefig(IMG / "p8_runs_ci.png"); plt.close(fig)
