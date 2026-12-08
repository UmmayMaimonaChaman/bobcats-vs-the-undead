# Bobcats vs. the Undead: build an AI agent from scratch

Repository: https://github.com/UmmayMaimonaChaman/bobcats-vs-the-undead

A re-make of the CADS workshop *How to Build Agents for Research* (Texas State) for a different application:
a **zombie outbreak on a hilly campus split by a river**. The horde is pulled toward noise, is slower uphill, collapses
after two steps, and occasionally rides an e-scooter. The goal: protect 36 survivors in the library by barricading bridges.

No framework, no account. Everything runs offline in **mock mode** (scripted model replies); set
`AGENT_PROVIDER=ollama` and `AGENT_MODEL=<name from ollama list>` to use a real local model.

## Files

| file | what it shows |
|---|---|
| `campus_sim.py` | the world: a probabilistic cellular automaton, 100 outbreaks in about a second |
| `agent_core.py` | the agent loop: `llm()`, the THOUGHT/TOOL/FINAL protocol, parser, `run_agent`, trace |
| `viz.py` | maps, GIFs and flowchart diagrams (pictures only) |
| `part0_world.py` | the map, one outbreak (PNG + GIF), 200 outbreaks, noise x panic sweep |
| `partA_lm.py` | three language models on a survival log: counted, learned, attention |
| `partB_agent.py` | one call -> tools -> loop -> budget + trace; a toy model in the loop; `live` runs Ollama |
| `partC_multiagent.py` | worker proposes, reviewer tests; one bridge never passes, two do |
| `partD_mpc.py` | an agent with no LLM: forecast -> policy -> act, plan once vs re-forecast |
| `partEG_traps.py` | invented citations; a -999 sentinel + Simpson's paradox; script vs agent success rate |
| `partF_cheat.py` | an agent that fixes the bug vs one that edits the test; held-out check; read-only guard |
| `make_diagrams.py` | the flowcharts and the bites chart |
| `steps/` | the take-home "five files" on `bites.csv` (model, agent, trace, guard, check) |
| `outputs/` | the printed output of every script, as quoted in the Medium posts |

## Run

```
pip install numpy pandas matplotlib pillow
python part0_world.py        # first: writes _ensemble.npy used by B and D
python partA_lm.py
python partB_agent.py        # add "live" to also run your Ollama model
python partC_multiagent.py
python partD_mpc.py
python partEG_traps.py
python partF_cheat.py
python make_diagrams.py

cd steps
python make_bites.py         # writes bites.csv and prints the answer key
python step1_model.py        # needs Ollama running
python step5_check.py "Which day of the week are zombies most active?"
```

## Answer key (seeded, identical on every machine)

* Tonight (noise 6 toward E, panic 0.9): library breached in 200/200 runs, 30.8 of 36 bitten on average;
  horde reaches the middle bridge at median step 27 (10th-90th: 24-28).
* One bridge never halves the loss (middle 26.4, south 27.1, north 30.8 of 36); **middle + south: 3.6**.
* Re-forecasting saves 14.2 survivors per outbreak vs planning once (95% CI 9.0 to 19.5).
* Field trials: pooled means say early barricades are worse (+124 blocks); within panic bands they are better
  (-142 blocks, 95% CI -212 to -60).
* `bites.csv`: 26,795 reported bites over 111 reported days (9 blank). "Monday is zombie day" (408/day vs 118 on Sunday)
  is a reporting backlog, not zombie behaviour. Raw busiest day 2027-02-22 (a Monday); 7-day-average peak 2027-02-23.

## Make it yours

Replace the simulator with your own function, keep the loop, write the check first.

## Acknowledgement

Thanks to Dr. Aniruddha Bora and the CADS workshop *How to Build Agents for Research* at Texas State University. This repository keeps those ideas and applies them to a different problem. Workshop video: https://youtu.be/K72K8qYDlTs
