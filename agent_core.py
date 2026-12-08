"""agent_core.py — the agent loop from the workshop, as a small module.

llm(messages) -> text is the only thing the loop needs from a model. Three ways to provide it:
  ScriptedLLM([...])  replays hand-written replies (mock mode: reproducible, offline, free)
  OllamaLLM(model)    a model on your laptop through Ollama's OpenAI-shaped endpoint
  get_llm(script)     a real model if AGENT_PROVIDER=ollama, otherwise the script
"""
import os, re, ast, json, inspect, textwrap, urllib.request, math

PROVIDER = os.environ.get("AGENT_PROVIDER", "mock")            # "mock" | "ollama"
MODEL = os.environ.get("AGENT_MODEL", "phi3:mini")             # any name from `ollama list`

class ScriptedLLM:
    """A stand-in for a model: returns pre-written replies in order. Each step is a string, or a function of the history."""
    def __init__(self, steps):
        self.steps, self.calls = list(steps), 0
    def __call__(self, messages):
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        return step(messages) if callable(step) else step

class OllamaLLM:
    def __init__(self, model=MODEL, url="http://localhost:11434/v1/chat/completions"):
        self.model, self.url, self.calls = model, url, 0
    def __call__(self, messages):
        self.calls += 1
        req = urllib.request.Request(self.url, json.dumps({"model": self.model, "messages": messages,
                                                           "options": {"temperature": 0.2}}).encode(),
                                     {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]

def get_llm(script):
    return OllamaLLM() if PROVIDER == "ollama" else ScriptedLLM(script)

# helpers for writing scripted replies
def tool_call(thought, tool, body=None, **args):
    lines = [f"THOUGHT: {thought}", f"TOOL: {tool}"] + [f"{k}: {v}" for k, v in args.items()]
    if body is not None:
        lines += ["```", body.rstrip("\n"), "```"]
    return "\n".join(lines)

def final(thought, answer):
    return f"THOUGHT: {thought}\nFINAL: {answer}"

def last_obs(messages):
    return messages[-1]["content"]

# the protocol
def system_prompt(tools):
    listing = "\n".join(f"- {name}{inspect.signature(fn)}: {inspect.getdoc(fn)}" for name, fn in tools.items())
    return textwrap.dedent("""\
        You are a careful research assistant that works by calling tools.
        Reply in exactly one of two forms.

        Form 1, call one tool:
        THOUGHT: one or two sentences of reasoning
        TOOL: <tool name>
        <argument name>: <value>      (one line per argument)
        ```
        <multi-line argument, only if the tool takes `body`>
        ```

        Form 2, finish:
        THOUGHT: one or two sentences of reasoning
        FINAL: <your answer>

        Make one tool call per reply, then stop and wait for the OBSERVATION.
        Never invent an observation.

        Tools:
        """) + listing

def parse_reply(text):
    """-> ("tool", name, args) | ("final", answer, None) | ("error", message, None)"""
    tool = re.search(r"^[*` \t]*TOOL:[*` \t]*(\w+)[ \t]*(\(.*\))?[*` \t]*$", text, re.M)
    fin = re.search(r"^[*` \t]*FINAL:[* \t]*(.*)", text, re.M | re.S)
    if tool and (not fin or tool.start() < fin.start()):
        rest = text[tool.end():]
        fence = re.search(r"```[\w-]*\n(.*)```", rest, re.S)
        args = {}
        if tool.group(2) and tool.group(2) != "()":
            try:
                call = ast.parse("f" + tool.group(2), mode="eval").body
                args["_args"] = [ast.literal_eval(a) for a in call.args]
                args.update({k.arg: ast.literal_eval(k.value) for k in call.keywords})
            except Exception:
                return "error", f"Could not read the arguments in: {tool.group(0).strip()}", None
        for line in (rest[:fence.start()] if fence else rest).splitlines():
            kv = re.match(r"\s*(\w+):\s*(.*)", line)
            if kv:
                args[kv.group(1)] = kv.group(2).strip()
        if fence and fence.group(1).strip():
            args["body"] = fence.group(1)
        return "tool", tool.group(1), args
    if fin:
        return "final", fin.group(1).strip(), None
    return "error", "Reply had neither a TOOL: line nor a FINAL: line.", None

def call_tool(tools, name, args):
    """Run a tool. A failure comes back as text: an error is just another observation."""
    if name not in tools:
        return f"ERROR: unknown tool '{name}'. Available: {', '.join(tools)}"
    params = inspect.signature(tools[name]).parameters
    positional = args.pop("_args", [])
    if positional:
        args.update(zip(params, positional))
    extra = [k for k in args if k not in params]
    for k in extra:
        args.pop(k)
    try:
        return str(tools[name](**args)) + (f"\n(ignored arguments the tool does not take: {', '.join(extra)})" if extra else "")
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

MAX_OBS = 6000

def run_agent(llm, tools, task, max_steps=8):
    """The loop: decide, read, act, feed back. Returns (answer or None, trace)."""
    messages = [{"role": "system", "content": system_prompt(tools)}, {"role": "user", "content": task}]
    trace = []
    for n in range(1, max_steps + 1):                                  # the budget
        reply = llm(messages)                                          # 1. decide
        messages.append({"role": "assistant", "content": reply})
        kind, a, b = parse_reply(reply)                                # 2. read
        if kind == "final":
            trace.append(dict(step=n, reply=reply, tool=None, args=None, obs=None))
            return a, trace
        obs = (call_tool(tools, a, b) if kind == "tool" else f"ERROR: {a}")[:MAX_OBS]   # 3. act
        trace.append(dict(step=n, reply=reply, tool=a if kind == "tool" else None, args=b, obs=obs))
        messages.append({"role": "user", "content": "OBSERVATION:\n" + obs})          # 4. feed back
    return None, trace                                                 # out of budget: no answer, not a guess

def show_trace(trace, width=300):
    for t in trace:
        print(f"── step {t['step']} " + "─" * 50)
        print(t["reply"][:width] + (" …" if len(t["reply"]) > width else ""))
        if t["obs"] is not None:
            print("   ⇒ " + t["obs"][:width].replace("\n", "\n     ") + (" …" if len(t["obs"]) > width else ""))
