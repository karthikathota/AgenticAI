# LangGraph Explained: What It Is, How It Works, and What to Know

## Introduction

Langchain is excellent for **linear, predictable pipelines** — prompt → model → parser. But the moment an application needs to _loop_, _branch on a decision_, _remember state across steps_, or _pause for a human_, a straight-through chain starts to strain. Agents are exactly this kind of application: they call a tool, look at the result, decide what to do next, and often repeat — sometimes many times.

**LangGraph** is the framework built for that class of problem. This document mirrors the LangChain guide and answers three questions:

1. **What is LangGraph** — a clear, no-jargon explanation.
2. **How does LangGraph work** — its core concepts and the flow of data through them, with diagrams.
3. **What is important to know** — the concepts, patterns, and pitfalls you meet as soon as you build a real agent.

---

# 1. What Is LangGraph?

**LangGraph is a library for building stateful, multi-actor applications with LLMs by modeling them as a graph.** Instead of a straight pipeline, you describe your application as a set of **nodes** (units of work) connected by **edges** (transitions), all reading from and writing to a **shared state** that flows through the graph.

The key idea is this: **LangGraph gives you explicit control over the _control flow_ of an LLM application** — including things a linear chain can't naturally express:

- **Loops / cycles** — an agent can call a tool, observe, and decide to call another, repeating until it's done.
- **Branching** — the graph can route to different nodes based on the current state.
- **Persistent state** — the graph remembers what has happened, across steps and even across sessions.
- **Human-in-the-loop** — execution can pause for approval and resume later.

A useful mental model:

> If an **LCEL chain** is an _assembly line_ (each station runs once, in order), a **LangGraph graph** is a _flowchart with a memory_ — it can loop back, take different branches, pause, and pick up where it left off.

### How it relates to LangChain

LangGraph is part of the LangChain ecosystem but is a **separate package** (`langgraph`) with its own runtime. It **uses** LangChain's models, tools, and message types, but LangGraph is the **orchestration layer** that decides _when and how often_ each of them runs. In fact, LangChain's modern agent helper (`create_agent`) is **built on top of LangGraph**. You can also use LangGraph entirely on its own.

- **LangChain (LCEL)** → compose components into pipelines.
- **LangGraph** → orchestrate _stateful, cyclical, controllable_ workflows and agents.

### What you can build with it

- **Tool-using agents** that reason and act in a loop (the ReAct pattern).
- **Multi-agent systems** — a supervisor delegating to specialist agents, or agents handing off to one another.
- **Long-running assistants** with durable memory across conversations.
- **Human-in-the-loop workflows** — approvals, edits, and reviews mid-run.

### The one-line definition

> LangGraph lets you build reliable, stateful LLM agents by expressing them as a graph of nodes and edges over a shared state — with first-class support for loops, branching, memory, and human oversight.

---

# 2. How Does LangGraph Work?

You build a LangGraph application from four core concepts:

| Concept      | What it is                                                                                                                                                    |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **State**    | A shared, typed data structure (usually a `TypedDict`) that flows through the graph. Every node reads it and returns updates to it.                           |
| **Nodes**    | Python functions (or LLM/tool calls) that do the work. A node receives the current state and returns a **partial update** to it.                              |
| **Edges**    | Connections that decide which node runs next. **Normal** edges always go A → B; **conditional** edges run a function that picks the next node based on state. |
| **Reducers** | Rules for _how_ a state update is merged in. The most common is `add_messages`, which **appends** to a list instead of overwriting it.                        |

You assemble these with a **`StateGraph`**, connect a special **`START`** and **`END`**, and then **`.compile()`** the graph into a runnable object. Because a compiled graph implements the same Runnable interface as any LCEL chain, it supports `invoke`, `stream`, `batch`, and their async variants for free.

### Conceptual view: state flows through nodes

```text
                        ┌───────────────────────────────┐
                        │        Shared State           │
                        │   { messages, ... }           │
                        └───────────────────────────────┘
                          ▲            │            ▲
        reads state       │            │ writes     │  reads updated
                          │            ▼ update      │  state
                     ┌─────────┐   ┌─────────┐   ┌─────────┐
        START ─────► │ node A  │──►│ node B  │──►│ node C  │ ────► END
                     └─────────┘   └─────────┘   └─────────┘
                                        │
                                        └── a conditional edge here could
                                            route back to A (a loop) or to END
```

### The defining flow: the agent loop (a cycle)

The quintessential LangGraph application is a **tool-calling agent**. Its power comes from the **cycle** — something a plain DAG or LCEL chain cannot express:

```text
        ┌─────────┐
        │  START  │
        └─────────┘
             │
             ▼
        ┌───────────┐   (model returns no tool call)
   ┌───►│   agent   │──────────────────────────────►  END
   │    │  (LLM)    │
   │    └───────────┘
   │          │  (model requests a tool)
   │          ▼
   │    ┌───────────┐
   └────│   tools   │
 observation        │   run the tool, append the result to state,
 appended           │   then loop back so the model can react
        └───────────┘
```

The same flow as a rendered diagram (renders automatically on GitHub):

```mermaid
flowchart TD
    S([START]) --> A[agent node<br/>LLM reasons and decides]
    A -->|requests a tool| T[tools node<br/>execute the tool]
    T -->|observation appended to state| A
    A -->|no tool call| E([END])
```

The loop `agent → tools → agent` repeats until the model decides it has everything it needs and stops requesting tools — at which point the conditional edge routes to `END`.

### Minimal code

A tiny stateful chatbot graph:

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI

# 1) State: a messages list that is *appended to* (not overwritten) via the reducer
class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatOpenAI(model="gpt-4o")

# 2) A node: receives state, returns a partial update
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# 3) Wire the graph: START -> chatbot -> END, then compile
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

graph.invoke({"messages": [{"role": "user", "content": "Hi!"}]})
```

Turning it into a **tool-using agent** with a loop and memory:

```python
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

builder.add_node("tools", ToolNode(tools))
builder.add_conditional_edges("chatbot", tools_condition)  # -> "tools" or END
builder.add_edge("tools", "chatbot")                        # loop back

# A checkpointer gives the graph durable memory, keyed by thread_id
graph = builder.compile(checkpointer=MemorySaver())
graph.invoke(
    {"messages": [{"role": "user", "content": "..."}]},
    config={"configurable": {"thread_id": "user-123"}},
)
```

---

# 3. Important Things to Know While Using LangGraph

## State and reducers are the heart of it

Everything revolves around the **state object**. Two rules matter most:

- **Nodes return _partial_ updates**, not the whole state. Return `{"messages": [...]}` and LangGraph merges it in.
- **Reducers decide _how_ the merge happens.** By default a key is _overwritten_; annotate it with a reducer like `add_messages` to _append_ instead. Getting this wrong (overwriting your message history every step) is the most common beginner bug.

## Conditional edges _are_ your control flow

A normal edge is an unconditional "go to B next." A **conditional edge** runs a small routing function over the current state and returns the name of the next node (or `END`). This is how an agent decides _"do I need a tool, or am I done?"_ — and how you build branching logic generally. The prebuilt `tools_condition` handles the common "route to tools if the last message has tool calls" case.

## Cycles are the whole point

LCEL is a **DAG** — data flows one way and never loops. LangGraph is explicitly designed to support **cycles**, which is what makes durable agent loops possible. If your problem is linear, an LCEL chain is simpler and better; reach for LangGraph when you need loops, branching, or state.

## Persistence gives you memory, durability, and time-travel

Compile with a **checkpointer** (`MemorySaver` for dev; SQLite/Postgres for production) and the graph saves its state after every step. This unlocks:

- **Memory across turns and sessions** — pass a `thread_id` in the config and the graph resumes that conversation's state.
- **Durable execution** — if a step crashes, you can resume from the last checkpoint instead of restarting.
- **Time travel** — inspect or rewind to a previous state to debug or explore alternatives.

## Human-in-the-loop is built in

You can **interrupt** the graph before or after a specific node, surface the pending state to a human for approval or edits, and then **resume**. This is essential for anything with real-world side effects (sending emails, executing trades, writing to a database).

## Know your streaming modes

`graph.stream(input, stream_mode=...)` supports several modes, and picking the right one matters for UX:

- `"values"` — the full state after each step.
- `"updates"` — just the delta each node produced (great for logging progress).
- `"messages"` — LLM **tokens** as they stream, for a live typing effect.

## Use the prebuilt agents before hand-rolling

For a standard ReAct agent you usually don't need to wire the graph by hand:

```python
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(model, tools)          # a ready-made agent graph
```

(In LangChain 1.x the same idea is exposed as `from langchain.agents import create_agent`, built on LangGraph.) Drop down to a hand-built `StateGraph` when you need custom control flow, multiple agents, or bespoke state.

## Multi-agent and subgraphs scale the pattern

Larger systems compose graphs: a **supervisor** node routes work to specialist agents, agents **hand off** to one another, and entire graphs can be nested as **subgraphs** (a node whose implementation is itself a graph). Keep each agent's responsibilities narrow and the state shared-but-minimal.

## Observe and debug with the right tools

- **LangSmith** traces every node, edge decision, and LLM call — indispensable once loops make execution hard to follow.
- **LangGraph Studio** visualizes the graph and lets you step through runs and inspect/modify state.
- Combined with checkpointing's time-travel, you can replay exactly what happened.

## LangGraph vs LangChain (LCEL) — when to use which

| Use **LCEL** when…                            | Use **LangGraph** when…                                    |
| --------------------------------------------- | ---------------------------------------------------------- |
| The flow is linear (prompt → model → parser). | You need loops, retries, or an agent that acts repeatedly. |
| No branching control flow is required.        | The next step depends on the model's decision.             |
| State is trivial or per-request.              | You need durable memory, sessions, or human-in-the-loop.   |

They compose well: LangGraph **nodes** are frequently just LCEL chains.

## A quick best-practices checklist

- ✅ Design the **State** first; annotate accumulating fields (like `messages`) with a **reducer**.
- ✅ Have nodes return **small, partial** state updates.
- ✅ Express decisions with **conditional edges**, not tangled logic inside nodes.
- ✅ Add a **checkpointer** and use `thread_id` for memory and durability.
- ✅ Use **interrupts** to gate any real-world side effect behind human approval.
- ✅ Prefer **prebuilt agents** for standard cases; hand-build only when you need the control.
- ✅ Turn on **LangSmith / Studio** tracing early — cycles are hard to debug blind.
- ✅ Reach for LangGraph only when a plain **LCEL** chain genuinely isn't enough.

---

# Summary

LangGraph models an LLM application as a **graph over shared state**: **nodes** do the work, **edges** (especially conditional ones) decide what happens next, and **reducers** control how state accumulates. Its defining capability is the **cycle** — the agent loop of _reason → act → observe → repeat_ — backed by **persistence** for memory and durability, and **interrupts** for human oversight.
