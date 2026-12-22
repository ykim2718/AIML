# Prefect In An AI Agent Backend
Version 59 | Created: 2026-09-27 | Updated: 2026-12-22 11:22 CST<br>
337 lines | Reading: ~30 min | Understanding: ~1.5 h (senior science and engineering undergraduate)

- [1. Purpose](#1-purpose)
- [2. Summary](#2-summary)
- [3. Taxonomy and its Hierarchy](#3-taxonomy-and-its-hierarchy)
  - [3.1 Comparison](#31-comparison)
- [4. Backend Composition](#4-backend-composition)
- [5. Benchmarking](#5-benchmarking)
  - [5.1 Criteria](#51-criteria)
  - [5.2 Comparison](#52-comparison)
- [6. Strength](#6-strength)
- [7. Application](#7-application)
- [References](#references)
- [Appendix A. Terminology](#appendix-a-terminology)
- [Appendix B. What Prefect Does In An Agent Backend](#appendix-b-what-prefect-does-in-an-agent-backend)
- [Appendix C. How An Event Trigger Is Done In Prefect](#appendix-c-how-an-event-trigger-is-done-in-prefect)
- [Appendix D. Agent Frameworks In Use As Of September 2026](#appendix-d-agent-frameworks-in-use-as-of-september-2026)

## 1. Purpose

- **Problem Statement**: No account exists of how a Prefect workflow is used to build an AI agent or an AI orchestrator, or of where using it creates a strength.
- **Goal**: Split the frontend and backend roles of an AI orchestrator and an AI agent, and state what Prefect can specially do for the backend role and how it does it, so as to produce the benchmarking material a manager or a designer consults.
- **Non-Goal**: Designing an agent's prompt and its tools is not covered, the implementation Python code is not given, and no comparison is made with orchestrators other than Prefect (Airflow, Temporal, Dagster and the like).

## 2. Summary

An AI agent backend carries three responsibilities that decide what starts a run, how many calls run at once, and what ran. Those three together are the orchestrator [[1](#ref-1)], and Prefect is the product that carries them. Wrapping a tool call as a task puts the point a stopped run resumes from and the retry of a failed step on Prefect as well, while the LLM call that picks the next action and the Python code inside a tool stay with the agent framework. [Fig 1](#fig-1) draws where the orchestrator sits inside the backend. An agent framework does the work inside one run only, so without Prefect the backend engineer implements those three in Python code. Six of the ten functions in [Table 3](#table-3) — suspension, idempotent rerun, declared rate limiting, per-step observability, one admission path and ML pipeline integration — together with orchestrator scope, access control and inbound events make the nine criteria a benchmarking sheet compares products on.

The frontend keeps its three roles when Prefect is used and gains one duty: the answer a paused run waits for arrives through the frontend. The agent framework the comparison is made against is LangGraph, chosen because its checkpointer and its node retry policy, the two entries the `Without Prefect` column of [Table 3](#table-3) rests on, are stated in vendor documentation [[2](#ref-2)]; the other frameworks in use are listed in [Appendix D](#appendix-d-agent-frameworks-in-use-as-of-september-2026). [Appendix B](#appendix-b-what-prefect-does-in-an-agent-backend) lists the nine things Prefect does inside an agent backend and the three it leaves to the agent framework and the API server, and [Appendix C](#appendix-c-how-an-event-trigger-is-done-in-prefect) shows how the event trigger among them is attached.

## 3. Taxonomy and its Hierarchy

The frontend's work ends once it has put the user's request into the form the backend accepts, and the backend takes over at the first LLM call, so the backend runs the reasoning loop. Ten responsibilities split across the two layers, three on the frontend and seven on the backend, of which admission, throughput and record are the orchestrator. The seven are ordered by the scope each one has to hold: one step, one run, or every run at once.

Scope is what decides who carries a responsibility. A framework runs inside one graph run, so it covers the one-step and one-run responsibilities; the orchestrator is the part that carries the three every-run responsibilities, namely admission, throughput and record. The ten roles, the layer of each, and what each one decides are drawn in [Fig 1](#fig-1).

```text
LAYER          ROLE              WHAT THE ROLE DECIDES                        SCOPE       PART

Frontend  >    Intent            What the user asked, in the backend's form   one request
               Approval          The answer a paused run is waiting for       one run
               Presentation      What the user sees of the result             one request
      |   one request crosses the boundary
      v
Backend   >    Reasoning         Which action the LLM picks next              one step    --+
               Tool execution    The action actually carried out              one step      |
               State             The point a stopped run resumes from         one run       |  Agent
               Recovery          Which failed step is retried, and how often  one run     --+
               Admission         What starts a run: request, schedule, event  every run   --+
               Throughput        How many calls run at once, and how fast     every run     |  Orchestrator
               Record            What ran, when, and with which result        every run   --+
```

<a id="fig-1"></a>
Fig 1. The three frontend roles and the seven backend responsibilities ordered by scope, four of them the agent and three the orchestrator

Each time the scope widens, one more place is needed for the state that has to outlive the previous scope. One-step scope needs nothing beyond the process, one-run scope needs a store the process can die without losing, and every-run scope needs a service that outlives every process and reports which runs there were.

### 3.1 Comparison

<a id="table-1"></a>
Table 1. Each role, the part that holds it, and what settles it

| #   | Role           | Part         | Scope       | Settled by                                                       |
| :-: | :------------: | :----------: | :---------: | :--------------------------------------------------------------: |
| 1   | Intent         | Frontend     | One request | The request schema the backend accepts                           |
| 2   | Approval       | Frontend     | One run     | The input form that carries the answer a paused run waits for    |
| 3   | Presentation   | Frontend     | One request | The stream or page the user reads                                |
| 4   | Reasoning      | Agent        | One step    | The LLM call and the tool choice that call returns               |
| 5   | Tool execution | Agent        | One step    | The Python function the chosen tool names                        |
| 6   | State          | Agent        | One run     | The checkpoint a resumed run reads                               |
| 7   | Recovery       | Agent        | One run     | The retry count, and the finished steps a rerun skips            |
| 8   | Admission      | Orchestrator | Every run   | The deployment and the request, schedule or event that starts it |
| 9   | Throughput     | Orchestrator | Every run   | The concurrency limit and the call rate                          |
| 10  | Record         | Orchestrator | Every run   | The run history each step writes                                 |

No agent framework carries the three orchestrator rows, so a design names a product on those rows and writes Python code on the others.

🌳 Prefect carries all three orchestrator roles — #8 Admission, #9 Throughput and #10 Record — and, once a tool call is wrapped as a task, the retries and the result caching of #6 State and #7 Recovery as well. It does not carry #4 Reasoning or #5 Tool execution, which is why the LLM call that picks the next action and the Python code inside a tool stay with the agent framework.

## 4. Backend Composition

The two compositions run the same reasoning loop and differ in where that loop lives. Without Prefect the loop runs inside the process that answered the request; with Prefect the loop is a flow that a worker starts on the infrastructure its work pool names, and the request only asks for that flow to start. The two are drawn in [Fig 2](#fig-2).

```text
WITHOUT PREFECT                        WITH PREFECT (self-hosted)

[ HTTP request ]                       [ HTTP request ]  [ Schedule ]  [ Event ]
       |                                      |               |            |
       v                                      +-------+-------+------------+
[ Web process ]                                       |
       |                                              v
       +--> agent loop, in-process              [ Prefect Server ]
       +--> RetryPolicy on a node                 API, UI, scheduler,
       +--> checkpointer -> DB                    events and automations
       |                                                |
       v                                                v   run queued in a work pool
[ Response ]                                      [ Worker polls the pool ]
                                                        |
written by hand beside the web process:                 v
   cron or a queue, for schedules             [ Flow: the agent loop ]
   a semaphore, for the call rate                       |
   a log table, for the run history                     +--> Task per tool call
   a guard, so a rerun skips done work                  |      retries, cache, rate limit
                                                        +--> pause or suspend for input
                                                        +--> checkpointer -> DB
                                                        |
                                                        v
                                               [ Response, and a run record ]
```

<a id="fig-2"></a>
Fig 2. The same backend without Prefect and with a self-hosted Prefect Server

An agent framework covers the four inner responsibilities of [Fig 1](#fig-1) and leaves the orchestrator's three to the backend engineer. A checkpointer saves a snapshot of the graph state at every super-step under a thread id, which is what lets a stopped run resume and what lets a human interrupt, inspect and approve a step, and a retry policy attached to a node retries it with exponential backoff [[2](#ref-2)]. The backend engineer then writes and maintains a scheduler, a semaphore and a log table.

Prefect fills the same three with a server and a worker, and the agent loop becomes a flow whose tool calls are tasks. A deployment states where, when and how the flow runs, which turns the loop into an entity the API manages, triggered by a schedule, the UI, an automation or the REST API, while a work pool names the infrastructure and a worker polls the pool and starts the run on it [[3](#ref-3)]. The self-hosted server carries the API, the UI, scheduling, work pools, and the events and automations engine [[4](#ref-4)]. The official integration between Prefect and Pydantic AI wraps the tools as tasks, so the backend engineer does not write that Python code: tools become tasks automatically, each with its own retries, its own cached result and its own line in the run history [[5](#ref-5)]. This is where #6 State and #7 Recovery of [Table 1](#table-1) come onto Prefect alongside the orchestrator rows.

## 5. Benchmarking

A benchmarking sheet compares two things. [Table 2](#table-2) holds the criteria products are compared on, with Prefect's answer to each, and [Table 3](#table-3) holds the difference between a backend with Prefect and the same backend without it.

### 5.1 Criteria

The nine rows of [Table 2](#table-2) are the criteria a benchmarking sheet compares products on, and the `Prefect` column holds Prefect's answer to each.

<a id="table-2"></a>
Table 2. The benchmarking criteria, with Prefect's answer to each

| #   | Criterion               | Criterion details                                                          | Prefect                           |
| :-: | :---------------------: | :------------------------------------------------------------------------: | :-------------------------------: |
| 1   | Orchestrator scope      | Which of admission, throughput and record the product carries              | Admission, throughput and record  |
| 2   | Suspension              | What a run waiting for a person holds open                                 | Nothing, the process exits        |
| 3   | Idempotent rerun        | What a rerun does with work already done                                   | The previous result, loaded       |
| 4   | Rate limiting           | How the call rate is bounded                                               | Declared, in any Python code      |
| 5   | Per-step observability  | How far down a failure is located                                          | The one tool call                 |
| 6   | One admission path      | How many Python code paths the triggers need                               | One deployment                    |
| 7   | ML pipeline integration | Whether the same product also runs the retraining and deployment pipelines | It does                           |
| 8   | Access control          | What guards the API and the UI                                             | Nothing in the open source server |
| 9   | Inbound events          | How an outside system starts a run                                         | A Cloud webhook, or a relay       |

A row the product does not answer is filled by the backend engineer in Python code.

### 5.2 Comparison

Ten functions are needed in either composition, and [Table 3](#table-3) sets out what holds each one on each side. The `Without Prefect` column is the composition that uses only an agent framework, and the `With Prefect` column is that same framework with Prefect added on top of it. An agent framework is the Python library a backend engineer writes the LLM call and tool selection loop into, and this document uses LangGraph as that framework [[2](#ref-2)].

<a id="table-3"></a>
Table 3. The same function in each composition

| #   | Function                | Without Prefect                                                             | With Prefect                                                                                 |
| :-: | :---------------------: | :-------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| 1   | Step retry              | A retry policy on a node, inside one graph run                              | `retries` and `retry_delay_seconds` on every task                                            |
| 2   | Resume after a crash    | The checkpointer replays the thread from its last super-step                | The framework's checkpointer, and the run state the Prefect server holds                     |
| 3   | Human approval          | An interrupt, and a resume call the backend engineer routes                 | `pause_flow_run` with `wait_for_input`, answered by API                                      |
| 4   | Where a run executes    | The web process that answered                                               | A work pool, with a worker polling it                                                        |
| 5   | Suspension              | The web process holds the thread and waits for the person                   | `suspend_flow_run` exits, and the run starts again when the input arrives                    |
| 6   | Idempotent rerun        | The backend engineer writes the skip condition into the node                | Result caching loads the previous result instead of running again                            |
| 7   | Rate limiting           | The backend engineer writes a semaphore to bound the calls                  | A global concurrency limit and a rate limit                                                  |
| 8   | Per-step observability  | The backend engineer builds a log table and writes each step to it          | Every flow run and task run, in the server's UI                                              |
| 9   | One admission path      | The backend engineer connects each trigger to the run by hand               | One deployment, on a request, a schedule or an automation                                    |
| 10  | ML pipeline integration | The backend engineer runs retraining and deployment on a separate scheduler | Retraining, deployment and the agent run as flows on one server, each able to start the next |

Nine of the ten rows are met by the Prefect API calls and settings named in the `With Prefect` column alone, and #2 uses the agent framework's checkpointer alongside them. The framework keeps a part in all ten rows: what Prefect wraps is that framework's loop and its tool code, and the framework side is what decides where a run pauses, which results may be cached, and what counts as one step.

## 6. Strength

In rows #5 to #10 of [Table 3](#table-3) the agent framework does not do the work itself. The backend engineer fills those rows with Python code written by hand, or leaves them undone. Those six rows are what separates one product from another on a benchmarking sheet, and the six are listed below under the same names, each with what Prefect does in its place.

- **Suspension**: `pause_flow_run` keeps the flow alive while it waits, and `suspend_flow_run` exits so the infrastructure can be taken down, with the run started again when the input arrives [[6](#ref-6)]. A HITL step that waits a day occupies no process at all.
- **Idempotent rerun**: Prefect's transactional orchestration loads the previous result instead of running again when the context is identical [[5](#ref-5)]. Under that idempotency a retried agent run does not pay the LLM twice for the same tool call.
- **Rate limiting**: a global concurrency limit bounds how many calls are in flight, and a rate limit paces them by a slot decay per second [[7](#ref-7)]. Both work in Python code outside a flow, so a tool never wrapped as a task stays bounded too.
- **Per-step observability**: each tool call is a task, so each one appears in the run history and is retried on its own [[5](#ref-5)]. The failure report carries which tool call failed on which input, not only that an agent run failed.
- **One admission path**: one deployment answers an interactive request, a nightly schedule and an event-driven automation [[3](#ref-3)]. The overnight batch and the chat request run the same Python code rather than two copies.
- **ML pipeline integration**: retraining, deployment and the agent run as flows on one server, and the state of a finished flow starts the next [[8](#ref-8)]. Retraining and the agent need not sit in two systems with a bridge written between them.

## 7. Application

Prefect is favourable for a backend whose agent run continues after the HTTP response has gone out, and unfavourable for one whose run ends with that response. The HTTP response here is the backend's reply to one frontend request: sending it closes that request's connection, and the web process that took the request moves on to the next one. The three conditions below decide which case a design is in.

1. **Assumption**: the backend may own a process of its own. A worker is a client-side process that polls a work pool and starts runs on infrastructure [[3](#ref-3)], so a deployment target that forbids a long-lived process cannot host the worker and the composition of [Fig 2](#fig-2) does not hold.
2. **Breaking condition**: authentication. The open source server carries no users and no authentication, so anyone who reaches the UI or the API has full access to the server [[4](#ref-4)]; a self-hosted server therefore sits inside a private network or behind an authenticating proxy. Webhooks are a Prefect Cloud feature [[4](#ref-4)], so a self-hosted backend that must start runs from an outside system must write the endpoint that relays those events to the API.
3. **Exclusion**: an agent whose run is one LLM call and whose result nobody looks up later. The server and the worker are two components to operate, and a run that ends with the HTTP response leaves them no state to hold.

## References

<a id="ref-1"></a>
[1] GitHub. [What is Workflow Orchestration?](https://github.com/resources/articles/what-is-workflow-orchestration).<br>
<a id="ref-2"></a>
[2] LangChain. [Checkpointers](https://docs.langchain.com/oss/python/langgraph/checkpointers). LangGraph documentation.<br>
<a id="ref-3"></a>
[3] Prefect. [Deployments](https://docs.prefect.io/v3/concepts/deployments). Prefect 3 documentation.<br>
<a id="ref-4"></a>
[4] Prefect. [Cloud vs OSS feature comparison](https://www.prefect.io/compare/prefect-oss).<br>
<a id="ref-5"></a>
[5] Pydantic. [Durable execution with Prefect](https://pydantic.dev/docs/ai/integrations/durable_execution/prefect/). Pydantic AI documentation.<br>
<a id="ref-6"></a>
[6] Prefect. [How to write interactive workflows](https://docs.prefect.io/v3/advanced/interactive). Prefect 3 documentation.<br>
<a id="ref-7"></a>
[7] Prefect. [How to apply global concurrency and rate limits](https://docs.prefect.io/v3/how-to-guides/workflows/global-concurrency-limits). Prefect 3 documentation.<br>
<a id="ref-8"></a>
[8] Prefect. [Define event triggers](https://docs.prefect.io/v3/concepts/event-triggers). Prefect 3 documentation.<br>
<a id="ref-9"></a>
[9] LangChain. [The best AI agent frameworks in 2026](https://www.langchain.com/resources/ai-agent-frameworks).<br>
<a id="ref-10"></a>
[10] Prefect. [The only orchestrator built for AI agents](https://www.prefect.io/solutions/agents).

---

## Appendix A. Terminology

- **Agent framework**: the Python library a backend engineer writes the LLM call and tool selection loop into, such as LangGraph.
- **Automation**: the Prefect rule that starts a preset action when a matching event arrives.
- **Checkpointer**: the component that saves graph state at each step so that a stopped run resumes from it.
- **Deployment**: a flow with where, when and how it runs attached, which makes it an entity the API manages.
- **FDC (Fault Detection and Classification)**: the fab system that watches equipment sensor traces and raises an alarm when one leaves its limits.
- **Flow**: the function Prefect treats as one run.
- **HITL (Human In The Loop)**: a run that waits for a person's input before it continues.
- **Idempotency**: the property that running again with the same input leaves the same result and the same side effects as running once.
- **Jinja**: the template syntax Prefect substitutes event values into a flow's parameters with.
- **K8s (Kubernetes)**: the container platform a work pool can run flow runs on.
- **Orchestrator**: the part of a backend that carries every run rather than one: what starts a run, how many calls run at once, and what the run history keeps.
- **Prefect Server**: the self-hosted orchestration backend holding the API, the UI, the scheduler, and events and automations.
- **RAG (Retrieval Augmented Generation)**: answering with documents retrieved at query time and handed to the LLM beside the question.
- **Rate limit**: the ceiling on how many calls may leave within a span of time.
- **Result caching**: loading a previous result for an identical input instead of executing again.
- **Super-step**: the execution unit a graph saves one state snapshot for.
- **Task**: the unit inside a flow that Prefect retries, caches and records on its own.
- **Thread**: the unit a checkpointer collects one conversation's state under.
- **VM (Virtual Metrology)**: predicting a measurement from process sensor data instead of measuring it.
- **Work pool**: the Prefect setting that names the infrastructure flow runs execute on.
- **Worker**: the client-side process that polls a work pool and starts each scheduled run on that infrastructure.

## Appendix B. What Prefect Does In An Agent Backend

Each item below is something Prefect does inside an agent backend, and the parenthesis at the end names the [Table 3](#table-3) function the item belongs to.

1. Durable execution: it caches LLM and tool calls per task, and resumes from that point on a failure (#2 Resume after a crash, #6 Idempotent rerun).
2. Retry and timeout: it applies a retry policy and a timeout per call, against an LLM API outage or a tool error (#1 Step retry).
3. Event trigger: it runs an agent automatically when an event such as an FDC alarm or a drift detection arrives (#9 One admission path).
4. Scheduling: it runs the regular analysis and report agents on a schedule (#9 One admission path).
5. Distributed execution: it distributes runs to K8s nodes or GPU workers (#4 Where a run executes).
6. Observability: it tracks run history, logs and state in the UI (#8 Per-step observability).
7. Human-in-the-loop waiting: with `pause_flow_run` it stops until the approval arrives, then resumes (#3 Human approval, #5 Suspension).
8. ML pipeline integration: it operates retraining, deployment and agent execution together (#10 ML pipeline integration).
9. Rate limiting: it bounds the calls in flight and the calls per second by declaration, against an LLM API rate limit (#7 Rate limiting).

What it does not do itself: the LLM inference logic, memory and RAG, and real-time conversation serving are carried by the agent framework and the API server.

## Appendix C. How An Event Trigger Is Done In Prefect

The trigger is set up in two steps. `emit_event` publishes the event, and a `DeploymentEventTrigger` or an automation receives it and runs the flow [[8](#ref-8)].

**1. Emit the event** — on the FDC system or the collector side.

```python
from prefect.events import emit_event

emit_event(
    event="fdc.alarm.raised",
    resource={"prefect.resource.id": "tool.ETCH01.TG1"},
    payload={"wafer_id": "W123", "sensor": "RF_power", "severity": "high"},
)
```

**2. Run the agent flow from a trigger**

```python
from prefect import flow
from prefect.events import DeploymentEventTrigger


@flow
def fdc_agent(tool_id: str, wafer_id: str, sensor: str):
    ...  # agent analysis, then the report and the notification


if __name__ == "__main__":
    fdc_agent.serve(
        name="fdc-agent",
        triggers=[
            DeploymentEventTrigger(
                expect={"fdc.alarm.raised"},
                match={"prefect.resource.id": "tool.*"},
                parameters={  # Jinja injects the event values into the flow parameters
                    "tool_id": "{{ event.resource.id }}",
                    "wafer_id": "{{ event.payload.wafer_id }}",
                    "sensor": "{{ event.payload.sensor }}",
                },
            )
        ],
    )
```

Table 4. Trigger types

| #   | Type                | Use                                                                    | Setting                                              |
| :-: | :-----------------: | :--------------------------------------------------------------------: | :--------------------------------------------------: |
| 1   | Reactive            | Runs as soon as the event occurs                                       | The default                                          |
| 2   | Threshold           | Runs once N have accumulated, such as three alarms within ten minutes  | `threshold=3`, `within=timedelta(minutes=10)`        |
| 3   | Proactive           | Runs when the event does not arrive, such as collection having stopped | `posture="Proactive"`                                |
| 4   | Compound / Sequence | Runs on a combination or an order of several events                    | `CompoundTrigger`, `SequenceTrigger`                 |
| 5   | Flow state          | Runs in sequence after another flow completes or fails                 | `expect={"prefect.flow-run.Completed"}` and the like |

**External systems**

- Prefect Cloud: a webhook takes an outside HTTP request as an event directly.
- Self-hosted (OSS): with no webhook, a FastAPI endpoint or a Kafka or MQ consumer calls `emit_event` to turn the request into an event.

**Fab application**

- An FDC alarm, reactively, to the cause analysis agent
- Three VM error excursions within ten minutes, on threshold, to the retraining flow
- Sensor data unreceived for thirty minutes, proactively, to the equipment check notice
- Retraining completed, on flow state, to the validation agent and the report

## Appendix D. Agent Frameworks In Use As Of September 2026

The framework this document compares against is #1 LangGraph, and chapter 2 says why it was chosen. Each date is the product's public announcement [[9](#ref-9)].

Table 5. Agent frameworks and when each was first announced

| #   | Framework                 | Framework details                                                                      | Announced |
| :-: | :-----------------------: | :------------------------------------------------------------------------------------: | :-------: |
| 1   | LangGraph                 | Holds state as a graph. The default where an audit trail and human approval are needed | 2024-01   |
| 2   | CrewAI                    | Binds several role-playing agents into a team. Fastest to a prototype                  | 2024-01   |
| 3   | OpenAI Agents SDK         | The model drives the loop. The least extra work if the work is GPT-centred             | 2025-03   |
| 4   | Google ADK                | Strong on multimodal. Announced at Google Cloud NEXT 2025                              | 2025-04   |
| 5   | Claude Agent SDK          | The agent harness behind Claude Code, renamed from the Claude Code SDK                 | 2025-09   |
| 6   | Microsoft Agent Framework | Graph based. The choice in an Azure and .NET environment                               | 2026-04   |
| 7   | Pydantic AI               | Type-safe Python. V2 carries durable execution                                         | 2026-06   |

#7 Pydantic AI and Prefect are two products used separately, and a package that joins them is published [[5](#ref-5)]. Installing that package runs an agent written with Pydantic AI as a Prefect flow and makes that agent's tools Prefect tasks, so the wrapping Python code does not have to be written by hand. Neither product has absorbed the other, and neither uses the other inside itself.

Of the seven, #7 Pydantic AI is the only one with a package dedicated to that join; for the others the backend engineer writes the wrapping. Prefect treats a flow as a Python function, so it runs Pydantic AI, LangGraph and any other Python agent framework [[10](#ref-10)].
