import json
from copy import deepcopy
from time import perf_counter

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.errors import GraphRecursionError

# Graph steps include tool execution as well as model calls.
RECURSION_LIMIT = 24


def print_agent_trace(turn: list[BaseMessage], duration: float, before: int) -> None:
    models = requests = results = missing = 0
    inputs = outputs = total = 0
    for message in turn:
        if isinstance(message, AIMessage):
            models += 1
            print(f"Model invocation {models}")
            usage = message.usage_metadata
            if usage is None:
                missing += 1
            else:
                inputs += usage["input_tokens"]
                outputs += usage["output_tokens"]
                total += usage["total_tokens"]

            for call in message.tool_calls:
                requests += 1
                # Only show arguments defined by the read-only machine tools.
                args = {k: v for k, v in call["args"].items() if k in {"machine_id", "status"}}
                print(f"  Request [{call['id']}] {call['name']} {json.dumps(args)}")
        elif isinstance(message, ToolMessage):
            results += 1
            result = message.text if message.status == "success" else "Tool failed"
            print(f"  Result [{message.tool_call_id}] {result}")

    print(f"Nexora: {turn[-1].text}")
    print(f"Model invocations: {models} | Tool requests: {requests} | Tool results: {results}")
    if missing:
        print(f"Usage metadata missing for {missing} of {models} model invocations.")
    print(f"Input tokens: {'unavailable' if missing else inputs}")
    print(f"Output tokens: {'unavailable' if missing else outputs}")
    print(f"Total tokens: {'unavailable' if missing else total}")
    print(f"Client-side execution duration: {duration:.3f} s")
    print(f"Agent history: {before} before, {before + len(turn)} after")


def run_agent(agent: Runnable, history: list[BaseMessage], question: str) -> None:
    """Commit the graph's full history only after it returns a final answer."""
    before = len(history)
    messages = [*deepcopy(history), HumanMessage(content=question)]
    start = perf_counter()
    try:
        state = agent.invoke({"messages": messages}, config={"recursion_limit": RECURSION_LIMIT})
    except GraphRecursionError:
        print("Agent reached its graph step limit. History unchanged.")
        return
    except Exception as error:
        print(f"Agent request failed ({type(error).__name__}). History unchanged.")
        return
    duration = perf_counter() - start

    updated = state["messages"]
    turn = updated[before:]
    final = turn[-1] if turn else None
    if (
        not isinstance(final, AIMessage)
        or final.tool_calls
        or final.invalid_tool_calls
        or not final.text
    ):
        print("Agent returned no complete answer. History unchanged.")
        return
    print_agent_trace(turn, duration, before)
    history[:] = updated
