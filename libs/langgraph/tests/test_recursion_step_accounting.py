"""Regression tests for per-invocation recursion step accounting.

The recursion limit is a budget for one invocation (one `invoke`/`stream`
call), not for the whole thread. A long-lived conversation that stops at an
interrupt every few supersteps and resumes on the next user turn must
therefore start each turn with the full budget and with run-local step
numbering. The thread-wide checkpoint step keeps advancing for
persistence/ordering, but it must not leak into the recursion guard or into
the step exposed to nodes (`langgraph_step` and the `RemainingSteps`/
`IsLastStep` managed values).
"""

import asyncio
from operator import add
from typing import Annotated

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from typing_extensions import TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.managed import IsLastStep, RemainingSteps
from langgraph.types import Command, interrupt


def test_recursion_limit_boundary_aligns_with_managed_steps() -> None:
    class State(TypedDict):
        n: int
        is_last_step: IsLastStep

    calls: list[bool] = []

    def step(state: State) -> dict:
        calls.append(state["is_last_step"])
        return {"n": state["n"] + 1}

    builder = StateGraph(State)
    builder.add_node("a", step)
    builder.add_node("b", step)
    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    graph = builder.compile(checkpointer=InMemorySaver())

    config = {"configurable": {"thread_id": "boundary-2"}, "recursion_limit": 2}
    with pytest.raises(GraphRecursionError):
        graph.invoke({"n": 0}, config)
    # The step reported as the last allowed one (is_last_step=True) is the
    # only user node that runs; the step at the limit stays pending.
    assert calls == [True]
    assert graph.get_state(config).next == ("b",)

    calls.clear()
    assert graph.invoke(
        {"n": 0}, {"configurable": {"thread_id": "boundary-3"}, "recursion_limit": 3}
    ) == {"n": 2}
    assert calls == [False, True]


class _ChatState(TypedDict):
    msgs: Annotated[list[str], add]
    remaining_steps: RemainingSteps
    is_last_step: IsLastStep


def _build_chat_graph(
    observations: list[tuple[int, str, int, int, bool]], round_holder: dict
):
    def plan(state: _ChatState, config) -> dict:
        observations.append(
            (
                round_holder["round"],
                "plan",
                config["metadata"]["langgraph_step"],
                state["remaining_steps"],
                state["is_last_step"],
            )
        )
        return {"msgs": ["plan"]}

    def act(state: _ChatState, config) -> dict:
        observations.append(
            (
                round_holder["round"],
                "act",
                config["metadata"]["langgraph_step"],
                state["remaining_steps"],
                state["is_last_step"],
            )
        )
        return {"msgs": ["act"]}

    def confirm(state: _ChatState, config) -> dict:
        observations.append(
            (
                round_holder["round"],
                "confirm",
                config["metadata"]["langgraph_step"],
                state["remaining_steps"],
                state["is_last_step"],
            )
        )
        answer = interrupt({"ask": "confirm"})
        return {"msgs": [f"confirmed:{answer}"]}

    graph = StateGraph(_ChatState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("confirm", confirm)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "confirm")
    graph.add_edge("confirm", "plan")
    return graph.compile(checkpointer=InMemorySaver())


def _assert_round_resets(
    observations: list[tuple[int, str, int, int, bool]], limit: int, rounds: int
) -> None:
    # The fresh first turn starts its first user node at run step 1 with the
    # full budget minus the current step.
    first_turn = [obs for obs in observations if obs[0] == 1]
    assert first_turn[0][2] == 1
    assert first_turn[0][3] == limit - 1

    # Every resume turn re-enters at run step 1 (the interrupted node is the
    # first task of the new invocation) with the full remaining budget.
    for round_number in range(2, rounds + 1):
        round_obs = [obs for obs in observations if obs[0] == round_number]
        assert round_obs, f"round {round_number} produced no node observations"
        first = round_obs[0]
        assert first[1] == "confirm"
        assert first[2] == 1, (round_number, first)
        assert first[3] == limit - 1, (round_number, first)
        assert all(obs[2] <= limit for obs in round_obs)


def test_recursion_budget_resets_across_sync_turns() -> None:
    limit = 10
    rounds = 12
    observations: list[tuple[int, str, int, int, bool]] = []
    round_holder = {"round": 0}
    app = _build_chat_graph(observations, round_holder)
    config = {
        "configurable": {"thread_id": "chat-sync-accounting"},
        "recursion_limit": limit,
    }

    for round_number in range(1, rounds + 1):
        round_holder["round"] = round_number
        if round_number == 1:
            app.invoke({"msgs": [f"q{round_number}"]}, config)
        else:
            app.invoke(Command(resume=f"yes{round_number}"), config)
        snapshot = app.get_state(config)
        assert any(task.interrupts for task in snapshot.tasks)

    _assert_round_resets(observations, limit, rounds)

    # The persisted thread-wide step keeps accumulating well past the limit;
    # the guard must not compare that cumulative number with the per-call limit.
    latest = app.checkpointer.get_tuple(config)
    assert latest is not None
    assert latest.metadata["step"] > limit


async def _async_chat_rounds() -> None:
    limit = 10
    rounds = 8
    observations: list[tuple[int, str, int, int, bool]] = []
    round_holder = {"round": 0}
    app = _build_chat_graph(observations, round_holder)
    config = {
        "configurable": {"thread_id": "chat-async-accounting"},
        "recursion_limit": limit,
    }

    for round_number in range(1, rounds + 1):
        round_holder["round"] = round_number
        if round_number == 1:
            await app.ainvoke({"msgs": [f"q{round_number}"]}, config)
        else:
            await app.ainvoke(Command(resume=f"yes{round_number}"), config)
        snapshot = await app.aget_state(config)
        assert any(task.interrupts for task in snapshot.tasks)

    _assert_round_resets(observations, limit, rounds)


def test_recursion_budget_resets_across_async_turns() -> None:
    asyncio.run(_async_chat_rounds())


def test_subgraph_has_independent_step_accounting() -> None:
    inner_steps = 12
    limit = 25
    inner_observations: list[tuple[int, int, int]] = []

    class InnerState(TypedDict):
        y: int
        remaining_steps: RemainingSteps

    def inner_node(state: InnerState, config) -> dict:
        y = state.get("y", 0) + 1
        inner_observations.append(
            (config["metadata"]["langgraph_step"], state["remaining_steps"], y)
        )
        return {"y": y}

    inner = StateGraph(InnerState)
    inner.add_node("i", inner_node)
    inner.add_edge(START, "i")
    inner.add_conditional_edges(
        "i",
        lambda state: "i" if state.get("y", 0) < inner_steps else END,
        {"i": "i", END: END},
    )
    inner_app = inner.compile(checkpointer=InMemorySaver())

    class OuterState(TypedDict):
        x: int

    def outer_node(name: str):
        def node(state: OuterState) -> dict:
            return {"x": state.get("x", 0) + 1}

        node.__name__ = name
        return node

    outer = StateGraph(OuterState)
    outer.add_node("oa", outer_node("oa"))
    outer.add_node("ob", outer_node("ob"))
    outer.add_node("oc", outer_node("oc"))
    outer.add_node("sub", inner_app)
    outer.add_edge(START, "oa")
    outer.add_edge("oa", "ob")
    outer.add_edge("ob", "oc")
    outer.add_edge("oc", "sub")
    outer.add_edge("sub", END)
    app = outer.compile(checkpointer=InMemorySaver())

    result = app.invoke(
        {"x": 0},
        {"configurable": {"thread_id": "nested-accounting"}, "recursion_limit": limit},
    )

    assert result == {"x": 3}
    assert [observation[2] for observation in inner_observations] == list(
        range(1, inner_steps + 1)
    )
    # The subgraph numbers its own supersteps from 1 and gets the full budget
    # even though the outer graph already ran three supersteps.
    assert inner_observations[0][0] == 1
    assert inner_observations[0][1] == limit - 1
    assert inner_observations[-1][0] == inner_steps
