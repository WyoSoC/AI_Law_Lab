"""Experiment manager: configure, launch, and record experiment runs.

A run snapshots its experiment's config at launch, so editing an experiment later never
rewrites the conditions a past result was produced under. That property is what makes
results in this system citable in a paper.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from . import accounts, seats
from .agent_spec import check_cast, normalize_agent, played_by_person, seat_cast
from .config import settings
from .db import fetch_all, fetch_one, get_pool, jsonb
from .graphs.agentic_workflow import build_agentic_graph, deadline_check
from .graphs.document_analysis import build_document_graph
from .graphs.roleplay import build_roleplay_graph
from .graphs.state import RunContext
from .grounding import SourceLedger
from .models import chat_models
from .network_tools import OnlineReader, fetch_library_name, web_search_ready
from .rag import Libraries, all_run_library_names, pin_libraries, run_library_names, wanted_versions
from .research import (
    brief_of,
    candidate_libraries,
    check_research_model,
    draft_plan,
    normalize_plan,
    research_settings,
)
from .router import get_router
from .tools import default_registry
from .tracing import Tracer, run_metrics

log = logging.getLogger(__name__)

MODES = ("document_analysis", "agentic_workflow", "roleplay")

# Graphs are stateless and compiled once at import; only RunContext varies per run.
_GRAPHS = {
    "document_analysis": build_document_graph(),
    "agentic_workflow": build_agentic_graph(),
    "roleplay": build_roleplay_graph(),
}


# ---------------------------------------------------------------- experiments


async def create_experiment(name: str, mode: str, description: str = "",
                            config: dict | None = None, created_by: str = "unknown",
                            owner_id: Any = None) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    return await fetch_one(
        "INSERT INTO experiments (name, mode, description, config, created_by, owner_id) "
        "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
        (name, mode, description, jsonb(config or {}), created_by, owner_id),
    )


_LIST_SQL = (
    "SELECT e.*, "
    "  (SELECT COUNT(*) FROM runs r WHERE r.experiment_id = e.id) AS run_count, "
    "  (SELECT MAX(r.created_at) FROM runs r WHERE r.experiment_id = e.id) AS last_run "
    "FROM experiments e "
)


async def list_experiments() -> list[dict]:
    """Experiments in use, newest first. Trashed ones are listed by list_trash()."""
    return await fetch_all(_LIST_SQL + "WHERE e.deleted_at IS NULL ORDER BY e.created_at DESC")


async def get_experiment(experiment_id: str) -> dict | None:
    """An experiment whether or not it is in the trash, so links to it keep working."""
    return await fetch_one("SELECT * FROM experiments WHERE id=%s", (experiment_id,))


# ---------------------------------------------------------------- trash
#
# Deleting an experiment is two steps. Moving it to the trash only hides it: its runs,
# traces and results stay, and it can be restored. Deleting it for good removes all of
# that (runs cascade), which is why only an experiment already in the trash can be.


class ExperimentBusy(Exception):
    """The experiment has a run in progress, so it cannot be trashed or deleted."""


async def _active_runs(experiment_id: str) -> int:
    row = await fetch_one(
        "SELECT COUNT(*) AS n FROM runs WHERE experiment_id=%s "
        "AND status IN ('pending', 'running')", (experiment_id,))
    return row["n"] if row else 0


async def list_trash() -> list[dict]:
    return await fetch_all(_LIST_SQL + "WHERE e.deleted_at IS NOT NULL ORDER BY e.deleted_at DESC")


async def trash_count() -> int:
    row = await fetch_one("SELECT COUNT(*) AS n FROM experiments WHERE deleted_at IS NOT NULL")
    return row["n"] if row else 0


async def trash_experiment(experiment_id: str) -> dict | None:
    """Move an experiment to the trash. Returns it, or None if there is no such experiment."""
    if await _active_runs(experiment_id):
        raise ExperimentBusy("A run of this experiment is still in progress. "
                             "Wait for it to finish before moving the experiment to the trash.")
    return await fetch_one(
        "UPDATE experiments SET deleted_at = COALESCE(deleted_at, now()) WHERE id=%s RETURNING *",
        (experiment_id,))


async def restore_experiment(experiment_id: str) -> dict | None:
    return await fetch_one(
        "UPDATE experiments SET deleted_at = NULL WHERE id=%s RETURNING *", (experiment_id,))


async def delete_experiment(experiment_id: str) -> dict | None:
    """Delete a trashed experiment for good, with its runs, traces and citations.
    Returns None if it does not exist or is not in the trash."""
    if await _active_runs(experiment_id):
        raise ExperimentBusy("A run of this experiment is still in progress.")
    return await fetch_one(
        "DELETE FROM experiments WHERE id=%s AND deleted_at IS NOT NULL RETURNING id, name",
        (experiment_id,))


async def empty_trash() -> int:
    """Delete every trashed experiment that has no run in progress. Returns how many."""
    rows = await fetch_all(
        "DELETE FROM experiments e WHERE e.deleted_at IS NOT NULL AND NOT EXISTS ("
        "  SELECT 1 FROM runs r WHERE r.experiment_id = e.id "
        "  AND r.status IN ('pending', 'running')) RETURNING e.id")
    return len(rows)


# ---------------------------------------------------------------- runs


async def create_run(experiment_id: str, inputs: dict | None = None,
                     launched_by: Any = None) -> dict:
    exp = await get_experiment(experiment_id)
    if exp is None:
        raise ValueError(f"no such experiment: {experiment_id}")
    if exp.get("deleted_at"):
        raise ValueError("this experiment is in the trash; restore it before running it")
    if exp["mode"] == "agentic_workflow":
        inputs = await _agentic_inputs(exp, inputs or {})
    if exp["mode"] == "roleplay":
        inputs = await _roleplay_inputs(exp, inputs or {}, launched_by)
    names = all_run_library_names(exp["mode"], exp["config"] or {}, inputs or {})
    merged = {**(exp["config"] or {}), **(inputs or {})}
    if exp["mode"] == "document_analysis":
        if not str(merged.get("question") or "").strip():
            raise ValueError("Ask a question for this run.")
        if not str(merged.get("document_text") or "").strip() and not names:
            raise ValueError("Give a document to analyze, or choose at least one library to ask.")
    pool = await get_pool()
    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            "INSERT INTO runs (experiment_id, config_snapshot, inputs, status, launched_by) "
            "VALUES (%s,%s,%s,'pending',%s) RETURNING *",
            (experiment_id, jsonb(exp["config"]), jsonb(inputs or {}), launched_by))
        run = await cur.fetchone()
        # Recorded now, before the run starts, so its libraries count as in use (see
        # rag.check_idle); the versions are filled in when it starts.
        for position, name in enumerate(names):
            await cur.execute("INSERT INTO run_libraries (run_id, position, corpus) "
                              "VALUES (%s, %s, %s)", (run["id"], position, name))
    return run


async def _roleplay_inputs(exp: dict, inputs: dict, launched_by: Any) -> dict:
    """A role-play run's inputs as recorded: the model and the person for each role checked
    against what is installed and who has an account. A role the experiment gives to a
    person, with nobody named for it, is given to whoever launches the run."""
    inputs = dict(inputs)
    merged = {**(exp["config"] or {}), **inputs}
    agents = [normalize_agent(a) for a in merged.get("agents") or [] if isinstance(a, dict)]
    ids = {a.get("id") for a in agents}
    installed = {m["name"] for m in await chat_models()}
    models = {k: str(v or "") for k, v in (inputs.get("models") or {}).items() if k in ids}
    for a in agents:
        model = models.get(a.get("id"), a.get("model") or "")
        if model and installed and model not in installed:
            raise ValueError(f"{a.get('name') or a.get('id')} is set to be played by {model}, "
                             "which is not one of the lab's role-play models.")
    raw_players = {k: v for k, v in (inputs.get("players") or {}).items() if k in ids and v}
    for a in agents:
        if played_by_person(a) and a["id"] not in raw_players and a["id"] not in models:
            raw_players[a["id"]] = str(launched_by) if launched_by else "local"
    players: dict[str, dict] = {}
    for aid, who in raw_players.items():
        who = who.get("user") if isinstance(who, dict) else who
        if str(who) == "local":
            if settings.auth_required:
                raise ValueError("Choose a lab member to play each role played by a person.")
            players[aid] = {"user": "local", "name": "Local developer"}
            continue
        user = await accounts.get_user(str(who)) if _uuid_like(str(who)) else None
        if not user or user.get("status") != "active":
            raise ValueError("Each role played by a person needs a lab member with an active "
                             "account.")
        players[aid] = {"user": str(user["id"]), "name": accounts.display_name(user)}
    minutes = inputs.get("reply_minutes")
    for key in ("models", "players", "reply_minutes"):
        inputs.pop(key, None)
    if models:
        inputs["models"] = models
    if players:
        inputs["players"] = players
        minutes = settings.reply_minutes_default if minutes in (None, "") else int(minutes)
        inputs["reply_minutes"] = max(0, min(minutes, settings.reply_minutes_max))
    return inputs


def _uuid_like(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


async def _agentic_inputs(exp: dict, inputs: dict) -> dict:
    """An agentic run's inputs as it will be recorded: with the brief it researches (copied
    from the experiment, so the run keeps it), and the reviewed plan checked against what
    the run may use. The plan's libraries are the libraries the run searches."""
    inputs = dict(inputs)
    brief = brief_of(exp, inputs)
    if not brief:
        raise ValueError("This experiment has no research brief: its description is empty.")
    inputs["brief"] = brief
    rs = research_settings(exp["config"] or {}, inputs)
    await check_research_model(rs["research_model"])
    inputs["research_model"] = rs["research_model"]   # kept with the run, whatever the default becomes
    if inputs.get("plan"):
        candidates = await candidate_libraries(rs["choose_libraries"], rs["libraries"])
        raw = inputs["plan"] if isinstance(inputs["plan"], dict) else {}
        plan = normalize_plan(raw, candidates, rs["use_databases"], rs["use_web"], brief)
        plan["candidates"] = candidates
        for key in ("model", "drafted_in_s"):
            if key in raw:
                plan[key] = raw[key]
        inputs["plan"] = plan
        inputs["libraries"] = plan["libraries"]
    return inputs


_RUN_LIBRARIES = (
    "COALESCE((SELECT jsonb_agg(jsonb_build_object('name', rl.corpus, 'version', rl.version, "
    "  'documents', rl.documents) ORDER BY rl.position) FROM run_libraries rl "
    "  WHERE rl.run_id = r.id), '[]'::jsonb) AS libraries")


async def get_run(run_id: str) -> dict | None:
    """A run, with `libraries`: the libraries it searches, in order, as {name, version,
    documents} (version None until the run starts, or for a library that was empty)."""
    return await fetch_one(
        "SELECT r.*, e.name AS experiment_name, e.mode, "
        "       COALESCE(NULLIF(u.name, ''), u.email) AS launched_by_name, "
        f"      {_RUN_LIBRARIES} "
        "FROM runs r JOIN experiments e ON e.id = r.experiment_id "
        "LEFT JOIN users u ON u.id = r.launched_by WHERE r.id=%s",
        (run_id,),
    )


async def list_runs(experiment_id: str | None = None, limit: int = 50) -> list[dict]:
    if experiment_id:
        return await fetch_all(
            "SELECT r.*, e.name AS experiment_name, e.mode FROM runs r "
            "JOIN experiments e ON e.id = r.experiment_id "
            "WHERE r.experiment_id=%s ORDER BY r.created_at DESC LIMIT %s",
            (experiment_id, limit),
        )
    return await fetch_all(
        "SELECT r.*, e.name AS experiment_name, e.mode FROM runs r "
        "JOIN experiments e ON e.id = r.experiment_id WHERE e.deleted_at IS NULL "
        "ORDER BY r.created_at DESC LIMIT %s",
        (limit,),
    )


async def _set_fields(run_id: str, **fields) -> None:
    sets = ", ".join(f"{k}=%s" for k in fields)
    pool = await get_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(f"UPDATE runs SET {sets} WHERE id=%s", [*fields.values(), run_id])


async def _set_status(run_id: str, status: str, **fields) -> None:
    sets = ["status=%s"]
    params: list[Any] = [status]
    for k, v in fields.items():
        sets.append(f"{k}=%s")
        params.append(v)
    params.append(run_id)
    pool = await get_pool()
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=%s", params)


def _initial_state(mode: str, config: dict, inputs: dict) -> dict:
    """Build the graph's entry state from experiment config + per-run inputs."""
    merged = {**config, **inputs}
    if mode == "document_analysis":
        return {
            "document_title": merged.get("document_title", "(untitled)"),
            "document_text": merged.get("document_text", ""),
            "document_id": merged.get("document_id"),
            "question": merged.get("question", "Summarize this document and flag legal risks."),
            "findings": [],
        }
    if mode == "agentic_workflow":
        return {
            "brief": merged.get("brief", ""),
            "plan": merged.get("plan") or {},
            "document_title": merged.get("document_title", ""),
            "document_text": merged.get("document_text", ""),
            "findings": [],
        }
    if mode == "roleplay":
        max_turns = int(merged.get("max_turns", settings.default_max_turns))
        word_limit = int(merged.get("word_limit", settings.default_word_limit))
        return {
            "scenario": merged.get("scenario", ""),
            "agents": seat_cast(merged.get("agents", []), merged.get("models"),
                                merged.get("players")),
            "transcript": [],
            "turn": 0,
            "max_turns": max(2, min(max_turns, settings.max_turns_limit)),
            "word_limit": max(40, min(word_limit, settings.word_limit_max)),
            "directive": "",
            "last_intervention": 0,
            "ledgers": {},
            # Legal sources are optional for a role-play; with none, turns are as before.
            # These are the shared ones; an agent's own case files travel with the agent.
            "libraries": run_library_names(mode, config, inputs),
            "exhibits": [],
            "done": False,
        }
    raise ValueError(f"unknown mode {mode!r}")


async def execute_run(run_id: str) -> dict:
    """Execute a run to completion, recording trace and result.

    Any failure is written to the run row and re-raised context-free to the caller as a
    status, not an exception -- a failed experiment is a result, and the trace up to the
    failure point is still worth keeping.
    """
    run = await get_run(run_id)
    if run is None:
        raise ValueError(f"no such run: {run_id}")

    mode = run["mode"]
    config = run["config_snapshot"] or {}
    inputs = run["inputs"] or {}

    router = await get_router()
    tracer = Tracer(run_id)
    _running.add(run_id)
    await _set_status(run_id, "running", started_at=datetime.now(UTC))
    await tracer.note(f"run started (mode={mode})")

    try:
        if mode == "agentic_workflow":
            inputs = await _plan_for_run(run, config, inputs, router, tracer)
        libraries = await _libraries_for_run(run_id, mode, config, inputs, router, tracer)
        ctx = RunContext(run_id=run_id, router=router, tracer=tracer, libraries=libraries,
                         config=config)
        if mode == "agentic_workflow":
            reader = await _research_tools(run, ctx, config, inputs)

        graph = _GRAPHS[mode]
        state = _initial_state(mode, config, inputs)
        if mode == "document_analysis" and not state["document_text"].strip() and not libraries:
            raise ValueError("there is no document and the run's libraries hold nothing, so "
                             "there is nothing to answer the question from")
        if mode == "roleplay":
            await _check_roleplay(state, tracer)
            ctx.config = {**config, "stop_requested": lambda: run_id in _stop_requests}
            players = inputs.get("players") or {}
            if players and not await _seat_players(run_id, state, players, inputs, tracer,
                                                   run.get("experiment_name") or ""):
                await tracer.note("stopped before everyone was ready; nothing was played")
                await _set_status(run_id, "cancelled", finished_at=datetime.now(UTC))
                return {}
        if mode == "agentic_workflow":
            urls = state["plan"].get("urls") or []
            if urls and reader and reader.allow_web:
                # Pages the brief names are read before research starts, so every research
                # agent has them; their passages are cited like any other.
                await tracer.note(f"reading the {len(urls)} web page{'' if len(urls) == 1 else 's'} "
                                  "the brief names")
                state["given_pages"] = await reader.read_given(urls, look_for=state["plan"]["question"])
            elif urls:
                await tracer.note("the brief names web pages, but the open web is not allowed in "
                                  "this run, so they are not read")
        # recursion_limit must exceed 2x max_turns for roleplay's moderator/speak cycle. Read
        # it from the built state, since run inputs may override the experiment's max_turns.
        limit = int(state.get("max_turns", settings.default_max_turns)) * 3 + 20
        final = await graph.ainvoke(
            state,
            config={"configurable": {"ctx": ctx}, "recursion_limit": limit},
        )
        result = _summarize(mode, final)
        metrics = await run_metrics(run_id)
        result["metrics"] = metrics

        await _set_status(run_id, "succeeded", result=jsonb(result),
                          finished_at=datetime.now(UTC))
        await tracer.note("run completed")
        return result

    except Exception as e:
        log.exception("run %s failed", run_id)
        await tracer.error(f"{type(e).__name__}: {e}")
        await _set_status(run_id, "failed", error=f"{type(e).__name__}: {e}",
                          finished_at=datetime.now(UTC))
        raise
    finally:
        _running.discard(run_id)
        _stop_requests.discard(run_id)
        seats.close(run_id)


# Runs the researcher asked to stop; their agents report what they have and the write-up runs.
_stop_requests: set[str] = set()


def request_stop(run_id: str) -> bool:
    """Ask a running run to stop: an agentic run stops researching and writes its answer; a
    role-play ends the exchange and is assessed. False if it is not running here."""
    if run_id not in _running:
        return False
    _stop_requests.add(run_id)
    seats.stop(run_id)
    return True


_running: set[str] = set()


async def _plan_for_run(run: dict, config: dict, inputs: dict, router, tracer: Tracer) -> dict:
    """The run's inputs with its plan settled: the one the researcher reviewed, or (for a run
    launched without one, such as through the API) one drafted now. The plan's libraries
    become the libraries the run searches."""
    inputs = dict(inputs)
    if not inputs.get("plan"):
        await tracer.note("no plan was reviewed for this run; drafting one now")
        plan = await draft_plan(router, inputs.get("brief") or "", research_settings(config, inputs),
                                inputs.get("document_title", ""), inputs.get("document_text", ""))
        plan.pop("profiles", None)
        inputs["plan"] = plan
        inputs["libraries"] = plan["libraries"]
        await _set_fields(run["id"], inputs=jsonb(inputs))
    plan = inputs["plan"]
    await tracer.note(f"plan: {len(plan['sub_questions'])} sub-question"
                      f"{'' if len(plan['sub_questions']) == 1 else 's'}; libraries: "
                      + (", ".join(f"“{n}”" for n in plan["libraries"]) or "none")
                      + "; legal databases " + ("allowed" if plan.get("use_databases") else "not allowed")
                      + "; open web " + ("allowed" if plan.get("use_web") else "not allowed"))
    return inputs


async def _research_tools(run: dict, ctx: RunContext, config: dict, inputs: dict) -> OnlineReader | None:
    """The ledger, the reader for outside sources (if the plan may use any), the tools, and
    the clock: research ends at the run's time limit or when the researcher presses Stop."""
    plan = inputs["plan"]
    rs = research_settings(config, inputs)
    ledger = SourceLedger()
    databases = bool(plan.get("use_databases"))
    web = bool(plan.get("use_web")) and web_search_ready()
    if plan.get("use_web") and not web:
        await ctx.tracer.note("the open web is allowed but no search key is set, so it is not used")
    reader = None
    if databases or web:
        save_to = fetch_library_name({**config, **inputs}, run["experiment_name"])
        reader = OnlineReader(ctx.router, ctx.libraries, ledger, ctx.tracer, str(run["id"]), save_to,
                              added_by=run.get("launched_by"), databases=databases, web=web)
        row = await fetch_one("SELECT count(*) AS n FROM documents "
                              "WHERE corpus=%s AND removed_at IS NULL", (save_to,))
        held = int(row["n"]) if row else 0
        await ctx.tracer.note(
            "sources read outside the libraries are kept, when the agents choose to and their "
            "rights allow, in "
            + (f"“{save_to}” ({held} document{'' if held == 1 else 's'} already)" if held
               else f"a new library, “{save_to}”, created with the first document kept"))
    run_id = str(run["id"])
    await ctx.tracer.note(f"model: {rs['research_model']}; time limit: {rs['time_limit_minutes']} minutes")
    ctx.config = {**config, "ledger": ledger, "reader": reader,
                  "research_model": rs["research_model"],
                  "registry": default_registry(ctx.libraries, ledger, reader),
                  "should_stop": deadline_check(time.monotonic(), rs["time_limit_minutes"],
                                                lambda: run_id in _stop_requests)}
    return reader


async def _libraries_for_run(run_id: str, mode: str, config: dict, inputs: dict,
                             router, tracer: Tracer) -> Libraries:
    """The libraries this run searches, each pinned to one version and recorded on the run.

    In a role-play these are the shared libraries and every agent's case files; which agent
    may search which is decided per turn (graphs/roleplay.py). A run may choose its own
    shared libraries at launch, and may name a version of any library, to
    repeat an earlier result against a library as it was then. A library with no version
    named is searched as it is now: its current contents are recorded as a version if they
    changed since the last one, and that version is used.
    """
    names = all_run_library_names(mode, config, inputs)
    libraries = await pin_libraries(router, names, wanted_versions(names, inputs))
    pool = await get_pool()
    async with pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        # Replaced rather than updated, so a run created some other way still ends up with
        # exactly the libraries it searched.
        await cur.execute("DELETE FROM run_libraries WHERE run_id=%s", (run_id,))
        for position, pin in enumerate(libraries.pins):
            await cur.execute(
                "INSERT INTO run_libraries (run_id, position, corpus, version, documents) "
                "VALUES (%s, %s, %s, %s, %s)",
                (run_id, position, pin.name, pin.version, len(pin.document_ids)))
    for pin in libraries.pins:
        if pin.version is None:
            await tracer.note(f"library “{pin.name}” is empty; nothing can be retrieved from it")
    if libraries:
        n = sum(len(p.document_ids) for p in libraries.pins)
        await tracer.note(f"searching {libraries.describe()} "
                          f"({n} document{'' if n == 1 else 's'} in all)")
    elif not names:
        await tracer.note("no library: nothing is retrieved in this run")
    return libraries


async def _seat_players(run_id: str, state: dict, players: dict, inputs: dict,
                        tracer: Tracer, experiment: str) -> bool:
    """Open the seats for the people in this run and wait until each has filled in their
    profile and said they are ready. Their profiles go into the run's cast. False if the run
    was stopped first."""
    live = seats.open_run(run_id, state, players, int(inputs.get("reply_minutes") or 0), experiment)
    who = ", ".join(f"{s.agent.get('name', s.agent_id)} ({s.player_name})" for s in live.seats.values())
    await tracer.note(f"waiting for the people in this run to be ready: {who}")
    if not await seats.wait_until_ready(live):
        return False
    state["agents"] = [live.seats[a["id"]].agent if a["id"] in live.seats else a
                       for a in state["agents"]]
    await tracer.note("everyone is ready; the exchange begins")
    return True


async def _check_roleplay(state: dict, tracer: Tracer) -> None:
    """Fail fast on a cast that cannot run; record lesser problems in the trace.

    Without this, a duplicate id or a moderator pick that matches no agent surfaces mid-run
    as a bare StopIteration, long after the cause was knowable.
    """
    issues = check_cast(state["agents"])
    errors = [i["message"] for i in issues if i["level"] == "error"]
    if errors:
        raise ValueError("the cast cannot run: " + " ".join(errors))
    if not state["scenario"].strip():
        raise ValueError("the run has no scenario; add one to the experiment or the run inputs")
    for i in issues:
        await tracer.note(f"cast check ({i['level']}): {i['message']}")


def _summarize(mode: str, final: dict) -> dict:
    """The run's stored result. `sources` lists every passage the model was given, by the
    marker it could cite it with, with its document, library and version."""
    if mode == "document_analysis":
        return {
            "answer": final.get("answer", ""),
            "plan": final.get("plan", []),
            "findings": final.get("findings", []),
            "citations": final.get("citations", []),
            "sources": final.get("sources", []),
            "passages_used": len(final.get("passages", [])),
        }
    if mode == "agentic_workflow":
        return {
            "answer": final.get("answer", ""),
            "plan": final.get("plan", {}),
            "findings": final.get("findings", []),
            "steps": final.get("steps", 0),
            "stopped": final.get("stopped", ""),
            "citations": final.get("citations", []),
            "sources": final.get("sources", []),
            "fetched": final.get("fetched", []),
            "searches": final.get("searches", []),
        }
    if mode == "roleplay":
        return {
            "cast": final.get("agents", []),
            "outcome": final.get("outcome", ""),
            "transcript": final.get("transcript", []),
            "turns": final.get("turn", 0),
            "exhibits": final.get("exhibits", []),
        }
    return dict(final)


# Strong references to in-flight background runs. asyncio only holds a weak reference
# to a task, so without this a long run can be garbage-collected mid-execution.
_background_runs: set[asyncio.Task] = set()


async def launch(experiment_id: str, inputs: dict | None = None, launched_by: Any = None) -> str:
    """Create a run and execute it in the background. Returns the run id immediately."""
    run = await create_run(experiment_id, inputs, launched_by)
    run_id = str(run["id"])

    async def _bg() -> None:
        try:
            await execute_run(run_id)
        except Exception:
            # execute_run already wrote the failure to the run row and the trace;
            # log here so it also surfaces in server output rather than vanishing.
            log.warning("background run %s failed; see runs.error", run_id)

    task = asyncio.create_task(_bg())
    _background_runs.add(task)
    task.add_done_callback(_background_runs.discard)
    return run_id
