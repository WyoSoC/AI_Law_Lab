"""End-to-end graph tests. These execute real LangGraph runs against the Sparks and
Postgres -- the point is to catch wiring failures that mocks would hide."""
from __future__ import annotations

import pytest

from ailawlab import experiments
from ailawlab.db import close_pool, fetch_all, fetch_one
from ailawlab.rag import Corpus
from ailawlab.router import get_router
from ailawlab.tracing import run_metrics

CONTRACT = """
MASTER SERVICES AGREEMENT

1. TERM. This Agreement commences on the Effective Date and continues for
twenty-four (24) months, renewing automatically for successive twelve (12) month
terms unless either party gives written notice of non-renewal at least ninety (90)
days before the end of the then-current term.

2. TERMINATION FOR CONVENIENCE. Client may terminate this Agreement for
convenience upon sixty (60) days written notice. Provider shall have no reciprocal
right of termination for convenience.

3. INDEMNIFICATION. Provider shall indemnify, defend, and hold harmless Client
from any and all claims arising out of Provider's performance, without limitation
as to amount. Client shall have no indemnification obligation to Provider.

4. LIMITATION OF LIABILITY. Provider's aggregate liability shall not exceed the
fees paid in the twelve (12) months preceding the claim; provided, however, that
this limitation shall not apply to Provider's indemnification obligations under
Section 3.

5. GOVERNING LAW. This Agreement is governed by the laws of the State of Wyoming.
"""

AUTHORITY = """
Wyoming Contract Law — Unconscionability and Limitation of Liability

Wyoming courts enforce limitation-of-liability provisions in commercial contracts
between sophisticated parties absent unconscionability. See Roberts v. Klinkosh,
where the court upheld a liability cap in an arm's-length commercial agreement.

However, an indemnification obligation that is uncapped while the corresponding
limitation of liability is capped creates asymmetric risk allocation. Wyoming
follows the general rule that such asymmetry is enforceable between commercial
parties but is scrutinized where one party lacked meaningful choice.

Termination-for-convenience clauses granting the right to only one party are
generally enforceable in Wyoming commercial agreements.
"""


REGULATION = """
Model Commercial Services Regulation — Notice of Termination

A party that terminates a commercial services agreement for convenience must give the
other party written notice stating the effective date of termination. Notice periods
shorter than thirty (30) days are disfavoured where the agreement runs longer than one year.
"""


@pytest.fixture(scope="module", autouse=True)
async def seed_corpus():
    router = await get_router()
    await Corpus(router, name="test").add_document("Wyoming Contract Law Notes", AUTHORITY,
                                                   doc_type="authority")
    # A second library, so runs exercise searching several at once.
    await Corpus(router, name="test-regs").add_document("Model Termination Regulation", REGULATION,
                                                        doc_type="authority")
    yield
    # The experiments these tests create go to the trash, so they do not crowd the dashboard;
    # their runs are kept there for inspection.
    for row in await fetch_all("SELECT id FROM experiments WHERE deleted_at IS NULL AND name LIKE %s",
                               ("%(test)",)):
        await experiments.trash_experiment(str(row["id"]))
    await close_pool()


async def test_corpus_search_returns_scored_passages():
    router = await get_router()
    corpus = Corpus(router, name="test")
    hits = await corpus.search("uncapped indemnification with a liability cap")
    assert hits, "expected at least one passage"
    assert 0.0 <= hits[0].similarity <= 1.0
    assert hits[0].cite_label()


async def test_document_analysis_run_produces_answer_and_trace():
    exp = await experiments.create_experiment(
        "Contract risk review (test)", "document_analysis",
        config={"libraries": ["test", "test-regs"]},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "document_title": "Master Services Agreement",
        "document_text": CONTRACT,
        "question": "What are the principal risks to the Provider in this agreement?",
    })
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)

    assert result["answer"].strip(), "no answer produced"
    assert result["plan"], "planner produced no sub-questions"
    assert result["findings"], "no findings recorded"

    row = await fetch_one("SELECT status FROM runs WHERE id=%s", (run_id,))
    assert row["status"] == "succeeded"

    events = await fetch_all(
        "SELECT event_type, COUNT(*) AS n FROM run_events WHERE run_id=%s GROUP BY event_type",
        (run_id,),
    )
    kinds = {e["event_type"]: e["n"] for e in events}
    assert kinds.get("llm_call", 0) >= 3, f"expected plan+analyze+synthesize calls, got {kinds}"
    assert kinds.get("retrieval", 0) >= 1

    # Both libraries were pinned, and every source and grounded citation names its library.
    pinned = await fetch_all("SELECT corpus, version FROM run_libraries WHERE run_id=%s "
                             "ORDER BY position", (run_id,))
    assert [p["corpus"] for p in pinned] == ["test", "test-regs"]
    assert all(p["version"] for p in pinned)
    assert all(src["corpus"] in ("test", "test-regs") and src["version"] for src in result["sources"])
    cites = await fetch_all("SELECT * FROM citations WHERE run_id=%s AND verdict='grounded'", (run_id,))
    assert all(c["corpus"] and c["document_id"] and c["corpus_version"] for c in cites)

    metrics = await run_metrics(run_id)
    assert metrics["performance"]["output_tokens"] > 0
    assert metrics["host_distribution"], "no host attribution recorded"


async def test_a_plan_is_drafted_from_the_brief():
    from ailawlab import research

    brief = "Does Wyoming enforce termination-for-convenience clauses that favour only one party?"
    rs = research.research_settings({"choose_libraries": False, "libraries": ["test", "test-regs"]})
    plan = await research.draft_plan(await get_router(), brief, rs)
    assert plan["model"] == "gemma4:latest"
    assert plan["question"] and 1 <= len(plan["sub_questions"]) <= 8
    assert [s["id"] for s in plan["sub_questions"]] == [f"Q{i}" for i in range(1, len(plan["sub_questions"]) + 1)]
    assert set(plan["libraries"]) <= {"test", "test-regs"} and plan["candidates"] == ["test", "test-regs"]
    assert not plan["use_databases"] and not plan["use_web"]


def _plan(question: str, libraries: list[str], databases=False, web=False) -> dict:
    return {"question": question, "approach": "", "enough_when": "One clear authority.",
            "sub_questions": [{"question": question, "look_in": libraries}],
            "libraries": libraries, "use_databases": databases, "use_web": web}


async def test_agentic_workflow_uses_tools():
    brief = "Does Wyoming enforce termination-for-convenience clauses that favour only one party?"
    exp = await experiments.create_experiment(
        "Research agent (test)", "agentic_workflow", brief,
        config={"libraries": ["test", "test-regs"], "time_limit_minutes": 5},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "plan": _plan(brief, ["test", "test-regs"])})
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)

    assert result["answer"].strip() and result["findings"][0]["id"] == "Q1"
    tool_events = await fetch_all(
        "SELECT payload, agent_id FROM run_events WHERE run_id=%s AND event_type='tool_call'", (run_id,)
    )
    assert tool_events, "agent never called a tool"
    assert any(e["payload"]["tool"] == "search_libraries" and e["agent_id"] == "Q1" for e in tool_events)
    # Sources are numbered across the run's searches; each names its library and version.
    assert result["sources"], "searches returned nothing to cite"
    assert [s["marker"] for s in result["sources"]] == [str(n) for n in range(1, len(result["sources"]) + 1)]
    assert all(s["corpus"] in ("test", "test-regs") and s["version"] for s in result["sources"])
    stored = await experiments.get_run(run_id)
    assert stored["inputs"]["brief"] == brief                  # the run keeps the brief it researched


async def test_roleplay_agents_keep_separate_memory():
    exp = await experiments.create_experiment(
        "Negotiation (test)", "roleplay",
        config={"corpus": "test", "max_turns": 4},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "scenario": "Provider and Client negotiate the indemnification cap in a "
                    "master services agreement governed by Wyoming law.",
        "agents": [
            {"id": "provider", "name": "Dana Reyes", "role": "counsel for the Provider",
             "goal": "Cap indemnification at 12 months of fees."},
            {"id": "client", "name": "Sam Okafor", "role": "counsel for the Client",
             "goal": "Keep Provider indemnification uncapped."},
        ],
    })
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)

    assert result["turns"] >= 2
    assert result["outcome"].strip()
    speakers = {t["agent_id"] for t in result["transcript"]}
    assert len(speakers) >= 2, f"only one agent ever spoke: {speakers}"

    # The separation invariant: each agent's memory is scoped to its own agent_id.
    rows = await fetch_all(
        "SELECT agent_id, COUNT(*) AS n FROM memory_messages WHERE run_id=%s GROUP BY agent_id",
        (run_id,),
    )
    by_agent = {r["agent_id"]: r["n"] for r in rows}
    assert len(by_agent) >= 2, f"agents shared a memory scope: {by_agent}"


async def test_roleplay_case_files_stay_private_until_cited():
    exp = await experiments.create_experiment(
        "Case files (test)", "roleplay",
        config={"libraries": [], "max_turns": 4, "word_limit": 200, "agents": [
            {"id": "provider", "name": "Dana Reyes", "role": "counsel for the Provider",
             "goal": "Keep the Provider's right to terminate for convenience.",
             "libraries": ["test"]},
            {"id": "client", "name": "Sam Okafor", "role": "counsel for the Client",
             "goal": "Require at least thirty days' notice of any termination.",
             "libraries": ["test-regs"]},
        ]},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "scenario": "Provider and Client negotiate the termination clause of a Wyoming services "
                    "agreement. Each side should support its position with its own sources."})
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)

    pinned = await fetch_all("SELECT corpus FROM run_libraries WHERE run_id=%s ORDER BY position", (run_id,))
    assert [p["corpus"] for p in pinned] == ["test", "test-regs"]
    # Each agent searched only its own case file.
    hits = await fetch_all("SELECT agent_id, payload FROM run_events WHERE run_id=%s "
                           "AND event_type='retrieval'", (run_id,))
    assert hits, "no agent consulted its case file"
    own = {"provider": "test", "client": "test-regs"}
    for h in hits:
        assert {x["library"] for x in h["payload"]["hits"]} <= {own[h["agent_id"]]}
    for t in result["transcript"]:
        for src in t.get("sources", []):
            assert src["private"] and src["corpus"] == own[t["agent_id"]]
    # Whatever was disclosed names who disclosed it and comes from that person's own file.
    for e in result["exhibits"]:
        assert e["corpus"] == own[e["disclosed_by"]] and e["private"]


async def test_a_person_takes_turns_while_the_agents_wait():
    """One role is played by a person (here a task standing in for them) and the other by
    qwen3.8: the run waits for the person to be ready and for each of their turns."""
    import asyncio

    from ailawlab import seats

    exp = await experiments.create_experiment(
        "Person in the loop (test)", "roleplay",
        config={"libraries": ["test"], "max_turns": 4, "word_limit": 120, "agents": [
            {"id": "provider", "name": "Dana Reyes", "role": "counsel for the Provider",
             "goal": "Cap indemnification at 12 months of fees.", "model": "qwen3.8:latest"},
            {"id": "client", "name": "Sam Okafor", "role": "counsel for the Client",
             "played_by": "person"},
        ]},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "scenario": "Provider and Client negotiate the indemnification cap in a Wyoming "
                    "services agreement.", "reply_minutes": 5}, launched_by=None)
    run_id = str(run["id"])
    assert run["inputs"]["players"] == {"client": {"user": "local", "name": "Local developer"}}
    said: list[str] = []

    async def person():
        while (live := seats.get(run_id)) is None:
            await asyncio.sleep(0.2)
        seats.set_profile(live, "client", {"goal": "Keep indemnification uncapped.",
                                           "bottom_line": "No cap below 24 months of fees."})
        seats.set_ready(live, "client")
        while seats.get(run_id) is not None:
            seat = live.seats["client"]
            if seat.turn_open:
                hits = await seat.sources.search("indemnification cap", "shared")
                text = (f"We cannot accept a 12-month cap; see [{hits[0]['marker']}]. "
                        if hits and hits[0]["marker"].startswith("S") else "We cannot accept a 12-month cap. ")
                seats.submit(live, "client", text + "Would you consider 24 months?")
                said.append(text)
            await asyncio.sleep(0.5)

    helper = asyncio.create_task(person())
    result = await asyncio.wait_for(experiments.execute_run(run_id), 900)
    helper.cancel()

    by = {t["agent_id"]: t for t in result["transcript"] if t["agent_id"] != "moderator"}
    assert set(by) == {"provider", "client"} and said
    client = next(t for t in result["transcript"] if t["agent_id"] == "client")
    assert client["played_by"] == "Local developer" and client["private_notes"] is None
    assert by["provider"]["model"] == "qwen3.8:latest"
    cast = {a["id"]: a for a in result["cast"]}
    assert cast["client"]["bottom_line"] == "No cap below 24 months of fees."
    # The person was given no memory: they remember for themselves.
    rows = await fetch_all("SELECT DISTINCT agent_id FROM memory_messages WHERE run_id=%s", (run_id,))
    assert {r["agent_id"] for r in rows} == {"provider"}
    assert result["outcome"].strip()


async def test_agent_reads_online_and_cites_a_saved_copy():
    brief = ("Find the eCFR section on how a federal agency must publish a notice of proposed "
             "rulemaking (1 CFR), read it, and answer in two sentences.")
    exp = await experiments.create_experiment(
        "Online research (test)", "agentic_workflow", brief,
        config={"libraries": [], "use_databases": True, "fetch_library": "test-fetched",
                "time_limit_minutes": 5},
    )
    run = await experiments.create_run(str(exp["id"]), inputs={
        "plan": _plan(brief, [], databases=True)})
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)

    tools = [e["payload"]["tool"] for e in await fetch_all(
        "SELECT payload FROM run_events WHERE run_id=%s AND event_type='tool_call' ORDER BY seq", (run_id,))]
    assert "search_databases" in tools, f"agent never searched the databases: {tools}"
    assert "search_web" not in tools                              # not allowed in this run
    assert result["searches"] and result["searches"][0]["kind"] == "databases"
    # Keeping a copy is the agent's choice; what it only read is recorded by address and hash.
    for f in result["fetched"]:
        assert f["url"] and f["retrieved_at"] and (f["kept"] or (f["fingerprint"] and not f["document_id"]))
    kept = [f for f in result["fetched"] if f["kept"]]
    if kept:
        f = kept[0]
        doc = await fetch_one("SELECT corpus, metadata FROM documents WHERE id=%s", (f["document_id"],))
        # A document read before (by this test's earlier runs) is reused, not saved twice.
        assert doc["corpus"] == "test-fetched" and doc["metadata"]["fetched_by_run"]
        pinned = await fetch_one("SELECT version FROM run_libraries WHERE run_id=%s AND corpus=%s",
                                 (run_id, "test-fetched"))
        assert pinned and pinned["version"] >= f["version"]
        assert all((s.get("corpus") or "test-fetched") == "test-fetched" for s in result["sources"])


async def test_library_queries_run_against_the_database():
    """Every library query, run for real: a placeholder miscount fails here, not on a page."""
    from ailawlab import rag

    await rag.corpus_experiments("test")
    assert any(c["corpus"] == "test" for c in await rag.list_corpora())
    await rag.list_versions("test")
    await rag.check_idle("no such library")


async def test_removing_several_documents_and_reverting():
    from ailawlab import rag

    name = "test-revert"
    await rag.delete_corpus(name)
    store = Corpus(await get_router(), name=name)
    ids = [await store.add_document(f"Doc {c}", f"Text of document {c}, for the revert test.")
           for c in "ABC"]
    v1 = await rag.record_version(name)
    assert sorted(v1["document_ids"]) == sorted(ids)

    gone = await rag.remove_documents(name, ids[:2])                 # two at once ...
    assert {g["id"] for g in gone} == set(ids[:2])
    v2 = await rag.latest_version(name)
    assert v2["version"] == v1["version"] + 1 and list(v2["document_ids"]) == [ids[2]]  # ... one version

    plan = await rag.revert_plan(name, v1["version"])
    assert {d["id"] for d in plan["put_back"]} == set(ids[:2]) and plan["take_out"] == []
    v3 = await rag.revert_to(name, v1["version"])
    assert sorted(v3["document_ids"]) == sorted(ids) and v3["change"].startswith(f"Reverted to version {v1['version']}.")
    assert {d["id"] for d in await rag.corpus_documents(name)} == set(ids)

    # A revert can be reverted, and the earlier versions are untouched.
    v4 = await rag.revert_to(name, v2["version"])
    assert list(v4["document_ids"]) == [ids[2]]
    assert sorted((await rag.get_version(name, v1["version"]))["document_ids"]) == sorted(ids)
    await rag.delete_corpus(name)


async def test_document_analysis_can_ask_the_libraries_directly():
    exp = await experiments.create_experiment(
        "Ask the libraries (test)", "document_analysis",
        config={"libraries": ["test", "test-regs"]},
    )
    # A question with neither a document nor a library cannot run, and says why.
    empty = await experiments.create_experiment("No sources (test)", "document_analysis",
                                                config={"libraries": []})
    with pytest.raises(ValueError, match="choose at least one library"):
        await experiments.create_run(str(empty["id"]), inputs={"question": "Anything?"})
    await experiments.trash_experiment(str(empty["id"]))

    run = await experiments.create_run(str(exp["id"]), inputs={
        "question": "How much notice must a party give to terminate a services agreement for "
                    "convenience, and are one-sided termination rights enforceable in Wyoming?"})
    run_id = str(run["id"])
    result = await experiments.execute_run(run_id)
    await experiments.trash_experiment(str(exp["id"]))

    assert result["plan"] and result["findings"] == []          # no document to analyze
    assert result["answer"].strip() and result["sources"], "nothing was retrieved or answered"
    first = result["answer"].lstrip()[:200].lower()
    assert not any(w in first for w in ("memorandum", "to:", "from:", "[your name]")), first
    assert all(s["corpus"] in ("test", "test-regs") for s in result["sources"])
    cites = await fetch_all("SELECT verdict, corpus FROM citations WHERE run_id=%s", (run_id,))
    assert cites and all(c["corpus"] for c in cites if c["verdict"] == "grounded")


async def test_renaming_a_library_everywhere():
    from ailawlab import rag
    from ailawlab.db import execute

    old, new = "test-rename-old", "test-rename-new"
    for n in (old, new):
        await rag.delete_corpus(n)
    await rag.set_hidden(new, False)       # a setting left by a library of that name, since deleted
    doc = await Corpus(await get_router(), name=old).add_document("Doc R", "Text for the rename test.")
    v = await rag.record_version(old)
    exp = await experiments.create_experiment("Rename (test)", "roleplay", config={
        "libraries": [old], "agents": [{"id": "a", "name": "A", "libraries": [old]}]})
    await rag.set_hidden(old, True)

    with pytest.raises(ValueError, match="already a library"):
        await rag.rename_library(old, "test")                         # taken
    await execute("INSERT INTO crawls (corpus, start_url, host, max_pages) VALUES (%s, 'https://e.org/', 'e.org', 1)", (old,))
    with pytest.raises(rag.CorpusBusy, match="crawl"):
        await rag.rename_library(old, new)                            # a crawl is adding to it
    await execute("UPDATE crawls SET status='finished' WHERE corpus=%s", (old,))

    counts = await rag.rename_library(old, new)
    assert counts["documents"] == 1 and counts["corpus_versions"] == 1 and counts["experiments"] == 1
    assert (await rag.get_document(doc))["corpus"] == new
    assert (await rag.get_version(new, v["version"]))["document_ids"] == v["document_ids"]
    assert await rag.get_version(old, v["version"]) is None
    config = (await experiments.get_experiment(str(exp["id"])))["config"]
    assert config["libraries"] == [new] and config["agents"][0]["libraries"] == [new]
    assert await rag.is_hidden(new)                                    # its setting moved with it
    assert (await rag.current_names())[old] == new
    await experiments.trash_experiment(str(exp["id"]))
    await execute("DELETE FROM crawls WHERE corpus=%s", (new,))
    await rag.delete_corpus(new)


async def test_a_document_whose_passages_fail_is_not_left_behind():
    """2026-10-02: a page with NUL bytes was inserted as a document, then its passages failed
    to store, leaving a document with no passages in the library."""
    from ailawlab import rag

    name = "test-atomic"
    await rag.delete_corpus(name)
    store = Corpus(await get_router(), name=name)
    doc = await store.add_document("Has NUL", "Text with a NUL\x00 byte in it, for the test.")
    rows = await fetch_all("SELECT content FROM chunks WHERE document_id=%s", (doc,))
    assert rows and "\x00" not in rows[0]["content"]

    async def broken(*a, **k):
        raise RuntimeError("embedding failed")
    store.store_chunks = broken
    with pytest.raises(RuntimeError):
        await store.add_document("Will fail", "Another text that will not be embedded.")
    assert not await fetch_all("SELECT id FROM documents WHERE corpus=%s AND title='Will fail'", (name,))
    await rag.delete_corpus(name)
