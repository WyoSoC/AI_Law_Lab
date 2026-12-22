"""How the router shares work between Sparks. Stands in for Ollama; no cluster needed."""
from __future__ import annotations

import asyncio
import json

import httpx

from ailawlab.router import LLMRouter, choose_host, conversation_key

URLS = ["http://a:1", "http://b:1"]


def _router(slots: int = 8, seconds: float = 0.002, down: tuple[str, ...] = ()) -> LLMRouter:
    async def reply(request: httpx.Request) -> httpx.Response:
        if request.url.host in down:
            raise httpx.ConnectError("down")
        if request.url.path == "/api/chat":
            await asyncio.sleep(json.loads(request.content)["options"].get("seconds", seconds))
        return httpx.Response(200, json={"message": {"content": "ok"}})
    r = LLMRouter(base_urls=URLS, slots_per_host=slots)
    r._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    return r


def _ask(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _counts(r: LLMRouter) -> list[int]:
    return [h.total_requests for h in r.hosts]


async def test_calls_made_one_at_a_time_are_shared():
    r = _router()
    for i in range(40):
        await r.chat(_ask(str(i)))
    assert min(_counts(r)) >= 12, _counts(r)
    await r.aclose()


async def test_a_burst_is_split_evenly():
    r = _router(seconds=0.05)
    await asyncio.gather(*(r.chat(_ask(str(i))) for i in range(16)))
    assert _counts(r) == [8, 8]
    await r.aclose()


async def test_a_long_job_sends_the_short_ones_elsewhere():
    r = _router()
    long = asyncio.create_task(r.chat(_ask("long"), options={"seconds": 0.3}))
    await asyncio.sleep(0.02)
    busy = next(h for h in r.hosts if h.in_flight)
    for i in range(10):
        assert (await r.chat(_ask(str(i)))).host != busy.name
    await long
    await r.aclose()


async def test_a_conversation_stays_where_its_context_is():
    r = _router()
    convo = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    first = (await r.chat(convo)).host
    for i in range(6):
        convo += [{"role": "assistant", "content": "a"}, {"role": "user", "content": str(i)}]
        await r.chat(_ask(f"other {i}"))
        assert (await r.chat(convo)).host == first
    await r.aclose()


def test_a_conversation_moves_when_its_host_is_clearly_busier_or_down():
    a, b = LLMRouter(base_urls=URLS, slots_per_host=8).hosts
    a.in_flight = 1
    assert choose_host([a, b], 0.0, served_by=a) is a
    a.in_flight = 2
    assert choose_host([a, b], 0.0, served_by=a) is b
    assert choose_host([b], 0.0, served_by=a) is b


def test_past_work_fades():
    a, b = LLMRouter(base_urls=URLS, slots_per_host=8).hosts
    a.add_work(1000, 0.0)
    b.add_work(10, 6000.0)
    assert choose_host([a, b], 0.0) is b
    assert choose_host([a, b], 6000.0) is a


async def test_everything_goes_to_the_one_that_is_up():
    r = _router(down=("a",))
    await r.health_check()
    for i in range(6):
        assert (await r.chat(_ask(str(i)))).host == "b"
    await r.aclose()


def test_a_conversation_is_known_by_how_it_opens():
    convo = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    key = conversation_key("m", convo)
    assert key == conversation_key("m", [*convo, {"role": "assistant", "content": "a"}])
    assert key != conversation_key("other", convo) and conversation_key("m", convo[:1]) is None
