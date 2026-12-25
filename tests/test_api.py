"""HTTP layer: every endpoint, the SSE stream, cache headers, request ids and the query log."""

from __future__ import annotations

import asyncio
import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from docpilot.agent import llm
from docpilot.api.main import create_app
from docpilot.cache.fallback import FallbackCache
from docpilot.cache.memory import MemoryCache
from docpilot.config import settings
from docpilot.db.repo import MemoryRepo
from docpilot.ingest import pipeline
from docpilot.ingest.pipeline import IngestStats, ingest
from docpilot.service import DocPilot
from docpilot.store.faiss_store import FaissStore


@pytest.fixture
def client(mini_corpus, tmp_path, fake_embedder, monkeypatch):
    store = FaissStore(tmp_path / "idx")
    asyncio.run(ingest(store, fake_embedder, 64, 8, workers=1, corpus_dir=mini_corpus))
    cache = FallbackCache(fakeredis.aioredis.FakeRedis(), MemoryCache())
    svc = DocPilot(store, fake_embedder, cache, MemoryRepo())
    svc.ingest_cfg = {"chunk_tokens": 64, "overlap": 8, "corpus_dir": mini_corpus}
    with TestClient(create_app(svc)) as c:
        c.svc = svc
        yield c


def test_healthz_reports_components(client):
    h = client.get("/healthz").json()
    assert h["ok"] and h["backend"] == "faiss" and h["chunks"] > 0
    assert h["redis"] is True and h["postgres"] is True and h["llm"] is False


def test_ask_miss_then_hit_and_query_log(client):
    q = {"question": "how do I declare the type of a path parameter"}
    r1 = client.post("/ask", json=q, headers={"x-request-id": "abc123"})
    assert r1.status_code == 200 and r1.headers["x-cache"] == "MISS"
    assert r1.headers["x-request-id"] == "abc123" and r1.json()["request_id"] == "abc123"
    b1 = r1.json()
    assert b1["mode"] == "extractive" and b1["citations"]
    assert b1["citations"][0]["url"].startswith("https://")
    r2 = client.post("/ask", json={"question": "How do I declare the TYPE of a path parameter?"})
    assert r2.headers["x-cache"] == "HIT" and r2.json()["cached"] is True
    assert r2.json()["answer"] == b1["answer"]
    rows = client.svc.repo.rows
    assert [r["cache_hit"] for r in rows] == [False, True]
    assert rows[0]["top_k_ids"] and rows[0]["backend"] == "faiss"

    # the row is written after the answer is sent, so a stalled database cannot hold the answer back
    order = []

    async def log_query(**row):
        order.append("log")

    async def app(scope, receive, send):
        async def spy(msg):
            if msg["type"] == "http.response.body" and msg.get("body"):
                order.append("sent")
            await send(msg)
        await client.app(scope, receive, spy)

    client.svc.repo.log_query = log_query
    for path in ("/ask", "/ask/stream"):
        order.clear()
        assert TestClient(app).post(path, json={**q, "use_cache": False}).status_code == 200
        assert order[-1] == "log" and order.count("log") == 1 and "sent" in order, path


def test_ask_validation_error(client):
    assert client.post("/ask", json={"question": "?"}).status_code == 422


def test_ask_stream_emits_steps_then_result(client):
    with client.stream("POST", "/ask/stream", json={"question": "cors middleware allow origins", "use_cache": False}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    events = [blk.split("\n", 1) for blk in body.strip().split("\n\n")]
    names = [e[0].removeprefix("event: ") for e in events]
    assert names[0] == "step" and names[-1] == "result"
    steps = [json.loads(e[1].removeprefix("data: "))["step"] for e in events if e[0] == "event: step"]
    assert steps[0] == "retrieve" and steps[1] == "grade"
    result = json.loads(events[-1][1].removeprefix("data: "))
    assert "answer" in result and "latency_ms" in result


def test_unrelated_question_is_refused_offline(client):
    b = client.post("/ask", json={"question": "kubernetes horizontal pod autoscaler yaml"}).json()
    assert b["refused"] is True and b["citations"] == []


def test_summarize_and_extract_need_llm_and_validate_input(client):
    assert client.post("/summarize", json={"doc_path": "nope.md"}).status_code == 404
    assert client.post("/summarize", json={"doc_path": "fastapi/tutorial/cors.md"}).status_code == 503
    assert client.post("/extract", json={"schema": "bogus", "query": "x"}).status_code == 404
    assert client.post("/extract", json={"schema": "endpoint"}).status_code == 422
    assert set(client.get("/extract/schemas").json()) == {"endpoint", "config_options", "error"}


def test_summarize_and_extract_with_scripted_llm(client, monkeypatch):
    monkeypatch.setattr(llm, "available", lambda: True)
    outs = [{"summary": "CORS lets browsers call your API.", "key_points": ["Add CORSMiddleware"]},
            {"method": "GET", "path": "/items/{item_id}", "parameters": [
                {"name": "item_id", "location": "path", "type": "int", "required": True, "default": None}],
             "request_model": None, "response_model": None, "status_code": None}]

    async def complete_json(messages, schema, name="output", max_tokens=700):
        return outs.pop(0), llm.Usage(10, 5)

    monkeypatch.setattr(llm, "complete_json", complete_json)
    s = client.post("/summarize", json={"doc_path": "fastapi/tutorial/cors.md"}).json()
    assert s["summary"].startswith("CORS") and s["map_steps"] == 1 and s["url"].startswith("https://")
    e = client.post("/extract", json={"schema": "endpoint", "doc_path": "fastapi/tutorial/path-params.md",
                                      "heading": "Path Parameters > Path parameters with types"}).json()
    assert e["data"]["parameters"][0]["name"] == "item_id" and e["sources"]
    again = client.post("/summarize", json={"doc_path": "fastapi/tutorial/cors.md"})
    assert again.headers["x-cache"] == "HIT"

    # an LLM outage refuses, but that refusal is not cached: once the LLM is back, so is the answer
    async def down(*a, **k):
        raise TimeoutError("openai slow")

    monkeypatch.setattr(llm, "complete_json", down)
    monkeypatch.setattr(llm, "complete", down)
    q = {"question": "cors middleware"}
    assert client.post("/ask", json=q).json()["refused"] is True
    outs += [{"relevant": [1], "sufficient": True, "missing": ""},
             {"sufficient": True, "answer": "Add CORSMiddleware [1].", "citations": [1]}]
    monkeypatch.setattr(llm, "complete_json", complete_json)
    assert client.post("/ask", json=q).json()["answer"] == "Add CORSMiddleware [1]."
    assert client.post("/ask", json=q).headers["x-cache"] == "HIT"


def test_summarize_and_extract_read_the_page_top_to_bottom(client, monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "available", lambda: True)
    sent = []

    async def complete_json(messages, schema, name="output", max_tokens=700):
        sent.append(messages[-1]["content"])
        return {"summary": "s", "key_points": []}, llm.Usage()

    monkeypatch.setattr(llm, "complete_json", complete_json)
    doc = {"doc_path": "fastapi/tutorial/path-params.md", "use_cache": False}
    headings = ["Path Parameters\n", "Path Parameters > Path parameters with types\n", "Path Parameters > Order matters\n"]
    for path, extra in (("/summarize", {}), ("/extract", {"schema": "endpoint"})):
        assert client.post(path, json={**doc, **extra}).status_code == 200
        at = [sent[-1].index(h) for h in headings]
        assert at == sorted(at), path
    # without the source pages (an index copied to another machine) it still answers
    client.svc.ingest_cfg["corpus_dir"] = tmp_path / "gone"
    assert client.post("/summarize", json=doc).status_code == 200


def test_documents_lists_docs_with_sections(client):
    docs = client.get("/documents").json()
    paths = {d["doc_path"] for d in docs}
    assert "fastapi/tutorial/path-params.md" in paths
    pp = next(d for d in docs if d["doc_path"] == "fastapi/tutorial/path-params.md")
    assert "Path Parameters > Order matters" in pp["sections"]


def test_ingest_runs_in_background_and_reports_incremental_result(client):
    r = client.post("/ingest", json={"workers": 1})
    assert r.status_code == 202
    job = client.get(r.json()["status_url"]).json()
    assert job["status"] == "done", job  # TestClient runs background tasks before returning
    assert job["result"]["new"] == 0 and job["result"]["skipped"] > 0
    assert client.get("/ingest/missing").status_code == 404


async def test_only_one_ingest_runs_at_a_time(mini_corpus, tmp_path, fake_embedder, monkeypatch):
    finish = asyncio.Event()

    async def slow_ingest(*a, on_progress, **k):
        on_progress("parse", {})
        await finish.wait()
        return IngestStats()

    monkeypatch.setattr(pipeline, "ingest", slow_ingest)
    app = create_app(DocPilot(FaissStore(tmp_path / "idx"), fake_embedder, MemoryCache(), MemoryRepo()))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test") as c, asyncio.timeout(60):
        posts = {asyncio.create_task(c.post("/ingest", json={})) for _ in range(3)}
        refused = set()
        while len(refused) < 2:  # the accepted one can't answer here: its job is held open above
            done, posts = await asyncio.wait(posts, timeout=30, return_when=asyncio.FIRST_COMPLETED)
            assert done, "a second ingest was accepted while one was running"
            refused |= done
        assert [r.result().status_code for r in refused] == [409, 409]
        (running,) = app.state.svc.jobs
        assert all(running in r.result().json()["detail"] for r in refused)
        while app.state.svc.jobs[running]["status"] != "running":
            await asyncio.sleep(0)
        assert (await c.post("/ingest", json={})).status_code == 409

        posts.pop().cancel()  # cancelled, then finished: neither blocks the next one
        while app.state.svc.jobs[running]["status"] == "running":
            await asyncio.sleep(0)
        finish.set()
        assert [(await c.post("/ingest", json={})).status_code for _ in range(2)] == [202, 202]


def test_changed_docs_or_top_k_are_answered_fresh(client, mini_corpus, monkeypatch):
    def ask():
        r = client.post("/ask", json={"question": "use CORSMiddleware with allow_origins"})
        return r.headers["x-cache"], r.json()

    assert [ask()[0], ask()[0]] == ["MISS", "HIT"]
    client.post("/ingest", json={"workers": 1})  # nothing changed: the cached answer is still right
    assert ask()[0] == "HIT"

    page = mini_corpus / "fastapi/docs/en/docs/tutorial/cors.md"
    page.write_text("# CORS\n\n## Use CORSMiddleware\n\nReworded: use CORSMiddleware with allow_origins.\n")
    client.post("/ingest", json={"workers": 1})
    state, body = ask()
    assert state == "MISS" and "Reworded" in body["answer"]
    assert {c["id"] for c in body["citations"]} <= client.svc.store.ids()

    monkeypatch.setattr(settings, "top_k", 1)
    assert ask()[0] == "MISS"


async def test_answer_started_before_an_ingest_is_not_cached_for_the_new_index(client):
    store, q = client.svc.store, "use CORSMiddleware with allow_origins"

    async def ingest_midway(step):
        if step["step"] == "retrieve":
            store.delete([h.id for h in store.by_doc("fastapi/tutorial/cors.md")])

    client.svc.cache = MemoryCache()
    old = await client.svc.ask(q, on_step=ingest_midway)
    new = await client.svc.ask(q)
    assert old.body["citations"][0]["doc_path"] == "fastapi/tutorial/cors.md"
    assert not new.cache_hit and all(c["id"] in store.ids() for c in new.body["citations"])


def test_metrics_and_cache_flush(client):
    client.post("/ask", json={"question": "cors middleware"})
    client.post("/ask", json={"question": "cors middleware"})
    m = client.get("/metrics").json()
    assert m["queries"] == 2 and m["cache_hit_rate"] == 0.5
    assert m["p50_hit_ms"] is not None and m["p50_miss_ms"] >= m["p50_hit_ms"]
    assert len(m["recent"]) == 2
    assert client.post("/cache/flush").json()["flushed"] >= 1
    assert client.post("/ask", json={"question": "cors middleware"}).headers["x-cache"] == "MISS"


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "DocPilot" in r.text
