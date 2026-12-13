"""Atlas Research - multi-agent research assistant: FastAPI + LangGraph + Gemini + Tavily + simple RAG."""
import json
import os
import re
from typing import TypedDict

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

load_dotenv()  # reads GOOGLE_API_KEY and TAVILY_API_KEY from .env

llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), temperature=0.3)
embedder = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBED_MODEL", "models/gemini-embedding-001"))
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


class State(TypedDict, total=False):
    topic: str
    questions: list
    sources: list
    context: str
    verification: dict
    report: str


def ask(prompt: str) -> str:
    content = llm.invoke(prompt).content
    if isinstance(content, list):  # some Gemini models return parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content


def parse_json(text: str, fallback):
    match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    try:
        return json.loads(match.group(1))
    except Exception:
        return fallback


# ---- Agent 1: Planner -------------------------------------------------------
def planner(s: State):
    out = ask(
        f'Break the research topic "{s["topic"]}" into 4 specific, distinct web search '
        "questions that together cover it well. Return ONLY a JSON list of strings."
    )
    return {"questions": [str(q) for q in parse_json(out, [s["topic"]])][:4]}


# ---- Agent 2: Researcher (Tavily) --------------------------------------------
def researcher(s: State):
    seen, sources = set(), []
    for q in s["questions"]:
        try:
            results = tavily.search(query=q, max_results=4, search_depth="advanced")["results"]
        except Exception:
            continue
        for r in results:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            sources.append({"id": len(sources) + 1, "title": r["title"], "url": r["url"], "content": r["content"]})
    return {"sources": sources}


# ---- Agent 3: Retriever (RAG) ------------------------------------------------
def retriever(s: State):
    chunks = []
    for src in s["sources"]:
        text = src["content"]
        for i in range(0, max(len(text), 1), 700):
            chunks.append((src["id"], text[i : i + 800]))
    if not chunks:
        return {"context": ""}
    docs = np.array(embedder.embed_documents([c[1] for c in chunks]))
    query = np.array(embedder.embed_query(s["topic"]))
    scores = docs @ query / (np.linalg.norm(docs, axis=1) * np.linalg.norm(query) + 1e-9)
    best = np.argsort(-scores)[:12]
    return {"context": "\n\n".join(f"[{chunks[i][0]}] {chunks[i][1]}" for i in best)}


# ---- Agent 4: Verifier -------------------------------------------------------
def verifier(s: State):
    out = ask(
        "You are a skeptical fact-checker. Using ONLY the numbered excerpts below, compare what the "
        "sources say. Return ONLY JSON with keys: "
        '"agreements" (list of {"claim", "sources": [ids]}), '
        '"conflicts" (list of {"claim", "detail", "sources": [ids]}), '
        '"weak_claims" (list of strings: claims backed by only one source or vague), '
        '"confidence" ("high", "medium" or "low"), "notes" (one sentence).\n\n'
        f'Topic: {s["topic"]}\n\nExcerpts:\n{s["context"]}'
    )
    return {"verification": parse_json(out, {"agreements": [], "conflicts": [], "weak_claims": [], "confidence": "low", "notes": "Verification could not be parsed."})}


# ---- Agent 5: Writer ---------------------------------------------------------
def writer(s: State):
    report = ask(
        f'Write a structured research report in Markdown on: "{s["topic"]}".\n'
        "Use these sections: ## Summary, ## Key findings (bullets), ## Where sources disagree, "
        "## Limitations. Use ONLY the excerpts and the fact-check below. Cite every claim with "
        "bracketed source numbers like [1] or [2][3]. Do not invent sources. Flag weak claims.\n\n"
        f'Fact-check: {json.dumps(s["verification"])}\n\nExcerpts:\n{s["context"]}'
    )
    return {"report": report}


builder = StateGraph(State)
for name, fn in [("planner", planner), ("researcher", researcher), ("retriever", retriever), ("verifier", verifier), ("writer", writer)]:
    builder.add_node(name, fn)
builder.add_edge(START, "planner")
builder.add_edge("planner", "researcher")
builder.add_edge("researcher", "retriever")
builder.add_edge("retriever", "verifier")
builder.add_edge("verifier", "writer")
builder.add_edge("writer", END)
graph = builder.compile()

app = FastAPI(title="Atlas Research")


class Query(BaseModel):
    topic: str = Field(min_length=3, max_length=300)


@app.post("/api/research")
def research(q: Query):
    def stream():
        final = {}
        try:
            for update in graph.stream({"topic": q.topic}, stream_mode="updates"):
                for node, out in update.items():
                    final.update(out)
                    yield json.dumps({"event": "step", "node": node}) + "\n"
            sources = [{k: v for k, v in s.items() if k != "content"} for s in final.get("sources", [])]
            data = {"questions": final.get("questions"), "verification": final.get("verification"), "report": final.get("report"), "sources": sources}
            yield json.dumps({"event": "done", "data": data}) + "\n"
        except Exception as e:
            yield json.dumps({"event": "error", "message": str(e)}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
