# Atlas Research

A multi-agent AI research assistant. Enter a topic and five agents (Planner, Researcher, Retriever, Verifier, Writer) search the web, cross-check sources and write a structured report with citations.

**Stack:** Python, FastAPI, LangGraph, Gemini, Tavily, RAG (Gemini embeddings)

## Run locally

1. Install Python 3.10 or newer.
2. In this folder, create and activate a virtual environment:
   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
3. Install packages: `pip install -r requirements.txt`
4. Get free API keys: Gemini at https://aistudio.google.com and Tavily at https://tavily.com
5. Copy `.env.example` to `.env` and paste your keys in.
6. Start the server: `uvicorn main:app --reload`
7. Open http://127.0.0.1:8000

## Settings (.env)

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini key (required) |
| `TAVILY_API_KEY` | Tavily key (required) |
| `GEMINI_MODEL` | Model name, e.g. `gemini-3.5-flash-lite`. Set this if you get a "model not found" error |
| `EMBED_MODEL` | Embedding model, only if the Retriever step errors |

Restart the server after editing `.env`.

## Deploy on Render (free)

1. Push this project to a GitHub repository. Do not upload `.env`.
2. On https://render.com choose **New > Web Service** and connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Add `GOOGLE_API_KEY`, `TAVILY_API_KEY` and `GEMINI_MODEL` under Environment.
6. Deploy. The free tier sleeps when idle, so the first visit may take about 30 seconds.

## Project files

- `main.py`: FastAPI server and the LangGraph agent pipeline
- `static/index.html`: the website (light and dark mode)
- `requirements.txt`: Python packages
- `.env.example`: template for your keys
