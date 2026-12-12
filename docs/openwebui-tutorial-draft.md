# Draft: Open WebUI tutorial, local CPU reranking with tiebreak (D-281)

Target in the docs repo: `docs/tutorials/integrations/tiebreak-reranking.md` in open-webui/docs, community-tutorial format (front matter plus the standard "community contribution" warning block, as in `libre-translate.md`). Zaid writes the PR text himself.

## What was checked on 2026-12-08 and 2026-12-13, and how

2026-12-08 (source reading and curl):

- Open WebUI's external reranker (`backend/open_webui/retrieval/models/external.py` on main) POSTs `{"model", "query", "documents", "top_n": len(documents)}` with `Authorization: Bearer <key>` and reads `results[].index` and `results[].relevance_score`, sorted back by index.
- That exact request, sent by curl to `tiebreak serve --port 11437` (tiebreak 0.2.0, default ONNX MiniLM, CPU), returned HTTP 200 with `results` in that shape, both with `"model":"reranker"` (Open WebUI's default name) and `"model":"minilm"`. The Bearer header is accepted and ignored.
- Scores are sigmoid, 0 to 1 (`meta.score_scale: "sigmoid"`), so `RAG_RELEVANCE_THRESHOLD` works as a probability-like cut.
- PyPI name `tiebreak-rerank` 0.2.0 (checked on pypi.org); repo URL returns 200.

2026-12-13, end to end on a real Open WebUI (Windows, no Docker):

- Setup: `pip install open-webui` (v0.14.0, Python 3.12 venv) and `pip install tiebreak-rerank` (0.2.0, second venv). `tiebreak serve` (127.0.0.1:11435, `/health` returned `{"status":"ok","model":"cross-encoder/ms-marco-MiniLM-L-6-v2","version":"0.2.0"}`). Open WebUI started with `open-webui serve --port 8089` and the env vars of step 2 below (`RAG_*` names, URL `http://127.0.0.1:11435/v1/rerank`, `RAG_RERANKING_MODEL=minilm`). `GET /api/v1/retrieval/config` echoed `RAG_RERANKING_ENGINE=external`, `RAG_RERANKING_MODEL=minilm`, the URL and `ENABLE_RAG_HYBRID_SEARCH=true`, so the env vars were read.
- Variable names, from `open_webui/config.py` in 0.14.0: the canonical names are now `RERANKING_ENGINE`, `RERANKING_MODEL`, `EXTERNAL_RERANKER_URL`, `EXTERNAL_RERANKER_API_KEY`, `EXTERNAL_RERANKER_TIMEOUT`, `ENABLE_HYBRID_SEARCH` and `RETRIEVAL_RELEVANCE_THRESHOLD`; each falls back to the older `RAG_...` / `ENABLE_RAG_HYBRID_SEARCH` name, and the `RAG_` names used below worked. `ExternalReranker` posts to `self.url` as given (`requests.post(f'{self.url}', ...)`), so no path is appended.
- Real flow: signed up an admin through `POST /api/v1/auths/signup`, uploaded a five-topic text file, added it to a knowledge collection (chunk size lowered to 150 through `POST /api/v1/retrieval/config/update` so the file made several chunks), then `POST /api/v1/retrieval/query/collection` with `hybrid: true`. Each query produced one `rerank n=<chunks> top_n=<chunks>` line in tiebreak's log, for example `INFO tiebreak.server rerank n=7 top_n=7 truncated=0 ms=31`, and the returned `distances` were tiebreak's sigmoid scores, ordered by them. For "How do I prepare for a marathon?" the top chunks were the marathon paragraph (0.7566, 0.6233) and the rest were near 0; for "Why does bread need a starter?" the sourdough chunk scored 0.8209. Note: tiebreak logs one `rerank n=...` line per request and no per-request access line (no `POST /v1/rerank` text), so the evidence is that line plus its timing against each query.
- Threshold: `RELEVANCE_THRESHOLD` 0.1 on the volcano question (best score 0.0168) returned no chunks; with the threshold unset the same query returned all five chunks (0.0 itself was not run separately).
- Wrong `RAG_RERANKING_MODEL` (`nonexistent-model`) without `--ollama`: no error; tiebreak still ran MiniLM and Open WebUI returned the same scores as with `minilm`. Direct curl with `"model":"nonexistent-model"` also returned 200 with the MiniLM model id. The model name only matters with `--ollama`.
- Empty `RAG_RERANKING_MODEL` with engine `external`: Open WebUI 0.14.0 builds no reranker (`if model else None` in `retrieval/utils.py`), tiebreak received no request, and the hybrid scores came back unreranked (0.69, 0.63, 0.57 ...).
- URL without the path (`http://127.0.0.1:11435`): tiebreak answers 404 for `POST /`; Open WebUI logged `Error in external reranking: HTTPError` and `No valid scores found, check your reranking function. Returning original documents.`, and tiebreak logged no rerank line. A wrong port logged `Error in external reranking: ConnectionError` and the same "No valid scores" warning. The `No results found in external reranking response` line (source) appears only when the server answers 200 without `results`; not triggered here.

Not checked: a chat over an uploaded document in the Open WebUI UI (the retrieval API was called directly; no chat model was configured, so the citations view was not seen); Docker; Linux Docker networking (`--add-host`, `--host 0.0.0.0`); the `--ollama` mode through Open WebUI, where a model name Ollama has not pulled is a 404 by design (README), so the reranking model field must be the pulled tag.

## Draft text

---
sidebar_position: 40
title: "Local Reranking with tiebreak"
---

(community-contribution warning block, copied verbatim from another tutorial)

## Overview

Hybrid search in Open WebUI can rerank retrieved chunks with a cross-encoder. The external reranking engine sends those chunks to any server that speaks the common `/v1/rerank` format. [tiebreak](https://github.com/zaidwhy/tiebreak) is such a server: it runs small ONNX cross-encoders on the CPU, and with `--ollama` it serves reranker GGUFs you have already pulled into Ollama, which Open WebUI's local engine cannot load.

## 1. Start tiebreak

```bash
pip install tiebreak-rerank        # the command is `tiebreak`
tiebreak serve                 # 127.0.0.1:11435, CPU, downloads the default MiniLM cross-encoder once
```

To rerank with a GGUF reranker from Ollama instead:

```bash
ollama pull qllama/bge-reranker-v2-m3
tiebreak serve --ollama
```

Check it:

```bash
curl -s 127.0.0.1:11435/health
```

## 2. Point Open WebUI at it

In **Admin Panel > Settings > Documents**: turn on **Hybrid Search**, set the **Reranking Engine** to **External**, the URL to the full endpoint, and the model name.

Or with environment variables:

```bash
ENABLE_RAG_HYBRID_SEARCH=true
RAG_RERANKING_ENGINE=external
RAG_EXTERNAL_RERANKER_URL=http://host.docker.internal:11435/v1/rerank   # outside Docker: http://127.0.0.1:11435/v1/rerank
RAG_EXTERNAL_RERANKER_API_KEY=unused
RAG_RERANKING_MODEL=minilm        # must not be empty; any name works without --ollama; with --ollama: the pulled tag, e.g. qllama/bge-reranker-v2-m3
```

The URL must include `/v1/rerank`; Open WebUI does not append a path. The model name must not be empty, or Open WebUI silently skips reranking. Newer Open WebUI versions also accept the names without the `RAG_` prefix (`RERANKING_ENGINE`, `EXTERNAL_RERANKER_URL`, ...). If Open WebUI runs in Docker on Linux, start tiebreak with `--host 0.0.0.0` and add `--add-host=host.docker.internal:host-gateway` to the container.

## 3. Optional: a relevance threshold

tiebreak returns sigmoid scores between 0 and 1, so `RAG_RELEVANCE_THRESHOLD` (for example `0.1`) drops chunks the cross-encoder considers unrelated. Note that a threshold above 0 also filters memories by vector similarity (see the variable's reference entry).

## Troubleshooting

- `Error in external reranking: HTTPError` followed by `No valid scores found ... Returning original documents` in the Open WebUI log: the URL is wrong (for example missing `/v1/rerank`, where tiebreak answers 404). Open WebUI then returns the chunks unreranked. `ConnectionError` instead of `HTTPError` means nothing is listening there, or the container cannot reach the host.
- No tiebreak request at all and unchanged scores: the reranking model field is empty, or hybrid search is off.
- A wrong model name is not an error unless you run `--ollama` (without it tiebreak ignores the name and uses its loaded cross-encoder).
- With `--ollama`, a 404 naming the model means Ollama has not pulled that tag; tiebreak never falls back to another model.
