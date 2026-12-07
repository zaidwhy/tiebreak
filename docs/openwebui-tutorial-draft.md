# Draft: Open WebUI tutorial, local CPU reranking with tiebreak (D-281)

Target in the docs repo: `docs/tutorials/integrations/tiebreak-reranking.md` in open-webui/docs, community-tutorial format (front matter plus the standard "community contribution" warning block, as in `libre-translate.md`). Zaid writes the PR text himself.

## What was checked on 2026-12-08 and how

- Open WebUI's external reranker (`backend/open_webui/retrieval/models/external.py` on main) POSTs `{"model", "query", "documents", "top_n": len(documents)}` with `Authorization: Bearer <key>` and reads `results[].index` and `results[].relevance_score`, sorted back by index. Any other response logs `No results found in external reranking response` and the chunks come back unreranked.
- That exact request, sent by curl to `tiebreak serve --port 11437` (tiebreak 0.2.0, default ONNX MiniLM, CPU), returned HTTP 200 with `results` in that shape, both with `"model":"reranker"` (Open WebUI's default name) and `"model":"minilm"`. The Bearer header is accepted and ignored.
- Scores are sigmoid, 0 to 1 (`meta.score_scale: "sigmoid"`), so `RAG_RELEVANCE_THRESHOLD` works as a probability-like cut.
- PyPI name `tiebreak-rerank` 0.2.0 (checked on pypi.org); repo URL returns 200.
- Variable names and behaviour below are from `docs/reference/env-configuration.mdx` on main.

Not checked yet (do before opening the PR): a real Open WebUI instance (Docker) using tiebreak end to end, with a chat over an uploaded document and the reranked order visible in the citations; the `--ollama` mode through Open WebUI, where a model name Ollama has not pulled is a 404 by design (README), so the reranking model field must be the pulled tag; Linux Docker networking.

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
RAG_EXTERNAL_RERANKER_URL=http://host.docker.internal:11435/v1/rerank
RAG_EXTERNAL_RERANKER_API_KEY=unused
RAG_RERANKING_MODEL=minilm        # with --ollama: the pulled tag, e.g. qllama/bge-reranker-v2-m3
```

The URL must include `/v1/rerank`; Open WebUI does not append a path. If Open WebUI runs in Docker on Linux, start tiebreak with `--host 0.0.0.0` and add `--add-host=host.docker.internal:host-gateway` to the container.

## 3. Optional: a relevance threshold

tiebreak returns sigmoid scores between 0 and 1, so `RAG_RELEVANCE_THRESHOLD` (for example `0.1`) drops chunks the cross-encoder considers unrelated. Note that a threshold above 0 also filters memories by vector similarity (see the variable's reference entry).

## Troubleshooting

- `No results found in external reranking response` or `Error in external reranking:` in the Open WebUI log: the URL is missing `/v1/rerank`, or the container cannot reach the host.
- With `--ollama`, a 404 naming the model means Ollama has not pulled that tag; tiebreak never falls back to another model.
