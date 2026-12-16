# Convenience targets. Every target respects .env (HNRAG_DATA_MODE etc.).
PY ?= python

.PHONY: setup sample full index serve eval eval-fast test demo

setup:            ## install with local embeddings, Ragas and test deps
	$(PY) -m pip install -e ".[all]"

sample:           ## Stage 1: download the small dev/eval sample
	hnrag -v ingest --mode sample

full:             ## Stage 1: download everything (server)
	hnrag -v ingest --mode full

index:            ## Stage 2: chunk, embed, index
	hnrag -v index

serve:            ## Stage 5: UI on http://127.0.0.1:8000
	hnrag serve

eval-fast:        ## Stage 6: deterministic metrics only (no LLM judge)
	hnrag eval --no-ragas

eval:             ## Stage 6: deterministic + Ragas metrics
	hnrag -v eval

test:
	$(PY) -m pytest

demo:             ## offline demo on the synthetic fixture: no network, no models
	HNRAG_DATA_DIR=data-demo HNRAG_EMBEDDING_BACKEND=tfidf HNRAG_LLM_PROVIDER=none \
		hnrag ingest --fixture tests/fixtures/synthetic_hn.json && \
	HNRAG_DATA_DIR=data-demo HNRAG_EMBEDDING_BACKEND=tfidf HNRAG_LLM_PROVIDER=none hnrag index && \
	HNRAG_DATA_DIR=data-demo HNRAG_EMBEDDING_BACKEND=tfidf HNRAG_LLM_PROVIDER=none hnrag serve