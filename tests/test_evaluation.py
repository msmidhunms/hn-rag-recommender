"""Eval tests. The Ragas test uses a stub judge, so it checks the wiring into
ragas.metrics.collections (signatures, async flow, report), not judge quality."""

import json
import typing as t

import pytest
from pydantic import BaseModel

from hnrag.evaluation import generator_metrics, load_testset, retrieval_metrics, run_eval
from hnrag.index import build_index


def test_testset_is_well_formed():
    rows = load_testset()
    assert len(rows) >= 10
    for r in rows:
        assert r["user_input"] and r["reference"] and r["reference_resources"]
        assert all("title" in x for x in r["reference_resources"])


def test_retrieval_metrics_with_aliases():
    refs = [{"title": "Structure and Interpretation of Computer Programs", "aliases": ["SICP"]},
            {"title": "How to Design Programs", "aliases": []}]
    m = retrieval_metrics(["Nothing here", "Read SICP first."], refs)
    assert m == {"resource_hit@k": 1.0, "resource_recall@k": 0.5, "resource_mrr": 0.5}
    assert retrieval_metrics(["no"], refs)["resource_mrr"] == 0.0


def test_generator_metrics():
    refs = [{"title": "Think Stats", "aliases": []}, {"title": "All of Statistics", "aliases": []}]
    recs = [{"title": "Think Stats", "grounded": True}, {"title": "Other", "grounded": False}]
    m = generator_metrics(recs, refs)
    assert m["grounded_rate"] == 0.5 and m["reference_coverage"] == 0.5


ragas = pytest.importorskip("ragas")


def _build(model: type) -> t.Any:
    """Fill any pydantic response model with plausible defaults."""
    values = {}
    for name, field in model.model_fields.items():
        values[name] = _value(field.annotation)
    return model(**values)


def _value(ann):
    origin = t.get_origin(ann)
    if origin in (list, t.List):
        (inner,) = t.get_args(ann) or (str,)
        return [_value(inner)]
    if origin is t.Union or str(origin) == "types.UnionType":
        return _value(next(a for a in t.get_args(ann) if a is not type(None)))
    if origin is t.Literal:
        return t.get_args(ann)[0]
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return _build(ann)
    return {str: "the topic", int: 1, float: 1.0, bool: True}.get(ann, "x")


def _stub_judge():
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    class StubLLM(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model):
            return _build(response_model)

        async def agenerate(self, prompt, response_model):
            return _build(response_model)

    class StubEmb(BaseRagasEmbedding):
        def embed_text(self, text, **kw):
            return [1.0, 0.0, 0.5]

        async def aembed_text(self, text, **kw):
            return [1.0, 0.0, 0.5]

    return StubLLM(), StubEmb()


def test_run_eval_end_to_end_with_stub_judge(ingested, tmp_path):
    build_index(ingested)
    summary = run_eval(ingested, retrievers=("hybrid", "bm25"), limit=5,
                       out_dir=tmp_path / "report", judge=_stub_judge(), concurrency=2)
    assert summary["ragas_error"] is None, summary["ragas_error"]
    hybrid = summary["by_retriever"]["hybrid"]
    for m in ("context_precision", "context_recall", "faithfulness", "answer_relevancy"):
        assert hybrid[m] is not None, m
    assert summary["by_retriever"]["bm25"]["faithfulness"] is None  # Ragas ran on hybrid only
    assert hybrid["resource_hit@k"] > 0
    report = (tmp_path / "report" / "report.md").read_text()
    assert "## Retrieval" in report and "| context_recall |" in report
    rows = [json.loads(x) for x in (tmp_path / "report" / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 10


def test_run_eval_without_judge_reports_error(ingested, tmp_path):
    build_index(ingested)
    summary = run_eval(ingested, retrievers=("hybrid",), limit=2, out_dir=tmp_path / "r")
    assert "judge" in summary["ragas_error"].lower()
    assert summary["by_retriever"]["hybrid"]["resource_hit@k"] is not None