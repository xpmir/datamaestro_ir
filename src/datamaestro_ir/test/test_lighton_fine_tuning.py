"""Tests for the LightOn embeddings-fine-tuning data classes (synthetic data)"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from datamaestro_ir.data.lighton import (
    EmbeddingsFineTuningSamples,
    EmbeddingsFineTuningTopics,
    embeddings_fine_tuning_docstore_iter,
)

# query 1: positive 10 (score 1.0), negatives 11..15
# query 2: positive 20 (score 0.5), negatives 21..22
ROWS = {
    "query_id": [1, 2],
    "document_ids": [[10, 11, 12, 13, 14, 15], [20, 21, 22]],
    "scores": [[1.0, 0.995, 0.9, 0.8, 0.99, 0.7], [0.5, 0.4, 0.3]],
}


@pytest.fixture
def score_shards(tmp_path):
    paths = []
    for ix in range(2):
        path = tmp_path / f"scores-{ix}.parquet"
        pq.write_table(pa.table({k: [v[ix]] for k, v in ROWS.items()}), path)
        paths.append(path)
    return paths


def _ids(sample):
    return [d.document["id"] for d in sample.documents]


def test_samples_raw(score_shards):
    samples = list(EmbeddingsFineTuningSamples.C(id="x", paths=score_shards))
    assert [s.query["id"] for s in samples] == ["1", "2"]
    # Positive first, then all the negatives in mining order
    assert _ids(samples[0]) == ["10", "11", "12", "13", "14", "15"]
    assert samples[0].documents[1].score == pytest.approx(0.995)
    assert _ids(samples[1]) == ["20", "21", "22"]


def test_samples_nv_threshold(score_shards):
    samples = list(
        EmbeddingsFineTuningSamples.C(id="x", paths=score_shards, nv_threshold=0.99)
    )
    # 0.995 and 0.99 are >= 0.99 * 1.0: removed (false negatives)
    assert _ids(samples[0]) == ["10", "12", "13", "15"]
    assert _ids(samples[1]) == ["20", "21", "22"]


def test_samples_num_negatives(score_shards):
    samples = list(
        EmbeddingsFineTuningSamples.C(
            id="x", paths=score_shards, nv_threshold=0.99, num_negatives=3
        )
    )
    # Query 2 has only 2 negatives: skipped
    assert len(samples) == 1
    assert _ids(samples[0]) == ["10", "12", "13", "15"]


def test_topics(tmp_path):
    path = tmp_path / "queries.parquet"
    pq.write_table(pa.table({"query_id": [1, 2], "query": ["q one", "q two"]}), path)
    topics = list(EmbeddingsFineTuningTopics.C(id="x", path=path))
    assert [t["id"] for t in topics] == ["1", "2"]
    assert topics[1]["text_item"].text == "q two"


def test_docstore_iter(tmp_path):
    paths = []
    for ix, (doc_id, text) in enumerate([(10, "first doc"), (11, "second doc")]):
        path = tmp_path / f"docs-{ix}.parquet"
        pq.write_table(pa.table({"document_id": [doc_id], "document": [text]}), path)
        paths.append(path)
    assert list(embeddings_fine_tuning_docstore_iter(paths)) == [
        ({"id": "10"}, b"\0first doc"),
        ({"id": "11"}, b"\0second doc"),
    ]
