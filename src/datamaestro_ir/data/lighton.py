"""Dataset-specific subclasses for LightOn datasets."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Iterator, Optional

from experimaestro import Meta, Param, field

from datamaestro.definitions import datatags
from . import Topics
from .base import IDRecord, IDTextRecord, ScoredDocument, SimpleTextItem
from .distillation import (
    ListwiseDistillationSample,
    ListwiseDistillationSamples,
    PointwiseDistillationSample,
)
from .huggingface import HuggingFacePointwiseDistillationSamples


logger = logging.getLogger(__name__)


@datatags("pre-training")
class EmbeddingsPreTrainingSamples(HuggingFacePointwiseDistillationSamples):
    """``lightonai/embeddings-pre-training`` pointwise samples with the
    dataset-specific recipe knobs.

    The HuggingFace dataset exposes a ``drop`` bool and a ``duplicate``
    (nullable int) column; the recommended pre-training subset is
    ``drop=False AND duplicate IS NULL``. For the FineWeb-Edu-style
    "top-K%" recipe, set :attr:`top_percentile` to a float in ``(0, 1]``.
    """

    drop_field: Meta[str] = field(default="drop", ignore_default=True)
    """Name of the drop-flag column."""

    duplicate_field: Meta[str] = field(default="duplicate", ignore_default=True)
    """Name of the duplicate-index column."""

    filter_drop: Meta[bool] = field(default=True, ignore_default=True)
    """When True, skip rows where ``drop_field`` is True."""

    filter_duplicate: Meta[bool] = field(default=True, ignore_default=True)
    """When True, skip rows where ``duplicate_field`` is not None."""

    min_similarity: Meta[Optional[float]] = field(default=None, ignore_default=True)
    """Minimum similarity (inclusive). Rows below are skipped."""

    top_percentile: Meta[Optional[float]] = field(default=None, ignore_default=True)
    """If set (e.g. ``0.35``), keep only the top fraction of rows by
    similarity. The threshold is estimated from a reservoir sample (see
    :attr:`percentile_sample_size`) so this works in streaming mode
    without a full first pass — reproduction of the upstream recipe is
    therefore accurate up to sampling error."""

    percentile_sample_size: Meta[int] = field(default=1_000_000, ignore_default=True)
    """Reservoir-sample size used to estimate the ``top_percentile``
    threshold. Larger = more faithful to the exact quantile at the cost
    of a longer warmup."""

    percentile_sample_seed: Meta[int] = field(default=0, ignore_default=True)
    """Seed for the reservoir sampler so threshold estimation is
    deterministic."""

    shuffle_seed: Param[Optional[int]] = field(default=None, ignore_default=True)
    """If set, pass through to the HuggingFace dataset's ``.shuffle(seed=…)``
    so iteration order is randomised per source. Meant to pair with a
    cross-source random interleave (e.g.
    :class:`~datamaestro_ir.data.distillation.RandomInterleavePointwiseDistillationSamples`)
    for fully shuffled training streams. ``Param`` — different seeds
    produce different sample orderings, so this affects identity."""

    shuffle_buffer_size: Param[int] = field(default=10_000, ignore_default=True)
    """Buffer size for streaming-mode shuffle (HF approximates a full
    permutation with a rolling buffer of this size). ``Param`` because
    the approximation quality — and thus the exact stream of rows — is
    a function of the buffer size."""

    def _iter_data(self):
        ds = self.data
        if self.shuffle_seed is not None:
            if self.streaming:
                ds = ds.shuffle(
                    seed=self.shuffle_seed,
                    buffer_size=self.shuffle_buffer_size,
                )
            else:
                ds = ds.shuffle(seed=self.shuffle_seed)
        return iter(ds)

    def __iter__(self) -> Iterator[PointwiseDistillationSample]:
        threshold = self._resolve_percentile_threshold()
        for row in self._iter_data():
            if self.filter_drop and self._get(row, self.drop_field):
                continue
            if (
                self.filter_duplicate
                and self._get(row, self.duplicate_field) is not None
            ):
                continue
            sim = float(row[self.score_field])
            if self.min_similarity is not None and sim < self.min_similarity:
                continue
            if threshold is not None and sim < threshold:
                continue
            yield self._build_sample(row)

    @staticmethod
    def _get(row, key):
        """Row accessor that tolerates missing keys (HF streaming rows
        sometimes omit optional columns)."""
        try:
            return row[key]
        except (KeyError, IndexError):
            return None

    def _resolve_percentile_threshold(self) -> Optional[float]:
        if self.top_percentile is None:
            return None
        if not (0.0 < self.top_percentile <= 1.0):
            raise ValueError(
                f"top_percentile must be in (0, 1]; got {self.top_percentile!r}"
            )

        logger.info(
            "Estimating top-%.3f similarity threshold from a reservoir "
            "sample of up to %d rows (seed=%d)",
            self.top_percentile,
            self.percentile_sample_size,
            self.percentile_sample_seed,
        )
        rng = random.Random(self.percentile_sample_seed)
        sample: list[float] = []
        k = self.percentile_sample_size
        for idx, row in enumerate(self.data):
            # Respect the drop/duplicate filters when estimating; otherwise
            # the threshold would be biased by rows we won't emit.
            if self.filter_drop and self._get(row, self.drop_field):
                continue
            if (
                self.filter_duplicate
                and self._get(row, self.duplicate_field) is not None
            ):
                continue
            sim = float(row[self.score_field])
            if len(sample) < k:
                sample.append(sim)
            else:
                j = rng.randint(0, idx)
                if j < k:
                    sample[j] = sim

        if not sample:
            logger.warning(
                "No rows available to estimate top_percentile threshold; "
                "returning +inf (nothing will be yielded)."
            )
            return float("inf")

        sample.sort(reverse=True)
        cutoff_index = max(1, int(len(sample) * self.top_percentile))
        threshold = sample[cutoff_index - 1]
        logger.info(
            "top-%.3f threshold estimated at similarity >= %.6f (from %d sampled rows)",
            self.top_percentile,
            threshold,
            len(sample),
        )
        return threshold


# ---- lightonai/embeddings-fine-tuning --------------------------------------


def _iter_parquet_rows(paths: list[Path], columns: list[str], batch_size=10_000):
    """Iterates over the rows (as tuples) of a list of parquet files"""
    import pyarrow.parquet as pq

    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            yield from zip(*(batch.column(c).to_pylist() for c in columns))


def embeddings_fine_tuning_docstore_iter(
    paths: list[Path],
) -> Iterator[tuple[dict[str, str], bytes]]:
    """Iterates over the documents of ``lightonai/embeddings-fine-tuning``
    (``document_id`` / ``document`` columns) for a
    :class:`~datamaestro_ir.data.beir.BeirDocumentStore` (no title)"""
    for doc_id, text in _iter_parquet_rows(paths, ["document_id", "document"]):
        yield {"id": str(doc_id)}, ("\0" + text).encode("utf-8")


class EmbeddingsFineTuningTopics(Topics):
    """Queries of ``lightonai/embeddings-fine-tuning`` (``query_id`` /
    ``query`` columns)"""

    path: Meta[Path]

    def iter(self) -> Iterator[IDTextRecord]:
        for query_id, text in _iter_parquet_rows([self.path], ["query_id", "query"]):
            yield {"id": str(query_id), "text_item": SimpleTextItem(text=text)}


@datatags("fine-tuning", "hard negatives")
class EmbeddingsFineTuningSamples(ListwiseDistillationSamples):
    """Mined hard negatives of ``lightonai/embeddings-fine-tuning``

    Each source row holds a query ID, the positive document ID followed by
    2048 mined negatives, and their similarity with the query computed by
    the mining model (gte-modernbert-base). **These are not teacher
    (cross-encoder) scores.**

    Samples are :class:`ListwiseDistillationSample` of IDs: the first
    document is the positive one, followed by the negatives in mining
    order; scores are the raw mining similarities.

    Without filtering parameters, all the negatives are returned. The
    dataset card recipe (nv-retrieve filtering) corresponds to
    ``nv_threshold=0.99`` and ``num_negatives=50``.
    """

    paths: Meta[list[Path]]
    """The parquet files (``scores`` subset)"""

    nv_threshold: Param[Optional[float]] = field(default=None, ignore_default=True)
    """If set, only keep negatives whose score is below ``nv_threshold``
    times the score of the positive (false negative filtering)"""

    num_negatives: Param[Optional[int]] = field(default=None, ignore_default=True)
    """If set, keep (in mining order) the first ``num_negatives`` negatives
    and skip queries with fewer negatives"""

    def __iter__(self) -> Iterator[ListwiseDistillationSample]:
        for row in _iter_parquet_rows(
            self.paths, ["query_id", "document_ids", "scores"], batch_size=1_000
        ):
            sample = self._build_sample(*row)
            if sample is not None:
                yield sample

    def _build_sample(
        self, query_id, document_ids: list, scores: list[float]
    ) -> Optional[ListwiseDistillationSample]:
        assert len(document_ids) == len(scores), "documents and scores lengths differ"
        positive_score = scores[0]

        negatives = []
        for doc_id, score in zip(document_ids[1:], scores[1:]):
            if (
                self.nv_threshold is not None
                and score >= self.nv_threshold * positive_score
            ):
                continue
            negatives.append(ScoredDocument(IDRecord(id=str(doc_id)), float(score)))
            if self.num_negatives is not None and len(negatives) >= self.num_negatives:
                break

        if self.num_negatives is not None and len(negatives) < self.num_negatives:
            return None

        positive = ScoredDocument(
            IDRecord(id=str(document_ids[0])), float(positive_score)
        )
        return ListwiseDistillationSample(
            query=IDRecord(id=str(query_id)), documents=[positive] + negatives
        )
