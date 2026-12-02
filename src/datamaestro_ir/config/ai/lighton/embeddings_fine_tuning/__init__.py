"""LightOn embeddings-fine-tuning datasets.

Registers https://huggingface.co/datasets/lightonai/embeddings-fine-tuning
(the supervised fine-tuning data of DenseOn / LateOn, also used by SPARSEUP),
for each of its 7 sources, under ``ai.lighton.embeddings_fine_tuning.<name>``:

- ``<name>.documents``: the document store
- ``<name>.queries``: the queries
- ``<name>.samples``: the positive and mined hard negatives of each query,
  filtered as in the dataset card (nv-retrieve filtering: negatives whose
  mining score is below 0.99 times the positive score, first 50 kept, queries
  with fewer negatives skipped). Use
  :class:`~datamaestro_ir.data.lighton.EmbeddingsFineTuningSamples` with the
  same ``paths`` to use other filtering parameters (or none).

Scores are the similarities computed by the mining model
(gte-modernbert-base), not teacher scores.
"""

from datamaestro.download.single import FileDownloader

from datamaestro_ir.data.lighton import (
    EmbeddingsFineTuningSamples,
    EmbeddingsFineTuningTopics,
    embeddings_fine_tuning_docstore_iter,
)
from datamaestro_ir.definitions import DatasetFactory

REPO_ID = "lightonai/embeddings-fine-tuning"
URL = f"https://huggingface.co/datasets/{REPO_ID}"

# Pinned dataset revision
REVISION = "1ca463331ed637d25c1058567e932e0d3bad2983"
BASE_URL = f"{URL}/resolve/{REVISION}"

# Recipe of the dataset card
NV_THRESHOLD = 0.99
NUM_NEGATIVES = 50

# source -> (number of documents, number of document shards, number of
# score shards)
SOURCES = {
    "fever": (5_384_865, 6, 10),
    "fiqa": (57_599, 1, 1),
    "hotpotqa": (5_220_635, 3, 12),
    "msmarco": (8_841_661, 7, 35),
    "nq": (10_120_660, 7, 10),
    "squadv2": (19_029, 1, 9),
    "trivia": (20_970_784, 27, 49),
}


def _shards(subset: str, name: str, count: int) -> dict[str, FileDownloader]:
    """Returns the resources (attribute name -> downloader) of the shards"""
    shards = {}
    for ix in range(count):
        filename = f"{name}-{ix:05d}-of-{count:05d}.parquet"
        shards[f"{subset.upper()}_{ix:05d}"] = FileDownloader(
            filename, f"{BASE_URL}/{subset}/{filename}"
        )
    return shards


def _register_samples(datasets: DatasetFactory, name: str, shards: dict):
    varnames = list(shards)

    def config(self) -> EmbeddingsFineTuningSamples:
        return EmbeddingsFineTuningSamples.C(
            id=self.__dataset__.id,
            paths=[getattr(self, varname).path for varname in varnames],
            nv_threshold=NV_THRESHOLD,
            num_negatives=NUM_NEGATIVES,
        )

    return datasets.register(
        f"{name}.samples",
        EmbeddingsFineTuningSamples,
        config,
        resources=shards,
        url=URL,
        doc=f"Positive and mined hard negatives ({name}), card filtering",
    )


def register_embeddings_fine_tuning():
    datasets = DatasetFactory(
        __name__,
        prefix="ai.lighton.embeddings_fine_tuning",
        class_prefix="LightOnEmbeddingsFineTuning",
    )
    for name, (doc_count, doc_shards, score_shards) in SOURCES.items():
        datasets.docstore(
            f"{name}.documents",
            _shards("documents", name, doc_shards),
            iter_factory=embeddings_fine_tuning_docstore_iter,
            doc_count=doc_count,
            url=URL,
            doc=f"Documents of LightOn embeddings-fine-tuning ({name})",
            languages=["en"],
        )
        datasets.file(
            f"{name}.queries",
            EmbeddingsFineTuningTopics,
            url=URL,
            doc=f"Queries of LightOn embeddings-fine-tuning ({name})",
            QUERIES=FileDownloader(
                f"{name}.parquet",
                f"{BASE_URL}/queries/{name}-00000-of-00001.parquet",
            ),
        )
        _register_samples(datasets, name, _shards("scores", name, score_shards))


register_embeddings_fine_tuning()
