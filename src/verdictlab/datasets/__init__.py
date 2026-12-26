"""Dataset registry, generator, and human annotation import/export utilities."""

from verdictlab.datasets.generator import (
    IN_DOMAIN_CATEGORIES,
    OOD_CATEGORY,
    generate_benchmark_dataset,
)
from verdictlab.datasets.human_import import export_blind_worksheet, import_human_csv
from verdictlab.datasets.registry import (
    DatasetBundle,
    DatasetManifest,
    LeakageError,
    aggregate_human_consensus,
    compute_dataset_hash,
    compute_split_hash,
    load_dataset_bundle,
    save_dataset_bundle,
)

__all__ = [
    "DatasetBundle",
    "DatasetManifest",
    "IN_DOMAIN_CATEGORIES",
    "LeakageError",
    "OOD_CATEGORY",
    "aggregate_human_consensus",
    "compute_dataset_hash",
    "compute_split_hash",
    "export_blind_worksheet",
    "generate_benchmark_dataset",
    "import_human_csv",
    "load_dataset_bundle",
    "save_dataset_bundle",
]
