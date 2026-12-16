"""Constants shared by the project modules: the record format and the phases."""
from __future__ import annotations


FORMAT = "useml-run/1"

#: The phases of a project, in order: (key, title, words of a step's name or function that
#: put it there). The word found first in the function's name decides (else in the step's
#: name); a project can override with `[project.phases]`.
PHASES = [
    ("datasets", "Datasets & benchmarks", r"download|fetch|ingest|dataset|load_data|scrape"),
    ("processing", "Data processing", r"prep|process|extract|tokeni[sz]|encod|embed|feature|clean|split|augment|index|cache|convert"),
    ("modeling", "Modeling", r"model|build|arch|network|net\b|init|construct|define"),
    ("training", "Training", r"train|fit|finetune|fine_tune|optimi[sz]|learn|pretrain"),
    ("evaluation", "Evaluation on benchmarks", r"eval|test|score|bench|report|metric|validat|predict|infer|leaderboard"),
    ("custom", "Custom evaluation", r"plot|visual|figure|viz|tsne|t_sne|umap|pca|analy|inspect|explain|attention|probe|cluster|embedding_map|qualitative"),
]
PHASE_KEYS = [key for key, _, _ in PHASES]
_CHECK_ORDER = ["custom", "evaluation", "training", "modeling", "processing", "datasets"]
CARD_FIELDS = {            # field -> characters kept
    "title": 120,          # its full name: "CIFAR-10"
    "description": 1200,   # what it holds, where it comes from
    "use": 40,             # training, evaluation, both
    "kind": 40,            # image, text, audio, video, graph, molecule, protein, table, time-series, synthetic
    "size": 120,           # "118k train / 5k val images"
    "task": 400,           # a benchmark: what the model must do, how it is scored
    "metric": 80,          # a benchmark: its main metric
    "dataset": 120,        # a benchmark: the dataset it is measured on
    "example": 800,        # one record, written out: "photo of a kitchen → person, cup; person–holds–cup"
    "image": 400,          # the URL of an example image (public)
    "url": 400,            # its page
    "license": 80,
}
CARD_USES = ("training", "evaluation", "both")
