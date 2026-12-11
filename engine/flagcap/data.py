"""Load ContractNLI (Koreeda & Manning, 2021) into plain dataclasses.

Each document comes pre-split into candidate spans with character offsets. The 17 fixed
hypotheses play the role of an owner's requirement checklist. Labels map to findings:

    Entailment     -> "complies"        (no finding)
    Contradiction  -> "noncompliance"   (non-compliance finding)
    NotMentioned   -> "gap"             (gap finding)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

LABEL_MAP = {"Entailment": "complies", "Contradiction": "noncompliance", "NotMentioned": "gap"}
CLASSES = ("complies", "noncompliance", "gap")
ISSUE_TYPES = ("noncompliance", "gap")

DEFAULT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "contract-nli")


@dataclass(frozen=True)
class Requirement:
    rid: str
    title: str
    text: str


@dataclass
class Document:
    doc_id: str
    file_name: str
    text: str
    spans: list[tuple[int, int]]
    labels: dict[str, str] = field(default_factory=dict)  # rid -> class
    evidence: dict[str, list[int]] = field(default_factory=dict)  # rid -> gold span indices

    def sentence(self, i: int) -> str:
        a, b = self.spans[i]
        return self.text[a:b]

    @property
    def sentences(self) -> list[str]:
        return [self.text[a:b] for a, b in self.spans]


def _load_split(path: str, split: str) -> tuple[list[Document], list[Requirement]]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    reqs = [
        Requirement(rid, v["short_description"], v["hypothesis"])
        for rid, v in sorted(raw["labels"].items(), key=lambda kv: int(kv[0].split("-")[1]))
    ]
    docs = []
    for d in raw["documents"]:
        ann = d["annotation_sets"][0]["annotations"]
        docs.append(
            Document(
                doc_id=f"{split}-{d['id']}",
                file_name=d["file_name"],
                text=d["text"],
                spans=[(int(a), int(b)) for a, b in d["spans"]],
                labels={rid: LABEL_MAP[a["choice"]] for rid, a in ann.items()},
                evidence={rid: list(a["spans"]) for rid, a in ann.items()},
            )
        )
    return docs, reqs


def load(split: str, data_dir: str = DEFAULT_DIR) -> tuple[list[Document], list[Requirement]]:
    """Load one official split: 'train', 'dev' or 'test'."""
    return _load_split(os.path.join(data_dir, f"{split}.json"), split)


def load_all(data_dir: str = DEFAULT_DIR):
    train, reqs = load("train", data_dir)
    dev, _ = load("dev", data_dir)
    test, _ = load("test", data_dir)
    return train, dev, test, reqs
