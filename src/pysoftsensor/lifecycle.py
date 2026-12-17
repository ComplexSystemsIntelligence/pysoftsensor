"""Lifecycle records: the soft sensor card and a file-based model registry.

A soft sensor that runs in a plant is a piece of measurement equipment.  Like any instrument
it needs a data sheet – what it measures, from which inputs, in which range it is valid, how
accurate it was when it was released and who is responsible for it.  The
:class:`SoftSensorCard` is that data sheet (in the spirit of the *model cards* of Mitchell et
al., 2019); the :class:`ModelRegistry` keeps the versions, their cards and their release stage.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

__all__ = ["SoftSensorCard", "ModelRegistry"]


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, pd.Timedelta):
        return str(o)
    return o


@dataclass
class SoftSensorCard:
    """Data sheet of a soft sensor version."""

    name: str
    target: str
    unit: str = ""
    version: str = "0.1.0"
    purpose: str = ""
    owner: str = ""
    inputs: list = field(default_factory=list)
    window: str = ""
    delays: dict = field(default_factory=dict)
    model: str = ""
    training_period: tuple = ("", "")
    n_train: int = 0
    validation: dict = field(default_factory=dict)
    interval: dict = field(default_factory=dict)
    valid_ranges: dict = field(default_factory=dict)
    applicability_domain: dict = field(default_factory=dict)
    monitoring: dict = field(default_factory=dict)
    limitations: list = field(default_factory=list)
    approved_by: str = ""
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict:
        return _plain(asdict(self))

    def to_json(self, path=None) -> str:
        s = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        if path:
            Path(path).write_text(s, encoding="utf-8")
        return s

    def to_yaml(self, path=None) -> str:
        """YAML text (needs PyYAML; falls back to JSON, which is valid YAML)."""
        try:
            import yaml
            s = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        except ImportError:  # pragma: no cover
            s = self.to_json()
        if path:
            Path(path).write_text(s, encoding="utf-8")
        return s

    @classmethod
    def load(cls, path) -> SoftSensorCard:
        text = Path(path).read_text(encoding="utf-8")
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            import yaml
            d = yaml.safe_load(text)
        return cls(**d)

    def check(self) -> list:
        """Release check: the fields that must be filled before deployment."""
        missing = []
        for f in ["purpose", "owner", "inputs", "window", "model", "validation", "valid_ranges",
                  "monitoring", "approved_by"]:
            if not getattr(self, f):
                missing.append(f)
        return missing

    def to_markdown(self) -> str:
        v = self.validation
        lines = [f"# Soft sensor card – {self.name} (v{self.version})", "",
                 f"**Target:** {self.target} [{self.unit}]  ", f"**Purpose:** {self.purpose}  ",
                 f"**Owner:** {self.owner}  ", f"**Model:** {self.model}  ",
                 f"**Inputs:** {', '.join(map(str, self.inputs))} (window {self.window})  ",
                 f"**Training period:** {self.training_period[0]} – {self.training_period[1]}"
                 f" ({self.n_train} laboratory samples)", "", "## Validation", ""]
        def fmt(x):
            if isinstance(x, float):
                return f"{x:.4g}"
            if isinstance(x, dict):
                return ", ".join(f"{a} {fmt(b)}" for a, b in x.items() if a != "n")
            return str(x)
        lines += [f"- {k}: {fmt(v[k])}" for k in v]
        lines += ["", "## Valid input ranges", ""]
        lines += [f"- {k}: {r[0]:.4g} … {r[1]:.4g}" for k, r in self.valid_ranges.items()]
        if self.monitoring:
            lines += ["", "## Monitoring", ""] + [f"- {k}: {fmt(x)}" for k, x in self.monitoring.items()]
        if self.limitations:
            lines += ["", "## Limitations", ""] + [f"- {x}" for x in self.limitations]
        lines += ["", f"Approved by: {self.approved_by or '—'} · created {self.created}"]
        return "\n".join(lines)


class ModelRegistry:
    """Versioned storage of soft sensors with stages (``staging``, ``production``, ``archived``).

    Each version is a folder ``<root>/<name>/vN`` holding the pickled sensor (joblib) and its card
    (JSON); ``registry.json`` records the stage history.  The registry is deliberately simple –
    the same concepts map one-to-one to MLflow's model registry when a server is available.
    """

    STAGES = ("staging", "production", "archived")

    def __init__(self, root="registry"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_file = self.root / "registry.json"
        self.index = json.loads(self.index_file.read_text()) if self.index_file.exists() else []

    def _save(self):
        self.index_file.write_text(json.dumps(self.index, indent=2))

    def register(self, sensor, card: SoftSensorCard | None = None, stage: str = "staging",
                 note: str = "") -> str:
        import joblib
        card = card or sensor.card()
        n = 1 + sum(1 for e in self.index if e["name"] == card.name)
        version = f"v{n}"
        card.version = f"{n}.0.0"
        d = self.root / card.name / version
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(sensor, d / "sensor.joblib")
        card.to_json(d / "card.json")
        self.index.append({"name": card.name, "version": version, "stage": stage,
                           "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "note": note, "validation": _plain(card.validation)})
        self._save()
        return version

    def promote(self, name: str, version: str, stage: str = "production"):
        """Move a version to ``stage``; the previous production version is archived."""
        if stage not in self.STAGES:
            raise ValueError(f"stage must be one of {self.STAGES}")
        for e in self.index:
            if e["name"] == name and stage == "production" and e["stage"] == "production":
                e["stage"] = "archived"
            if e["name"] == name and e["version"] == version:
                e["stage"] = stage
        self._save()

    def list(self) -> pd.DataFrame:
        return pd.DataFrame(self.index)

    def load(self, name: str, version: str | None = None, stage: str = "production"):
        import joblib
        if version is None:
            cand = [e for e in self.index if e["name"] == name and e["stage"] == stage]
            if not cand:
                raise KeyError(f"no {stage} version of '{name}'")
            version = cand[-1]["version"]
        return joblib.load(self.root / name / version / "sensor.joblib")
