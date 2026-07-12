"""Local-folder dataset adapters (T15).

Downloads are manual — the adapters only read local folders. See
docs/DATASETS.md for the expected layout, sources and licence notes.
"""
from dataclasses import dataclass, field


@dataclass
class ClipRecord:
    path: str
    source: str            # "cadp" | "tudat-real" | "tudat-sim"
    positive: bool = True  # accident clip vs negative/control clip
    onset_s: float | None = None
    meta: dict = field(default_factory=dict)


from .cadp import cadp_clips      # noqa: E402,F401
from .tudat import tudat_clips    # noqa: E402,F401
