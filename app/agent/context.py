"""Per-request state shared across tool calls.

This is what makes the tiering measurable rather than aspirational: every tool records
itself here, so ``tier_reached`` in the response is observed from what actually ran, not
self-reported by the model.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from app.models import DownloadedVideo, PostMetadata

# Which tier a tool call proves we reached.
TOOL_TIERS: dict[str, int] = {
    "fetch_post_metadata": 1,
    "download_video": 1,  # downloading alone proves nothing; the analysis tool sets the tier
    "transcribe_audio": 2,
    "read_video_frames": 3,
}


@dataclass
class RunContext:
    """Mutable scratch space for one analysis run."""

    url: str
    metadata: PostMetadata | None = None
    tools_used: list[str] = field(default_factory=list)
    tier_reached: int = 1

    # Memoised download, shared by Tier 2 and Tier 3 so we never fetch the video twice.
    video: DownloadedVideo | None = None
    _temp_dir: Path | None = None

    def record(self, tool_name: str) -> None:
        if tool_name not in self.tools_used:
            self.tools_used.append(tool_name)
        self.tier_reached = max(self.tier_reached, TOOL_TIERS.get(tool_name, 1))

    @property
    def temp_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="via_"))
        return self._temp_dir

    def cleanup(self) -> None:
        """Delete downloaded media. Called in a finally — we hold video only transiently."""
        if self._temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)
        self._temp_dir = None
        self.video = None
