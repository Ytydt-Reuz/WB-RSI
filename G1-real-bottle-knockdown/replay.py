"""Recompute the two RGB-D locks from the hardware demo without robot I/O."""

import json
from pathlib import Path

import numpy as np

from bottle_task import recheck
from integration import BottleCamera, Frame


EVIDENCE = Path(__file__).resolve().parent / "evidence"


def frames(record):
    """Feed the original registered depths and detector output through the public port."""
    with np.load(EVIDENCE / "lock-depth.npz", allow_pickle=False) as archive:
        depths = archive["depth"]
    for row, depth in zip(record["frames"], depths, strict=True):
        yield Frame(
            frame=row["frame"],
            time_s=row["time_s"],
            depth_m=depth.astype(np.float32) * record["depth_scale_m"],
            intrinsics=tuple(record["intrinsics"]),
            origin_m=np.array(row["origin_m"]),
            rotation=np.array(row["rotation"]),
            boxes=tuple((tuple(box), score) for box, score in row["boxes"]),
        )


def replay():
    record = json.loads((EVIDENCE / "demo.json").read_text(encoding="utf-8"))
    camera = BottleCamera(frames(record).__next__)
    before, after = camera.locate(), camera.locate()
    for actual, expected in zip((before, after), record["locks"], strict=True):
        if actual is None or [m.frame for m in actual.observations] != expected["frame_ids"]:
            raise ValueError("Could not reproduce the recorded lock")
        if actual.top_clipped != expected["top_clipped"]:
            raise ValueError("Bottle visibility changed")
        np.testing.assert_allclose(actual.center, expected["center_m"], rtol=0, atol=1e-5)
    reason = recheck(before, after)
    if reason is not None:
        raise ValueError(f"Recorded recheck failed ({reason})")
    return {
        "frame_ids": [[m.frame for m in lock.observations] for lock in (before, after)],
        "center_shift_mm": round(float(np.linalg.norm(after.center - before.center)) * 1000, 3),
        "top_clipped": after.top_clipped,
        "recorded": record["recorded"],
    }


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
