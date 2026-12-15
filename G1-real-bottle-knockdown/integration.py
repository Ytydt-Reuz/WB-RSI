"""Connect synchronized G1 observations and an application-owned controller."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from bottle_geometry import locate_visible_body, observed_center
from bottle_task import Candidate, Lock, lock_three

Box = tuple[tuple[float, float, float, float], float]


@dataclass(frozen=True)
class Frame:
    """One registered frame and the camera pose at its exposure time.

    The columns of rotation are the optical axes in the fixed task frame.
    The detector boxes and intrinsics use the original RGB pixel grid.
    """

    frame: int
    time_s: float
    depth_m: np.ndarray
    intrinsics: tuple[float, float, float, float]
    origin_m: np.ndarray
    rotation: np.ndarray
    boxes: tuple[Box, ...]
    rgb: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.frame, Integral) or isinstance(self.frame, bool) or self.frame < 0:
            raise ValueError("Expected a nonnegative frame number")
        if self.depth_m.ndim != 2 or self.depth_m.dtype.kind != "f":
            raise ValueError("Expected a registered depth array in metres")
        if self.rgb is not None and self.rgb.shape != (*self.depth_m.shape, 3):
            raise ValueError("RGB and depth must share the same pixel grid")
        if len(self.intrinsics) != 4 or min(self.intrinsics[:2]) <= 0:
            raise ValueError("Expected camera intrinsics fx, fy, cx, cy")
        if self.origin_m.shape != (3,) or self.rotation.shape != (3, 3):
            raise ValueError("Invalid camera pose dimensions")
        if not np.isfinite([self.time_s, *self.intrinsics, *self.origin_m]).all():
            raise ValueError("Invalid frame timestamp or camera parameters")
        if not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-5) or not np.isclose(
            np.linalg.det(self.rotation), 1.0
        ):
            raise ValueError("Expected a rotation from optical to task coordinates")
        for box, score in self.boxes:
            if len(box) != 4 or not np.isfinite(box).all() or not 0 <= score <= 1:
                raise ValueError("Invalid bottle detection")
            left, top, right, bottom = box
            height, width = self.depth_m.shape
            if max(left, 0) >= min(right, width) or max(top, 0) >= min(bottom, height):
                raise ValueError("Detection must intersect the registered image")

    def upright(self):
        if len(self.boxes) != 1:
            return None
        box, score = self.boxes[0]
        point, _ = locate_visible_body(
            box,
            score,
            self.depth_m,
            self.intrinsics,
            self.origin_m,
            self.rotation,
            self.frame,
            self.time_s,
        )
        return point

    def result(self, before: Lock) -> str:
        if len(self.boxes) != 1:
            return "unknown"
        upright = self.upright()
        if upright is not None and np.linalg.norm(upright.center - before.center) < 0.12:
            return "still_on_support"
        box, _ = self.boxes[0]
        point = observed_center(box, self.depth_m, self.intrinsics, self.origin_m, self.rotation)
        if (
            point is not None
            and point[2] < before.base_z - 0.08
            and np.linalg.norm(point[:2] - before.center[:2]) < 0.7
        ):
            return "observed_below_support"
        return "unknown"


class BottleCamera:
    """Use a single ordered stream across search, localization and verification."""

    def __init__(self, read: Callable[[], Frame]):
        self._read = read
        self._previous = None

    def next_frame(self) -> Frame:
        frame = self._read()
        if self._previous is not None:
            seq, timestamp = self._previous
            if frame.frame <= seq or frame.time_s <= timestamp:
                raise ValueError("Frame number and timestamp must both increase")
        self._previous = frame.frame, frame.time_s
        return frame

    def locate(self) -> Lock | None:
        window = []
        for _ in range(7):
            point = self.next_frame().upright()
            if point is None:
                window.clear()
                continue
            window.append(point)
            lock = lock_three(window[-3:])
            if lock is not None:
                return lock
        return None

    def inspect(self, before: Lock) -> str:
        labels = [self.next_frame().result(before) for _ in range(5)]
        if labels[-1] != "unknown" and len(set(labels[-3:])) == 1:
            return labels[-1]
        return "unconfirmed"


@dataclass
class Ports:
    """Bindings for a single authorized hardware session."""

    camera: BottleCamera
    begin: Callable[[], None]
    look: Callable[[str], None]
    plan: Callable[[Lock], dict[str, Candidate]]
    execute: Callable[[Candidate, Lock], None]
    return_to_stand: Callable[[], None]
    hold: Callable[[], None]

    def locate(self) -> Lock | None:
        return self.camera.locate()

    def verify(self, before: Lock) -> str:
        result = self.camera.inspect(before)
        if result == "unconfirmed":
            self.return_to_stand()
            result = self.camera.inspect(before)
        return result


# The application builds feasible views from the held pose and keeps the trajectories local.
Views = Mapping[str, Mapping[str, float]]
SelectView = Callable[[Frame, str, Views, str | None], str | None]


class ActiveSearch:
    """Let a visual agent choose a named view, accept the current one or stop."""

    def __init__(
        self,
        ports: Ports,
        available: Callable[[], Views],
        select: SelectView,
        *,
        initial="standing",
        max_moves=2,
    ):
        self.ports = ports
        self.available = available
        self.select = select
        self.current = initial
        self.max_moves = max_moves
        self.visited = {initial}

    def __call__(self, failure: str | None) -> str | None:
        while True:
            remaining = self.max_moves - (len(self.visited) - 1)
            if failure is not None and remaining <= 0:
                return None
            frame = self.ports.camera.next_frame()
            choices = (
                {
                    name: dict(pose)
                    for name, pose in self.available().items()
                    if name not in self.visited
                }
                if remaining > 0
                else {}
            )
            allowed = frozenset(choices)
            view = self.select(frame, self.current, choices, failure)
            if view is None:
                return None
            if view == self.current:
                # A rejected lock or plan requires a different viewpoint.
                return self.current if failure is None else None
            if view not in allowed:
                raise ValueError("View selection outside the current candidate set")
            self.ports.look(view)
            self.visited.add(view)
            self.current = view
            failure = None
