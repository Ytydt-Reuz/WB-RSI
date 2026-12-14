"""Optional World Model Planning forecast adapter for the G1 box-transfer decision step."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from importlib import import_module
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class WorldModelPlanner:
    adapter: str
    checkpoint_sha256: str
    predict: Callable

    def forecast(self, rgb_path, observation, candidates, output):
        """Return one text forecast per supported candidate, or an empty mapping."""
        if not candidates:
            return {}
        if rgb_path is None or not Path(rgb_path).is_file():
            raise ValueError('World Model Planning requires the current robot-camera RGB frame')
        output.mkdir(parents=True, exist_ok=False)
        forecast = self.predict(rgb_path=Path(rgb_path), observation=deepcopy(observation),
                                candidates=deepcopy(candidates), output=output)
        if (not isinstance(forecast, dict) or not forecast.keys() <= candidates.keys()
                or any(not isinstance(value, str) or not value.strip() or len(value) > 1000
                       for value in forecast.values())):
            raise ValueError('World Model Planning must return short text forecasts keyed by supplied candidate ID')
        return forecast


def load_world_model(checkpoint, adapter):
    """Import the operator-configured backend only when both inputs are supplied."""
    if checkpoint is None and adapter is None:
        return None
    if checkpoint is None or adapter is None:
        raise ValueError('World Model Planning requires both --world-model-checkpoint and --world-model-adapter')
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f'World Model Planning checkpoint file does not exist: {checkpoint}')
    module_name, _, factory_name = adapter.partition(':')
    if not module_name or not factory_name.isidentifier():
        raise ValueError('World Model Planning adapter must be a module:factory reference')
    with checkpoint.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    factory = getattr(import_module(module_name), factory_name)
    predict = factory(checkpoint)
    if not callable(predict):
        raise ValueError('World Model Planning adapter factory must return a forecast callable')
    return WorldModelPlanner(adapter, digest, predict)
