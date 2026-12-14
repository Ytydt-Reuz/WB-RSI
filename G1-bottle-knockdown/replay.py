"""Replay the recorded World Model Planning decision and independently check MuJoCo outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parent / "evidence"
CANDIDATES = ("sweep_forward", "sweep_side", "sweep_high")


def replay_native(output, sonic_dir):
    from g1_table4.execution import NativeSession, write_json
    from g1_table4.world_model_ranking import rank_displacements

    record = json.loads((EVIDENCE / "native_g1.json").read_text())
    with np.load(EVIDENCE / "native_g1_forecasts.npz", allow_pickle=False) as archive:
        score = rank_displacements(archive["anchor"], {name: archive[name] for name in CANDIDATES})
    action = score["selected_action"]
    if action != record["action"]:
        raise RuntimeError("Ranking differs from the archived action")

    with NativeSession(record["layout"], output, sonic_dir=sonic_dir) as session:
        session.initialize()
        session.execute_compiled(session.compile_bottle(action))
        outcome = session.episode.result()
        write_json(output / "forecast_ranking.json", score)
    print(f"{record['layout']['layout_id']}  {action}  success={outcome['task_success']}")
    return outcome["task_success"] == record["success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="experiment", required=True)
    native = subparsers.add_parser("native-g1")
    native.add_argument("--sonic-dir", type=Path, required=True)
    native.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    succeeded = replay_native(args.output, args.sonic_dir)
    raise SystemExit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
