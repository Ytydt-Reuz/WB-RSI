"""Learn sweep preferences on development scenes and evaluate a frozen G1 policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from uuid import uuid4

os.environ.setdefault("MUJOCO_GL", "egl")

from g1_table4.bottle import ACTIONS, measured_bottle_center
from g1_table4.execution import NativeSession
from g1_table4.high_bottle import PITCHES, observe_high, raise_support
from g1_table4.scene import formal_layouts


FORMAL_SEED = 2026111601
DEVELOPMENT_SEED = 2026121301
REGIONS = ("central", "lateral")
ROOT = Path(__file__).resolve().parent
DEFAULT_POLICY = {region: list(ACTIONS) for region in REGIONS}


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def validate_policy(policy, high=False):
    keys = set(REGIONS) | ({"view_pitch_rad"} if high else set())
    if not isinstance(policy, dict) or set(policy) != keys:
        raise ValueError("Expected central and lateral action orders")
    if high and policy["view_pitch_rad"] not in PITCHES:
        raise ValueError(f"Choose a backward pitch magnitude from {PITCHES}")
    for region in REGIONS:
        order = policy[region]
        if (not isinstance(order, list) or len(order) != len(ACTIONS)
                or any(action not in order for action in ACTIONS)):
            raise ValueError("Each order must include every sweep exactly once")
    return policy


def layouts_for(seed, high):
    layouts = formal_layouts(seed)[10:]
    return [raise_support(layout) for layout in layouts] if high else layouts


def trial(layout, policy, sonic_dir, directory):
    """One continuous 30 s episode. A miss consumes its actual simulation time."""
    result_file = directory / "result.json"
    if result_file.exists():
        return load(result_file)
    directory.mkdir(parents=True, exist_ok=True)
    steps = []
    tried = set()
    views = []
    lock = None
    attempt = Path(mkdtemp(prefix="attempt_", dir=directory))
    with NativeSession(layout, attempt / "execution", limit_s=30., sonic_dir=sonic_dir) as session:
        session.initialize()
        if session.high_ap and (len(session.initial_blue) != 21 or any(session.initial_blue)):
            raise RuntimeError("High support must be hidden through the entire initial observation")
        while not session.episode.done and len(tried) < len(ACTIONS):
            if session.high_ap:
                if lock is None:
                    lock, record = observe_high(session, policy["view_pitch_rad"])
                    views.append(record)
                if lock is None or session.episode.done:
                    steps.append({"status": "no_lock_or_terminated"})
                    break
                center = lock.center_at(float(session.episode.data.time))
            else:
                _, observation = session.observation()
                target = observation["target_measurement"]
                if not target["visible"]:
                    steps.append({"status": "target_lost"})
                    break
                center = measured_bottle_center(target, observation["camera"])
            region = "central" if abs(center[1]) < 0.10 else "lateral"
            action = next(name for name in policy[region] if name not in tried)
            tried.add(action)
            step = {"region": region, "estimated_xyz_m": center.round(4).tolist(), "action": action}
            if lock is not None:
                step.update(view_index=len(views)-1, start_s=views[-1]["ready_s"])
            steps.append(step)
            try:
                plan = session.compile_bottle(action, lock=lock)
            except ValueError as exc:
                step.update(status="rejected", reason=str(exc))
                continue
            feedback = session.execute_compiled(plan)
            lock = None  # Any physical sweep invalidates the previous target estimate.
            step.update(status="success" if feedback["terminal_success"] else "miss",
                        end_s=round(feedback["time_end_s"], 4))
        outcome = session.episode.result()
    row = {"layout_id": layout["layout_id"], "attempt": attempt.name, "success": outcome["task_success"],
           "fall": outcome["fall"], "invalid": outcome["invalid"],
           "physics_s": round(outcome["sim_time_s"], 4), "terminal": outcome["terminal"],
           "steps": steps}
    if session.high_ap:
        row.update(initial_blue_pixels=session.initial_blue, views=views,
                   support_height_m=layout["support_height"])
        row["success"] = bool(row["success"] and any(s["status"] == "success" for s in steps))
    save(result_file, row)
    return row


def batch(pool, folder, layouts, policies, sonic_dir):
    folder.mkdir(exist_ok=True)
    jobs = [pool.submit(trial, layout, policy, sonic_dir, folder / layout["layout_id"])
            for layout, policy in zip(layouts, policies, strict=True)]
    rows = []
    for job in jobs:
        row = job.result()
        print(folder.name, row["layout_id"], row["success"],
              [s.get("action", s["status"]) for s in row["steps"]], flush=True)
        rows.append(row)
    save(folder / "episodes.json", rows)
    return rows


def local_update(episodes):
    """Rank sweeps by smoothed empirical success, pooling sparse observations."""
    steps = [step for row in episodes for step in row["steps"] if "action" in step]
    policy = {}
    for region in REGIONS:
        rates = {}
        for action in ACTIONS:
            all_attempts = [step for step in steps if step["action"] == action]
            nearby = [step for step in all_attempts if step["region"] == region]
            prior = (1 + sum(s["status"] == "success" for s in all_attempts)) / (2 + len(all_attempts))
            rates[action] = (2 * prior + sum(s["status"] == "success" for s in nearby)) / (2 + len(nearby))
        policy[region] = sorted(ACTIONS, key=rates.get, reverse=True)
    return policy


def deepseek_update(client, folder, previous, rows, high=False):
    # Only the measured RGB-D summaries and completed development outcomes leave the host.
    examples = [{key: row[key] for key in ("steps", "success", "fall", "invalid", "physics_s")}
                for row in rows]
    prompt = """Improve a MuJoCo G1 policy for knocking a blue bottle off its support by hand.
Each attempt replans from current RGB-D. Central means absolute lateral position under 0.10 m.
Prioritize verified success, then fewer motions. Rejected means infeasible IK or collision.
A miss consumed time in the same scene. A different sweep may recover.
Carry forward verified experience and revise the priority order for each region.
Return JSON with a short string lesson and a policy object. Both central and lateral must
be permutations of sweep_forward, sweep_side, sweep_high, best first. Example format
{"lesson":"...","policy":{"central":["sweep_forward","sweep_side","sweep_high"],
"lateral":["sweep_side","sweep_high","sweep_forward"]}}"""
    if high:
        prompt += """
High support setting. Initially the bottle is outside the field of view. First the robot
must lean backwards and lock on three consecutive RGB-D frames. The robot samples through the lean and
extends the same bend up to 0.49 rad if needed. A missed sweep requires a new lock. The robot returns upright
using the locked position to strike. Include view_pitch_rad in the policy alongside
central and lateral. Choose exactly one numeric magnitude from [0.38, 0.44, 0.49].
Select a reliable initial view and sweep order from the evidence. Prefer reliable
first attempts and use pooled evidence for sparsely observed regions."""
        for example, row in zip(examples, rows, strict=True):
            example["views"] = [{k: v[k] for k in ("view_pitch_rad", "locked", "peak_command_rad") if k in v} for v in row["views"]]
    context = {"previous": previous, "development": examples, "empirical_order": local_update(rows)}
    payload = {"model": client.model, "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(context, allow_nan=False)}],
        "response_format": {"type": "json_object"}, "thinking": {"type": "disabled"},
        "max_tokens": 1024, "stream": False}
    call_dir = folder / f"deepseek_{uuid4().hex}"
    message, usage = client.request(payload, call_dir)
    value = json.loads(message["content"])
    if not isinstance(value, dict) or not isinstance(value.get("lesson"), str):
        raise ValueError("DeepSeek must provide a lesson")
    return {"policy": validate_policy(value.get("policy"), high), "lesson": value["lesson"][:1000],
            "usage": usage, "request": call_dir.name}


def make_client(model, base_url):
    sys.path.insert(1, str(ROOT.parent / "G1-box-transfer"))
    from g1_deepseek_rsi.client import DeepSeekClient
    return DeepSeekClient(base_url=base_url, model=model)


def run(args):
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    high = args.setting == "high_ap"
    initial = load(args.policy) if args.policy else dict(DEFAULT_POLICY)
    if high and not args.policy:
        initial["view_pitch_rad"] = max(PITCHES)
    eval_seed = args.eval_seed
    protocol = {"formal_seed": eval_seed, "development_seed": DEVELOPMENT_SEED,
                "backend": args.backend, "rounds": args.rounds, "initial": validate_policy(initial, high)}
    if high:
        protocol.update(setting=args.setting, ap_version=2)
    if args.rounds and args.policy:
        protocol["warm_start"] = True
    if args.backend == "deepseek":
        protocol["model"] = args.model
    manifest = root / "protocol.json"
    if manifest.exists() and load(manifest) != protocol:
        raise ValueError("Run settings changed. Use a fresh output directory.")
    if not manifest.exists():
        save(manifest, protocol)
    client = None
    memory = {"policy": initial}
    history = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for number in range(args.rounds):
            folder = root / f"development_{number + 1:02d}"
            update = folder / "update.json"
            if args.backend == "deepseek" and client is None and not update.exists():
                client = make_client(args.model, args.base_url)
            layouts = layouts_for(DEVELOPMENT_SEED + number, high)
            for layout in layouts:
                layout["split"] = "development"
            policies = [memory["policy"]] * len(layouts)
            if number == 0 and not args.policy:
                # Balance initial exploration across the three safe motion primitives.
                policies = []
                for index in range(len(layouts)):
                    offset = index % len(ACTIONS)
                    order = list(ACTIONS[offset:] + ACTIONS[:offset])
                    policies.append({region: order for region in REGIONS})
                    if high:
                        policies[-1]["view_pitch_rad"] = PITCHES[(index // len(ACTIONS)) % len(PITCHES)]
            rows = batch(pool, folder, layouts, policies, args.sonic_dir)
            history.extend(rows)
            if update.exists():
                memory = load(update)
            else:
                if args.backend == "deepseek":
                    memory = deepseek_update(client, folder, memory, history, high)
                else:
                    memory = {"policy": local_update(history)}
                    if high:
                        memory["policy"]["view_pitch_rad"] = max(PITCHES)
                save(update, memory)
            validate_policy(memory["policy"], high)
        policy = memory["policy"]
        frozen = root / "policy.json"
        if frozen.exists() and load(frozen) != policy:
            raise ValueError("The saved policy has changed. Use a fresh output directory.")
        if not frozen.exists():
            save(frozen, policy)
        layouts = layouts_for(eval_seed, high)
        rows = batch(pool, root / "evaluation", layouts, [policy] * len(layouts), args.sonic_dir)
    successes = sum(row["success"] for row in rows)
    summary = {"backend": args.backend, "development_rounds": args.rounds,
               "policy_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
               "seed": eval_seed, "episodes": len(rows), "successes": successes,
               "falls": sum(row["fall"] for row in rows), "invalid": sum(row["invalid"] for row in rows),
               "mean_physics_s": sum(row["physics_s"] for row in rows) / len(rows)}
    if high:
        summary.update(setting=args.setting, initially_hidden=sum(not any(r["initial_blue_pixels"]) for r in rows),
                       locked=sum(any(v["locked"] for v in r["views"]) for r in rows))
    save(root / "summary.json", summary)
    print(json.dumps(summary))
    return successes >= 9


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--setting", choices=["standard", "high_ap"], default="standard")
    parser.add_argument("--eval-seed", type=int, default=FORMAL_SEED,
                        help="Optional new layout seed for frozen evaluation only")
    parser.add_argument("--sonic-dir", type=Path, default=ROOT / "assets/sonic_table4")
    parser.add_argument("--backend", choices=["deepseek", "local", "frozen"], default="deepseek")
    parser.add_argument("--model", default=os.getenv("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--base-url", default=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--policy", type=Path, help="Initial priority orders, or frozen policy to evaluate")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.eval_seed != FORMAL_SEED and args.backend != "frozen":
        parser.error("Use a frozen policy for additional evaluation seeds")
    if args.backend == "frozen":
        if not args.policy:
            parser.error("--backend frozen requires --policy")
        args.rounds = 0
    elif args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    raise SystemExit(0 if run(args) else 1)
