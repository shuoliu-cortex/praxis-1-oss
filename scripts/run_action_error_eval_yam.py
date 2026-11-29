"""Measure the oracle and the deployment action error of a bimanual (YAM) checkpoint.

Usage:
    python scripts/run_action_error_eval_yam.py --checkpoint checkpoints/praxis-1-yam \\
        --run-config configs/finetune_yam_lora.yaml --set data.source=data/my_tree \\
        --out outputs/action_error_yam/base

The bimanual counterpart of ``scripts/run_action_error_eval.py``. The windows
come from the ``val`` split of the run config's data (``data.source`` and
``data.spec``; episode ``i`` is a val episode when ``i % data.spec.val_every
== 0``), so a fine-tune with that config has not trained on them. Each
episode gives ``--windows-per-episode`` windows of 93 frames
(:func:`praxis.eval.offline_action_error.stratified_anchors`, one seeded
generator per episode), so two checkpoints run on the same windows with the
same sampler seeds.

The legs and the metrics are those of
:mod:`praxis.eval.offline_action_error` (``oracle``: the video is pinned to
the recorded video; ``deployment``: video and actions integrate from noise).
The 20-D rows ``[L: xyz rot6d grip | R: same]`` split into the two arms.
Each record holds ``L_<metric>_chunk<k>``, ``R_<metric>_chunk<k>`` and their
mean ``<metric>_chunk<k>``. The summary gives each of the three.

``gt_clip_frac`` is the fraction of the recorded action values on
``q99_normed_dims`` whose normalized value ``2 (a - q01) / (q99 - q01) - 1``
falls outside [-1, 1]: the share of training targets that the checkpoint's
normalization clips.

The sampler is the ``sampler`` section of ``--sampler-config`` (default
``configs/serve_yam.yaml``: the served recipe), or the eval sampler of the
original implementation with ``--sampler-config eval``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from praxis.checkpoint import model_variant
from praxis.eval import offline_action_error as ae
from praxis.model import PraxisPolicy, SamplerSettings
from praxis.text_encoder import TextEncoder
from praxis.train.data import DatasetSpec, DroidWindowDataset
from praxis.train.objective import encode_window
from praxis.train.run_config import load_run_config
from praxis.vae import Autoencoder

ARM_DIM = 10
ARMS = ("L", "R")


def arm_window_metrics(
    pred: list[np.ndarray], gt: list[np.ndarray]
) -> dict[str, float]:
    """Return the per-arm metrics and their mean for one window of 20-D rows."""
    out: dict[str, float] = {}
    per_arm = []
    for a, arm in enumerate(ARMS):
        sl = slice(a * ARM_DIM, (a + 1) * ARM_DIM)
        m = ae.window_metrics([p[:, sl] for p in pred], [g[:, sl] for g in gt])
        per_arm.append(m)
        out.update({f"{arm}_{k}": v for k, v in m.items()})
    for k in per_arm[0]:
        out[k] = float(np.nanmean([m[k] for m in per_arm]))
    return out


def clip_fraction(gt_rows: np.ndarray, config: dict) -> float:
    """Return the share of the recorded values on q99_normed_dims outside [-1, 1]."""
    norm = config["normalization"]
    dims = np.asarray(norm["q99_normed_dims"], dtype=np.int64)
    q01 = np.asarray(norm["action_q01"], dtype=np.float64)[dims]
    q99 = np.asarray(norm["action_q99"], dtype=np.float64)[dims]
    x = 2.0 * (gt_rows[:, dims] - q01) / (q99 - q01 + 1e-8) - 1.0
    return float((np.abs(x) > 1.0).mean())


def summarize(records: list[dict]) -> dict:
    """Return the summary of the arm mean and of each arm."""
    out = ae.summarize(records)
    for arm in ARMS:
        renamed = [
            {
                "leg": r["leg"],
                **{
                    k[len(arm) + 1 :]: v
                    for k, v in r.items()
                    if k.startswith(f"{arm}_")
                },
            }
            for r in records
        ]
        for k, v in ae.summarize(renamed).items():
            leg, name = k.split("/", 1)
            out[f"{leg}/{arm}_{name}"] = v
    return out


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run-config", default="configs/finetune_yam_lora.yaml")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        help="override of the run config, e.g. data.source=data/my_tree",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows-per-episode", type=int, default=3)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument(
        "--sampler-config",
        default="configs/serve_yam.yaml",
        help="YAML file with a sampler section, or 'eval' for the eval sampler",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run = load_run_config(args.run_config, args.set)
    model_cfg, data_cfg = run["model"], run["data"]
    settings = ae.EVAL_SAMPLER
    if args.sampler_config != "eval":
        cfg = yaml.safe_load(Path(args.sampler_config).read_text())
        settings = SamplerSettings.from_config(cfg["sampler"])

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new --out")
    policy = PraxisPolicy.from_pretrained(args.checkpoint, device=args.device)
    config = policy.config
    if config.get("embodiment") != "bimanual":
        raise SystemExit(f"{args.checkpoint} is not a bimanual checkpoint")
    vae = Autoencoder.from_pretrained(model_cfg["vae_weights"], device=args.device)
    text = TextEncoder(model_cfg["text_encoder"], device=args.device)
    data = DroidWindowDataset(
        data_cfg["source"],
        config,
        split="val",
        spec=DatasetSpec(**(data_cfg.get("spec") or {})),
        max_episodes=args.max_episodes,
    )
    episodes = list(data.episodes)
    n_windows = len(episodes) * args.windows_per_episode
    if n_windows > ae.SEED_STRIDE:
        raise SystemExit(f"{n_windows} windows; a run holds at most {ae.SEED_STRIDE}")
    uncond = None
    if settings.guided:
        uncond = text.encode([model_variant(config).blank_caption])[0]
    (out / "actions").mkdir(parents=True)
    print(f"{len(episodes)} val episodes, up to {n_windows} windows", flush=True)

    records: list[dict] = []
    starts: list[dict] = []
    clip_fracs: list[float] = []
    skipped: list[dict] = []
    index = 0
    for episode_index in episodes:
        try:
            episode = data.load_episode(int(episode_index))
        except ValueError as err:
            skipped.append({"episode": int(episode_index), "reason": str(err)})
            continue
        anchors = ae.stratified_anchors(
            episode.observed.shape[0],
            data.window_frames,
            data.fps,
            args.windows_per_episode,
            ae.episode_rng(args.seed, int(episode_index)),
        )
        for anchor in anchors:
            t0 = time.monotonic()
            window = data.load_window(episode, anchor)
            encoded = encode_window(window, vae, text, config, args.device)
            gt = ae.gt_chunks(window, config)
            gt_all = np.concatenate(gt)
            clip_fracs.append(clip_fraction(gt_all, config))
            recs = []
            for leg in ae.LEGS:
                tokens = ae.sample_leg(
                    policy,
                    encoded,
                    leg,
                    ae.window_seed(args.seed, index),
                    settings,
                    text_uncond=uncond,
                )
                pred = ae.decode_chunks(tokens, config)
                recs.append(
                    {
                        "window": index,
                        "leg": leg,
                        **arm_window_metrics(pred, gt),
                        "pred_rows": np.concatenate(pred),
                    }
                )
            np.savez_compressed(
                out / "actions" / f"w{index:03d}.npz",
                gt_rows=gt_all,
                **{f"pred_rows_{r['leg']}": r.pop("pred_rows") for r in recs},
            )
            meta = {
                "episode": int(episode_index),
                "anchor": anchor,
                "prompt": window.prompt,
            }
            for r in recs:
                r.update(meta)
                records.append(r)
            with (out / "windows.jsonl").open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            starts.append({"window": index, **meta})
            print(
                f"window {index:3d} episode {episode_index} frame {anchor}: "
                + " | ".join(
                    f"{r['leg']} "
                    + " ".join(
                        f"{r[f'endpoint_err_cm_chunk{k}']:.2f}" for k in range(4)
                    )
                    for r in recs
                )
                + f" cm ({time.monotonic() - t0:.0f} s)",
                flush=True,
            )
            index += 1
            del window, encoded

    summary = {
        "checkpoint": str(args.checkpoint),
        "data": str(data_cfg["source"]),
        "split": "val",
        "episodes": len(episodes),
        "skipped": skipped,
        "windows_per_episode": args.windows_per_episode,
        "windows": starts,
        "seed": args.seed,
        "gt_clip_frac": {
            "mean": float(np.mean(clip_fracs)) if clip_fracs else float("nan"),
            "windows_with_clip": int(sum(c > 0 for c in clip_fracs)),
            "n": len(clip_fracs),
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(policy.device)
            if policy.device.type == "cuda"
            else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "sampler": {"source": args.sampler_config, **dataclasses.asdict(settings)},
        "context": "teacher-forced: chunk k reads the k recorded chunks before it",
        "metrics": summarize(records),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    m = summary["metrics"]
    for leg in ae.LEGS:
        e = m[f"{leg}/endpoint_err_cm_chunks123_mean"]
        g = m[f"{leg}/gt_motion_cm_chunks123_mean"]
        line = (
            f"{leg}: endpoint error, chunks 1-3: {e['mean']:.2f} +- {e['sem']:.2f} cm"
        )
        line += f" (recorded motion {g['mean']:.2f} cm)"
        for arm in ARMS:
            a = m[f"{leg}/{arm}_endpoint_err_cm_chunks123_mean"]
            line += f" | {arm} {a['mean']:.2f}"
        gm = m[f"{leg}/grip_mae_chunks123_mean"]
        line += f" | grip MAE {gm['mean']:.3f}"
        print(line)
    print(f"gt clip fraction: {summary['gt_clip_frac']['mean']:.3%}")


if __name__ == "__main__":
    main()
