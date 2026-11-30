# LoRA of praxis-1-yam on the ABC sim "put bottles" task

This file reports one fine-tune run: `praxis-1-yam` with LoRA adapters on the
action expert and on the backbone attention, on 8 H100 GPUs with FSDP. The
config is `configs/finetune_yam_put_bottles_lora.yaml`.

Result in one line: 3,000 steps in 5 h 10 min, 36.0 GiB peak per GPU, no
non-finite loss; the action loss fell from about 0.044 at step 1 to 0.019
(mean of steps 2,501 to 3,000). In the ABC sim, the save of step 3,000
succeeds in 12 of 20 episodes and puts 64 of 81 bottles in the bin. Zero-shot
`praxis-1-yam` and a LoRA on the action expert only both put no bottle in
the bin; this run adds the backbone adapters and trains 3,000 steps
instead of 1,200 (see "Closed-loop evaluation").

## Start and data

| Item | Value |
|---|---|
| Start checkpoint | `runwayml/praxis-1-yam` (bimanual YAM, 27.2B parameters), `SHA256SUMS` checked |
| Code | this repository, branch `bimanual-finetune`, commit `9c72d84` |
| Data | `Shuoliu-Cortex/praxis-sim-put-bottles`, a local copy in `data/praxis-sim-put-bottles` (19 GB) |
| Format | LeRobot v2.1, 15 fps, 5,588 episodes, 2,520,364 frames, one task: `put the plastic bottles in the bin` |
| Views | `observation.images.{top,wrist_left,wrist_right}`, 416x260 H.264 |
| Poses | `observation.pose16` and `action.pose16`: per arm `[xyz, quat_wxyz, grip]`, left then right, the grasp-site pose in the rig frame |
| Split | `val_every: 50`: 5,476 episodes in the train pool, about 685 per rank |

The data module reads the spec of `configs/finetune_yam_lora.yaml` unchanged:
three views, one pose and one gripper column per arm, `rotation: quat_wxyz`,
`gripper_range: [0.0, 1.0]`, no success column.

## Window

One training window is 93 frames (6.2 s) at 15 Hz in 4 chunks of 21, 24, 24
and 24 frames. The VAE gives 6 latents per chunk. The canvas has three tiles
(top, left wrist, right wrist), about 256x1248. The actions are 20-D per row
(per arm: xyz, rot6d, grip), relative to the observed pose at the start of
the chunk; the gripper is absolute. The proprio is the observed pose at the
start of each chunk. The chunk-causal layout trains the context depths 0 to 3
in one window. `praxis/train/data.py` and `praxis/train/README.md` give the
full recipe.

## Recipe

| Item | Value |
|---|---|
| LoRA | rank 16, alpha 32 (scale 2), dropout 0 |
| Targets | `[expert, backbone_attention]`: `to_q`, `to_kv`, `to_out`, `mlp_in`, `mlp_out` of the 16 action-expert blocks (80 layers), and `mha.out_proj` of the 14 encoder and 6 decoder blocks (20 layers) |
| Trainable weights | 7.5 M (100 layers). All other weights are frozen: Q/K/V, the MoE experts and routers, the heads, the normalization, the VAE, the text encoder |
| GPUs | 8x H100 80 GB, FSDP2 (one unit per block), activation checkpointing |
| Batch | 16 windows per step (8 GPUs x `grad_accum` 2) |
| Steps | 3,000 (48,000 windows, about 9 per train episode) |
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0, gradient clip 1.0 |
| Learning rate | 50 warmup steps to 1e-4, cosine to 1e-5 |
| Objective | the defaults of the YAM LoRA config: video and action flow-matching losses (weight 1.0 each), `moe_seq_balance_coef` 1e-4, `moe_balance_speed` 0 (frozen routers), text and proprio dropout 0.1 |
| Saves | every 500 steps; one save holds `model/` (merged, 51 GB) and `trainable.safetensors` (15 MB) |

Command:

```bash
WANDB_PROJECT=praxis-yam-lora torchrun --nproc_per_node 8 scripts/finetune.py \
  --config configs/finetune_yam_put_bottles_lora.yaml
```

Only `nn.Linear` modules take adapters (`praxis/train/lora.py`). In the
backbone the Q/K/V projections (`QKVProjection`), the routed experts and the
shared expert hold raw parameters, so `backbone_attention` is the deepest
backbone target without a code change. The backward pass still runs through
the whole backbone.

## Checks before the run

- `pytest tests/test_train_*.py` on the CPU: 94 passed.
- Speed: 30 steps on real data (`--set train.steps=30 --set train.save=false`):
  6.3 s per step (1.3 s of it data), 34.5 GiB peak per GPU.
- Overfit check, 8 GPUs, 300 steps:

  ```bash
  torchrun --nproc_per_node 8 scripts/finetune.py --config configs/finetune_yam_put_bottles_lora.yaml \
    --set data.overfit_windows=8 --set objective.fixed_draws=true \
    --set objective.text_dropout=0.0 --set objective.proprio_dropout=0.0 \
    --set train.steps=300 --set train.grad_accum=1 --set train.lr_schedule=flat \
    --set train.warmup_steps=10 --set train.save=false
  ```

  | Value | Start | End | End / start |
  |---|---|---|---|
  | Loss (step 1, mean of the last 10 steps) | 0.2795 | 0.0740 | 26.5 % |
  | Action loss (mean of the first 5, of the last 20 steps) | 0.0514 | 0.000155 | 0.3 % |
  | Video loss (mean of the first 5, of the last 20 steps) | 0.228 | 0.074 | 32 % |

  2.3 s per step, 34.1 GiB per GPU, all losses and gradient norms finite.
  The mean loss of each block of 50 steps was lower than the block before
  it (0.207, 0.124, 0.097, 0.086, 0.080, 0.076).

  The check fails the 5 % rule of `praxis/train/README.md`. The action loss
  goes to 0.3 %, so the columns, the rotation format, the gripper range and
  the normalization are right. The video loss stays high because only the
  attention output projections of the backbone train: the frozen backbone
  cannot learn 8 windows by heart. The 5 % rule was made for a full
  fine-tune. We started the run with this result.

## Run

| Value | Result |
|---|---|
| Wall time | 5 h 10 min (2026-11-29 22:30 to 2026-11-30 03:39 UTC), 6 saves included |
| Time per step | about 5.8 s (1.33 s data), about 21.7k tokens/s; 6.2 s per step on average with the saves |
| Peak memory per GPU | 36.0 GiB |
| Faults | no non-finite loss, `action_dropped` 0 in every step, no OOM |

Mean of each block of 500 steps (`metrics.jsonl`):

| Steps | Loss | Action loss | Video loss |
|---|---|---|---|
| 1-500 | 0.1736 | 0.0249 | 0.1486 |
| 501-1000 | 0.1543 | 0.0209 | 0.1333 |
| 1001-1500 | 0.1514 | 0.0201 | 0.1312 |
| 1501-2000 | 0.1491 | 0.0197 | 0.1292 |
| 2001-2500 | 0.1479 | 0.0193 | 0.1285 |
| 2501-3000 | 0.1468 | 0.0189 | 0.1277 |

The loss falls fastest in the first 1,000 steps and still falls in each
later block. The loss of one step moves a lot from step to step (for
example an action loss of 0.014 at step 400 and 0.035 at step 987); read
the block means.

## Closed-loop evaluation

The YAM sim of this repository (`scripts/run_sim_yam.py`) has no bottle
task, so the evaluation runs in the ABC sim (`abc_sim`, task
`put_plastic_bottles_in_bin`), with the praxis client of the ABC repository
(`abc_minimal/praxis_policy.py`, `eval_policy.py --config
configs/eval_praxis.yaml`) against `praxis.serve` on the save of step 3,000.

| Item | Value |
|---|---|
| Server | `praxis.serve`, commit `9c72d84`, `outputs/yam_put_bottles_lora/step-003000/model`; `schedule=chunked`, `exec_horizon` 24, `num_steps` 2, `cfg_scale` 1.0, `max_context_chunks` 1 |
| Episodes | 20 scenes, ABC scene seed 20260511, 2 to 6 bottles per scene; episode `i` samples with `sample_seed` `i` |
| Horizon | 1,770 rows at 15 Hz (118 s), each row 2 sim steps at 30 Hz (3,540 steps) |
| Start pose | the ABC start pose (`init_q` of `configs/eval_praxis.yaml`) |
| Views | top, left wrist, right wrist, rendered by the ABC sim (mjwarp) at 416x260, JPEG 90 |
| Client | grasp-site FK of the sim joints into the rig frame (the frame of the training data), IK of each returned row; the client plays whole chunks |
| Prompt | `put the plastic bottles in the bin` (the prompt of the training data) |
| Success | every bottle of the scene in the bin |

| Policy | LoRA targets | Steps | Episodes | Success | Bottles in the bin |
|---|---|---|---|---|---|
| `praxis-1-yam`, zero-shot | none | 0 | 20 | 0 | 0 / 81 |
| LoRA, action expert only | `[expert]`, rank 16 | 1,200 | 4 (stopped) | 0 | 0 / 18 |
| **LoRA, action expert and backbone (this run)** | `[expert, backbone_attention]`, rank 16 | 3,000 | 20 | **12 (60 %)** | **64 / 81 (79 %)**, mean progress 0.82 |

Zero-shot, the arms wander over the table, the grippers stay half closed
(commands of 0.3 to 0.7), and one arm goes 6 cm below the table top and
drags the bin. The expert-only LoRA (`configs/finetune_yam_lora.yaml`, the
same data) moves the arms to the bottles but grasps none; we stopped it
after 4 episodes (scenes 0 to 3 of this run). The difference between the
two LoRAs is the backbone adapters (and 3,000 against 1,200 steps): with a
frozen backbone, the action expert does not get what it needs from the sim
views.

The zero-shot run covers the same 20 scenes as this run (it ran in two
blocks of 10 after a dropped connection; the bottle counts match scene by
scene, 81 in all).

Per episode (step 3,000):

| Episode | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bottles | 5/5 | 5/5 | 3/4 | 4/4 | 3/3 | 2/3 | 3/3 | 2/2 | 3/6 | 2/2 |
| Sim steps | 1,990 | 3,260 | 3,540 | 1,868 | 1,441 | 3,540 | 678 | 393 | 3,540 | 1,404 |

| Episode | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|
| Bottles | 1/6 | 3/5 | 3/5 | 3/3 | 6/6 | 3/3 | 1/3 | 4/5 | 2/2 | 6/6 |
| Sim steps | 3,540 | 3,540 | 3,540 | 888 | 2,038 | 1,138 | 3,540 | 3,540 | 472 | 2,373 |

Every failure runs out of time with bottles in the bin; 6 of the 8 miss one
or two bottles. Scenes with 5 or 6 bottles also succeed (episodes 0, 1, 14,
19). The command rows stay in the training range: the first row of a chunk
is 2 to 5 mm from the observed pose, the lowest target is 0.36 m (the table
is at 0.311 m), and the IK error is about 0.1 mm.

## Open points

- Only the save of step 3,000 has a closed-loop result. The saves 1,000 and
  2,000 and a longer run tell whether more steps help; the loss still falls
  at step 3,000.
- It is not checked whether the 20 evaluation scenes are in the training
  data. The training episodes come from the same task generator of the ABC
  sim.
- About 8 % of the y and z targets of the sim data fall outside the
  `action_q01`/`action_q99` of the checkpoint and are clipped to [-1, 1]:
  within one chunk the sim arms move up to 0.6 m in y, the real data about
  0.2 m. The heads and the normalization stay those of the checkpoint, so
  the model cannot command the largest moves. New norm stats and heads for
  the bimanual rig (`scripts/compute_norm_stats.py` and
  `scripts/init_heads.py` are single-arm) may speed up the episodes that
  run out of time.
- No validation loss. There is no script for it yet.
- The backbone adapters are shallow (20 layers, about 2 M weights). The next
  step for a larger gain is adapters on the Q/K/V projections (a change in
  `praxis/train/lora.py`), then a full fine-tune.
