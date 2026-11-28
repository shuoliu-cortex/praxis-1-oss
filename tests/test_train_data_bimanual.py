"""Tests of the bimanual training windows (CPU, no weights, no network)."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

av = pytest.importorskip("av")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from praxis import bimanual  # noqa: E402
from praxis.robot_io import contiguous_chunk_geometry, quat_wxyz_to_matrix  # noqa: E402
from praxis.train import data  # noqa: E402

CONFIG = {
    "embodiment": "bimanual",
    "action_space": {"dim": 20},
    "chunking": {
        "n_chunks": 4,
        "action_chunk": 24,
        "grid_hz": 15.0,
        "window_frames": 93,
        "chunk_geometry": [[0, 21], [21, 24], [45, 24], [69, 24]],
    },
    "video": {
        "views": list(bimanual.VIEWS),
        "canvas": "tiles",
        "antialias": True,
    },
    "pose_frame": "rig",
}
# The size the eval client sends: 16:10, which the fit rule trims to 256x416.
CAM_H, CAM_W = 260, 416
VIEWS = (
    "observation.images.top",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
)
SPEC = {
    "views": VIEWS,
    "observed_pose": ["observation.pose16[0:7]", "observation.pose16[8:15]"],
    "observed_gripper": ["observation.pose16[7]", "observation.pose16[15]"],
    "commanded_pose": ["action.pose16[0:7]", "action.pose16[8:15]"],
    "commanded_gripper": ["action.pose16[7]", "action.pose16[15]"],
    "rotation": "quat_wxyz",
    "success": None,
    "val_every": 1000,
}
EPISODES = {1: (104, "put the plastic bottles in the bin"), 2: (110, "load the plates")}
GEOMETRY = contiguous_chunk_geometry(24, 4)


def _quat(angle: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(
        [np.cos(angle / 2)[:, None], np.sin(angle / 2)[:, None] * axis[None]], axis=1
    )


def _pose16(n: int, cmd: bool) -> np.ndarray:
    """Two arms that move apart; the command leads the state a little."""
    t = np.arange(n, dtype=np.float64) + (1.5 if cmd else 0.0)
    rows = []
    for side, sign in ((0, 1.0), (1, -1.0)):
        xyz = np.stack(
            [0.6 + 0.002 * t, sign * (0.1 + 0.001 * t), 0.4 + 0.05 * np.sin(t / 15)], 1
        )
        q = _quat(0.3 + 0.01 * t * sign, np.array([0.2, 1.0, 0.3 * sign]))
        grip = 0.95 * np.clip(np.sin(t / 30 + side) ** 2, 0, 1)
        rows.append(np.concatenate([xyz, q, grip[:, None]], 1))
    return np.concatenate(rows, 1).astype(np.float32)


def _camera(index: int, n: int, view: int) -> np.ndarray:
    img = np.zeros((n, CAM_H, CAM_W, 3), dtype=np.uint8)
    img[..., 0] = ((2 * np.arange(n) + 7 * view) % 256)[:, None, None]
    img[..., 1] = np.arange(CAM_W, dtype=np.uint8)[None, None, :] // 2
    img[..., 2] = index * 40
    return img


def _write_video(path: Path, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264rgb", rate=15, options={"qp": "0"})
        stream.width, stream.height, stream.pix_fmt = CAM_W, CAM_H, "rgb24"
        for img in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("yam")
    features = {k: {} for k in (*VIEWS, "timestamp")}
    features |= {k: {"shape": [16]} for k in ("observation.pose16", "action.pose16")}
    info = {
        "codebase_version": "v2.1",
        "fps": 15,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text(json.dumps(info))
    lines = []
    for index, (n, task) in EPISODES.items():
        lines.append(json.dumps({"episode_index": index, "tasks": [task], "length": n}))
        table = pa.table(
            {
                "observation.pose16": pa.array(
                    _pose16(n, False).tolist(), pa.list_(pa.float32(), 16)
                ),
                "action.pose16": pa.array(_pose16(n, True).tolist(), pa.list_(pa.float32(), 16)),
                "timestamp": np.arange(n) / 15.0,
            }
        )
        path = root / f"data/chunk-000/episode_{index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        for view, key in enumerate(VIEWS):
            _write_video(
                root / f"videos/chunk-000/{key}/episode_{index:06d}.mp4", _camera(index, n, view)
            )
    (root / "meta/episodes.jsonl").write_text("\n".join(lines) + "\n")
    return root


def _dataset(root: Path, **spec) -> data.DroidWindowDataset:
    return data.DroidWindowDataset(
        str(root), CONFIG, spec=data.DatasetSpec(**(SPEC | spec))
    )


def test_bimanual_window_geometry_and_canvas(root: Path) -> None:
    ds = _dataset(root)
    assert ds.episodes == [1, 2]
    w = ds.load_window(ds.load_episode(2), 10)
    assert w.prompt == "load the plates"
    assert w.frames.shape == (93, 3, 256, 3 * 416) and w.frames.dtype == torch.uint8
    assert w.actions_rel.shape == (93, 20) and w.actions_rel.dtype == np.float32
    assert w.proprio_abs.shape == (4, 20)
    views = {v: _camera(2, 110, i)[10:103] for i, v in enumerate(bimanual.VIEWS)}
    canvas = bimanual.canvas_clip(views)[0].permute(1, 0, 2, 3).to(torch.uint8)
    assert torch.equal(w.frames, canvas)


def test_bimanual_proprio_is_the_serve_proprio(root: Path) -> None:
    ds = _dataset(root)
    episode = ds.load_episode(1)
    w = ds.load_window(episode, 5)
    starts = [5 + off for off, _ in GEOMETRY]
    np.testing.assert_allclose(
        w.proprio_abs, bimanual.pose16_to_20d(episode.observed[starts]), atol=1e-6
    )


def test_bimanual_targets_are_the_inverse_of_the_serve_decode(root: Path) -> None:
    """``rel20_to_wire`` of each chunk, anchored at the observed pose of its
    start, gives back the commanded pose and gripper of each arm."""
    ds = _dataset(root)
    episode = ds.load_episode(2)
    w = ds.load_window(episode, 12)
    cmd = _pose16(110, True)
    for off, ln in GEOMETRY:
        sk = 12 + off
        wire = bimanual.rel20_to_wire(w.actions_rel[off : off + ln], episode.observed[sk])
        for t, row in enumerate(wire):
            for a, side in enumerate(bimanual.SIDES):
                want = cmd[sk + t, 8 * a : 8 * a + 8]
                pose = np.asarray(row[f"robot_command.{side}"]["pose"], dtype=np.float64)
                np.testing.assert_allclose(pose[:3], want[:3], atol=1e-6)
                np.testing.assert_allclose(
                    pose[3:].reshape(3, 3), quat_wxyz_to_matrix(want[3:7]), atol=1e-5
                )
                assert row[f"target_grip.{side}"] == pytest.approx(float(want[7]), abs=1e-6)


def test_single_arm_spec_does_not_fit_the_bimanual_checkpoint(root: Path) -> None:
    with pytest.raises(ValueError, match="2 arm"):
        data.DroidWindowDataset(str(root), CONFIG)


def test_bimanual_spec_needs_three_views() -> None:
    with pytest.raises(ValueError, match="3 video keys"):
        data.DatasetSpec(**(SPEC | {"views": VIEWS[:2]}))
    with pytest.raises(ValueError, match="one entry per arm"):
        data.DatasetSpec(**(SPEC | {"observed_gripper": ["observation.pose16[7]"]}))
