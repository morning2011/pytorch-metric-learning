"""Regression tests for the CrossBatchMemory distributed queue semantics.

Covers the properties required for multi-GPU (multi-process) training:

* every rank's ring queue is element-wise identical to the single-process
  reference queue fed in canonical rank-major global order, including
  uneven and zero-sized rank batches and enqueue masks;
* a step with no rows to enqueue leaves cursor, fill flag and memory
  untouched;
* a checkpoint/restore of the queue (via ``state_dict``) reproduces the
  uninterrupted losses to within 1e-12 in float64;
* the queue storage keeps the fixed ``memory_size`` capacity.

The distributed checks use gloo on CPU so they run without GPUs.
"""

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import ContrastiveLoss, CrossBatchMemory
from pytorch_metric_learning.utils import distributed as pd

D = 3
MEMORY_SIZE = 13
STEPS = 7
CUT = 3
TOL = 1e-12


def make_inner_loss():
    return ContrastiveLoss(
        pos_margin=0.1,
        neg_margin=1.2,
        distance=LpDistance(normalize_embeddings=False),
    )


def make_cbm(memory_size=MEMORY_SIZE):
    return CrossBatchMemory(
        make_inner_loss(), embedding_size=D, memory_size=memory_size
    ).double()


def build_sequence():
    """Canonical global sequence (3-rank split) for single-process checks."""
    return _build_sequence(
        [
            [4, 4, 4],  # equal ranks
            [3, 4, 5],  # uneven
            [4, 0, 8],  # one rank has an empty local batch
            [2, 2, 2],  # crosses the ring boundary
            [0, 0, 0],  # every rank has an empty batch
            [3, 3, 3],  # random enqueue mask
            [2, 3, 4],  # uneven tail
        ],
        seed=353353,
    )


def build_distributed_sequence(world_size):
    """Same coverage as build_sequence but with exactly ``world_size`` splits."""
    if world_size == 2:
        patterns = [
            [4, 4],
            [3, 5],
            [0, 8],  # one rank has an empty local batch
            [3, 3],
            [0, 0],  # every rank has an empty batch
            [3, 3],
            [2, 4],
        ]
    else:
        patterns = [
            [4, 4, 4],
            [3, 4, 5],
            [4, 0, 8],
            [2, 2, 2],
            [0, 0, 0],
            [3, 3, 3],
            [2, 3, 4],
        ]
    return _build_sequence(patterns, seed=353353 + world_size)


def _build_sequence(size_patterns, seed):
    generator = torch.Generator().manual_seed(seed)
    sequence = []
    for step, sizes in enumerate(size_patterns):
        total = sum(sizes)
        if total > 0:
            embeddings = torch.randn(total, D, generator=generator, dtype=torch.float64)
            labels = (torch.arange(total) % 3).long()
        else:
            embeddings = torch.empty(0, D, dtype=torch.float64)
            labels = torch.empty(0, dtype=torch.long)
        if step == 2:
            # Nothing is enqueued on this step (all-False mask).
            mask = torch.zeros(total, dtype=torch.bool)
        elif step == 4:
            mask = torch.zeros(0, dtype=torch.bool)
        elif step == 5:
            mask_generator = torch.Generator().manual_seed(5000 + step)
            mask = (torch.rand(total, generator=mask_generator) > 0.5).bool()
        else:
            mask = None
        sequence.append(
            {"x": embeddings, "labels": labels, "mask": mask, "sizes": sizes}
        )
    return sequence


def slice_local(step, rank):
    sizes = step["sizes"]
    start = sum(sizes[:rank])
    size = sizes[rank]
    embeddings = step["x"][start : start + size]
    labels = step["labels"][start : start + size]
    mask = step["mask"]
    if mask is not None:
        mask = mask[start : start + size]
    return embeddings, labels, mask


def queue_state(cbm):
    return (
        cbm.embedding_memory.detach().clone(),
        cbm.label_memory.detach().clone(),
        int(cbm.queue_idx),
        bool(cbm.has_been_filled),
    )


def queues_equal(actual, expected):
    return (
        torch.equal(actual[0], expected[0])
        and torch.equal(actual[1], expected[1])
        and actual[2] == expected[2]
        and actual[3] == expected[3]
    )


def uninterrupted_losses(sequence):
    reference = make_cbm()
    losses = []
    for step in sequence:
        losses.append(
            float(
                reference(step["x"], step["labels"], enqueue_mask=step["mask"]).detach()
            )
        )
    return reference, losses


def head_worker(rank, world_size, address, sequence, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    rows = []
    try:
        oracle = make_cbm()
        memory = make_cbm()
        wrapper = pd.DistributedLossWrapper(memory)
        for step_index in range(CUT):
            step = sequence[step_index]
            expected_loss = oracle(step["x"], step["labels"], enqueue_mask=step["mask"])
            local_emb, local_labels, local_mask = slice_local(step, rank)
            actual_loss = wrapper(local_emb, local_labels, enqueue_mask=local_mask)
            expected_queue = queue_state(oracle)
            actual_queue = queue_state(memory)
            rows.append(
                {
                    "rank": rank,
                    "step": step_index,
                    "loss_error": abs(
                        float(actual_loss.detach()) - float(expected_loss.detach())
                    ),
                    "queue_equal": queues_equal(actual_queue, expected_queue),
                    "capacity_ok": tuple(memory.embedding_memory.shape)
                    == (MEMORY_SIZE, D),
                }
            )
        torch.save(memory.state_dict(), Path(out_dir) / f"state_rank{rank}.pt")
        (Path(out_dir) / f"head_rank{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


def tail_worker(rank, world_size, address, sequence, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=address,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    rows = []
    try:
        memory = make_cbm()
        state_dict = torch.load(
            Path(out_dir) / f"state_rank{rank}.pt", weights_only=False
        )
        memory.load_state_dict(state_dict)
        wrapper = pd.DistributedLossWrapper(memory)
        for step_index in range(CUT, STEPS):
            step = sequence[step_index]
            local_emb, local_labels, local_mask = slice_local(step, rank)
            loss = wrapper(local_emb, local_labels, enqueue_mask=local_mask)
            rows.append(
                {
                    "rank": rank,
                    "step": step_index,
                    "loss": float(loss.detach()),
                    "queue": queue_state(memory),
                }
            )
        torch.save(queue_state(memory), Path(out_dir) / f"tail_queue_rank{rank}.pt")
        # Queues contain tensors; strip them for the JSON sidecar.
        json_rows = [{k: v for k, v in row.items() if k != "queue"} for row in rows]
        (Path(out_dir) / f"tail_rank{rank}.json").write_text(json.dumps(json_rows))
    finally:
        dist.destroy_process_group()


class TestCrossBatchMemoryQueueSemantics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(353)
        torch.set_num_threads(1)
        self.sequence = build_sequence()

    def test_empty_enqueue_keeps_queue_unchanged(self):
        memory = make_cbm(memory_size=8)
        # Populate real history first.
        memory(
            torch.randn(4, D, dtype=torch.float64),
            torch.arange(4, dtype=torch.long) % 2,
        )
        before = queue_state(memory)
        anchors = torch.randn(6, D, dtype=torch.float64)
        labels = torch.arange(6, dtype=torch.long) % 3
        loss = memory(anchors, labels, enqueue_mask=torch.zeros(6, dtype=torch.bool))
        after = queue_state(memory)
        self.assertTrue(queues_equal(before, after))
        self.assertFalse(memory.has_been_filled)
        # The loss must match a fresh memory restored to the pre-step state.
        oracle = make_cbm(memory_size=8)
        oracle.embedding_memory.copy_(before[0])
        oracle.label_memory.copy_(before[1])
        oracle.queue_idx = before[2]
        oracle.has_been_filled = before[3]
        expected = oracle(
            anchors, labels, enqueue_mask=torch.zeros(6, dtype=torch.bool)
        )
        self.assertLess(abs(float(loss.detach()) - float(expected.detach())), TOL)

        # A direct zero-sized enqueue call is also a pure no-op.
        memory.add_to_memory(torch.randn(3, D, dtype=torch.float64), torch.arange(3), 3)
        before_zero = queue_state(memory)
        memory.add_to_memory(
            torch.empty(0, D, dtype=torch.float64), torch.empty(0, dtype=torch.long), 0
        )
        self.assertTrue(queues_equal(before_zero, queue_state(memory)))

    def test_queue_capacity_is_fixed(self):
        memory = make_cbm(memory_size=MEMORY_SIZE)
        for _ in range(20):
            memory(
                torch.randn(MEMORY_SIZE, D, dtype=torch.float64),
                torch.randint(0, 4, (MEMORY_SIZE,)),
            )
        # Oversized enqueue blocks must not grow the storage.
        memory.add_to_memory(
            torch.randn(20, D, dtype=torch.float64), torch.randint(0, 4, (20,)), 20
        )
        self.assertEqual(tuple(memory.embedding_memory.shape), (MEMORY_SIZE, D))
        self.assertEqual(tuple(memory.label_memory.shape), (MEMORY_SIZE,))
        self.assertEqual(memory.embedding_memory.numel(), MEMORY_SIZE * D)
        self.assertEqual(memory.label_memory.numel(), MEMORY_SIZE)

    def test_state_dict_resume_matches_uninterrupted(self):
        reference, reference_losses = uninterrupted_losses(self.sequence)
        head = make_cbm()
        for step_index in range(CUT):
            step = self.sequence[step_index]
            head(step["x"], step["labels"], enqueue_mask=step["mask"])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "queue.pt"
            torch.save(head.state_dict(), checkpoint)
            resumed = make_cbm()
            missing, unexpected = resumed.load_state_dict(
                torch.load(checkpoint, weights_only=False), strict=False
            )
            self.assertEqual(missing, [])
            self.assertEqual(unexpected, [])
            max_error = 0.0
            for step_index in range(CUT, STEPS):
                step = self.sequence[step_index]
                loss = resumed(step["x"], step["labels"], enqueue_mask=step["mask"])
                max_error = max(
                    max_error,
                    abs(float(loss.detach()) - reference_losses[step_index]),
                )
            self.assertLessEqual(max_error, TOL)
            self.assertTrue(queues_equal(queue_state(resumed), queue_state(reference)))

    def test_distributed_queues_and_restart_resume(self):
        for world_size in (2, 3):
            sequence = build_distributed_sequence(world_size)
            reference, reference_losses = uninterrupted_losses(sequence)
            reference_queue = queue_state(reference)
            with tempfile.TemporaryDirectory() as directory:
                head_address = (Path(directory) / "head").as_uri()
                mp.spawn(
                    head_worker,
                    args=(world_size, head_address, sequence, directory),
                    nprocs=world_size,
                    join=True,
                )
                head_failures = []
                head_max_error = 0.0
                for rank in range(world_size):
                    rows = json.loads(
                        (Path(directory) / f"head_rank{rank}.json").read_text()
                    )
                    for row in rows:
                        head_max_error = max(head_max_error, row["loss_error"])
                        if not row["queue_equal"] or not row["capacity_ok"]:
                            head_failures.append(row)
                self.assertEqual(head_failures, [], head_failures)
                self.assertLessEqual(head_max_error, TOL)

                # Simulate an interruption: brand-new processes load the saved
                # per-rank queue checkpoints and continue the tail.
                tail_address = (Path(directory) / "tail").as_uri()
                mp.spawn(
                    tail_worker,
                    args=(world_size, tail_address, sequence, directory),
                    nprocs=world_size,
                    join=True,
                )
                tail_max_error = 0.0
                for rank in range(world_size):
                    rows = json.loads(
                        (Path(directory) / f"tail_rank{rank}.json").read_text()
                    )
                    for row in rows:
                        tail_max_error = max(
                            tail_max_error,
                            abs(row["loss"] - reference_losses[row["step"]]),
                        )
                    restored_queue = torch.load(
                        Path(directory) / f"tail_queue_rank{rank}.pt",
                        weights_only=False,
                    )
                    self.assertTrue(
                        queues_equal(
                            (
                                restored_queue[0],
                                restored_queue[1],
                                restored_queue[2],
                                restored_queue[3],
                            ),
                            reference_queue,
                        ),
                        f"rank {rank} queue diverged after resume "
                        f"(world={world_size})",
                    )
                self.assertLessEqual(
                    tail_max_error,
                    TOL,
                    f"resumed losses diverged by {tail_max_error}",
                )


if __name__ == "__main__":
    unittest.main()
