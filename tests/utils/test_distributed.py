import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import (
    ContrastiveLoss,
    CrossBatchMemory,
    NormalizedSoftmaxLoss,
)
from pytorch_metric_learning.miners import PairMarginMiner
from pytorch_metric_learning.utils import distributed
from pytorch_metric_learning.utils.distributed import (
    DistributedLossWrapper,
    DistributedMinerWrapper,
)

from .. import TEST_DEVICE, TEST_DTYPES

# Single-process reference tolerance for double precision values and gradients.
VALUE_TOL = 1e-10
# Maximum absolute difference in trainable parameters after five SGD steps.
PARAM_TOL = 1e-8


def tolerances(dtype):
    """
    The reference tolerances assume double precision. When float64 is not
    being tested, relax them to what float32 arithmetic can represent.
    """
    if dtype == torch.float64:
        return VALUE_TOL, PARAM_TOL
    return 1e-5, 1e-4


def precision_dtype():
    """
    The reference checks need double precision so that the tolerances are
    meaningful; fall back to float32 only if float64 is not being tested.
    """
    if torch.float64 in TEST_DTYPES:
        return torch.float64
    return torch.float32


def make_pair_loss():
    return ContrastiveLoss(
        pos_margin=0.1,
        neg_margin=1.2,
        distance=LpDistance(normalize_embeddings=False),
    )


def make_miner():
    return PairMarginMiner(
        pos_margin=0.2,
        neg_margin=0.9,
        distance=LpDistance(normalize_embeddings=False),
    )


def make_inputs(device, dtype):
    embeddings = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.8, 0.5], [0.7, 0.1], [0.4, -0.2]],
        device=device,
        dtype=dtype,
    )
    return embeddings, torch.tensor([0, 0, 1, 1, 0], device=device)


def make_larger_inputs(device, dtype, num_classes=3):
    """
    Nine rows with uneven class counts, for uneven and three-rank splits.
    """
    generator = torch.Generator().manual_seed(391)
    embeddings = torch.randn(9, 4, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, num_classes, (9,), generator=generator)
    return embeddings.to(device=device, dtype=dtype), labels.to(device)


def rank_slice(sizes, rank):
    start = sum(sizes[:rank])
    return slice(start, start + sizes[rank])


def sizes_for_world(world_size, total=5):
    base, extra = divmod(total, world_size)
    return [base + (1 if rank < extra else 0) for rank in range(world_size)]


def contrastive_reference(
    query,
    query_labels,
    reference,
    reference_labels,
    self_indices=None,
    pairs=None,
):
    distances = torch.cdist(query, reference, p=2)
    positive = query_labels[:, None] == reference_labels[None, :]
    negative = ~positive
    if self_indices is not None:
        positive[torch.arange(len(query), device=query.device), self_indices] = False
    if pairs is not None:
        positive = torch.zeros_like(positive)
        negative = torch.zeros_like(negative)
        positive[pairs[0], pairs[1]] = True
        negative[pairs[2], pairs[3]] = True
    positives = F.relu(distances[positive] - 0.1)
    negatives = F.relu(1.2 - distances[negative])
    positive_count = (positives > 0).sum().clamp_min(1)
    negative_count = (negatives > 0).sum().clamp_min(1)
    return positives.sum() / positive_count + negatives.sum() / negative_count


def observed_gradient(tensor):
    gradient = tensor.grad
    assert gradient is not None
    return gradient


def assert_close(actual, expected, tolerance=None):
    if tolerance is None:
        dtype = actual.dtype if torch.is_tensor(actual) else torch.float64
        tolerance = tolerances(dtype)[0]
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=tolerance, check_device=True
    )


def check_global_pairs(rank, device, dtype, sizes):
    """
    Full-batch (default) mode must reproduce the single-process loss value,
    and the gather must produce the reference gradient after DDP's averaging.
    """
    inputs, labels = make_inputs(device, dtype)
    if len(inputs) < sum(sizes):
        inputs, labels = make_larger_inputs(device, dtype)
    query = inputs[: sum(sizes)].clone().requires_grad_()
    query_labels = labels[: sum(sizes)]
    self_indices = torch.arange(len(query), device=device)
    expected = contrastive_reference(
        query, query_labels, query, query_labels, self_indices
    )
    expected_gradient = torch.autograd.grad(expected, query)[0]

    selected = rank_slice(sizes, rank)
    local = query.detach()[selected].clone().requires_grad_()
    actual = DistributedLossWrapper(make_pair_loss())(local, query_labels[selected])
    actual.backward()
    assert_close(actual, expected)
    # The gather sums remote gradients, and DDP averages parameters, so each
    # rank's local gradient is world size times its slice of the reference.
    assert_close(
        observed_gradient(local) / torch.distributed.get_world_size(),
        expected_gradient[selected],
    )


def check_reference_pairs(rank, device, dtype):
    """
    Explicit reference embeddings are a separate gathered set, and a supplied
    distributed mining tuple is in gathered coordinates.
    """
    inputs, labels = make_inputs(device, dtype)
    world_size = torch.distributed.get_world_size()
    query = inputs.clone().requires_grad_()
    reference = (inputs[:4] + 0.15).requires_grad_()
    reference_labels = torch.tensor([0, 1, 0, 1], device=device)
    query_sizes = sizes_for_world(world_size, len(inputs))
    reference_sizes = sizes_for_world(world_size, len(reference))
    query_slice, reference_slice = (
        rank_slice(query_sizes, rank),
        rank_slice(reference_sizes, rank),
    )
    local = query.detach()[query_slice].clone().requires_grad_()
    local_reference = reference.detach()[reference_slice].clone().requires_grad_()

    miner = DistributedMinerWrapper(make_miner())
    pairs = miner(
        local, labels[query_slice], local_reference, reference_labels[reference_slice]
    )

    distances = torch.cdist(query, reference, p=2)
    matches = labels[:, None] == reference_labels[None, :]
    expected_pairs = (
        *torch.where(matches & (distances > 0.2)),
        *torch.where(~matches & (distances < 0.9)),
    )
    for actual_indices, expected_indices in zip(pairs, expected_pairs):
        assert_close(actual_indices, expected_indices, tolerance=0)

    expected = contrastive_reference(
        query, labels, reference, reference_labels, pairs=expected_pairs
    )
    query_gradient, reference_gradient = torch.autograd.grad(
        expected, (query, reference)
    )
    actual = DistributedLossWrapper(make_pair_loss())(
        local, indices_tuple=pairs, ref_emb=local_reference
    )
    actual.backward()
    assert_close(actual, expected)
    assert_close(observed_gradient(local) / world_size, query_gradient[query_slice])
    assert_close(
        observed_gradient(local_reference) / world_size,
        reference_gradient[reference_slice],
    )


class LossWrapper(torch.nn.Module):
    """
    Stores a loss as a submodule without gathering, so a single-process
    reference model can share the parameter names of a wrapped model.
    """

    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, embeddings, labels, indices_tuple=None, **kwargs):
        return self.loss(embeddings, labels, indices_tuple, **kwargs)


class ProxyModel(torch.nn.Module):
    """
    Encoder plus a loss with trainable parameters (the class proxies).
    """

    def __init__(self, wrapper):
        super().__init__()
        self.encoder = torch.nn.Linear(4, 2, bias=False)
        objective = NormalizedSoftmaxLoss(
            num_classes=2, embedding_size=2, temperature=0.5
        )
        self.objective = wrapper(objective)

    def forward(self, inputs, labels):
        return self.objective(self.encoder(inputs), labels)


def check_trainable_loss(rank, device, dtype, sizes):
    """
    With the encoder and the loss in one DDP module, the reported loss, the
    encoder gradient, and the trainable-loss gradient must all match the
    single-process global-batch reference, and stay matched over optimization.
    """
    torch.manual_seed(13)
    model = ProxyModel(DistributedLossWrapper).to(device=device, dtype=dtype)
    reference_model = ProxyModel(LossWrapper).to(device=device, dtype=dtype)
    reference_model.load_state_dict(model.state_dict())

    ddp_kwargs = {"find_unused_parameters": True}
    if device.type == "cuda":
        ddp_kwargs["device_ids"] = [rank]
    ddp = DistributedDataParallel(model, **ddp_kwargs)

    inputs, labels = make_larger_inputs(device, dtype, num_classes=2)
    selected = rank_slice(sizes, rank)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.1)

    for step in range(5):
        feed = inputs + step * 0.1
        optimizer.zero_grad()
        actual = ddp(feed[selected], labels[selected])
        actual.backward()

        reference_optimizer.zero_grad()
        expected = reference_model(feed, labels)
        expected.backward()

        assert_close(actual, expected)
        assert_close(
            observed_gradient(model.encoder.weight),
            observed_gradient(reference_model.encoder.weight),
        )
        assert_close(
            observed_gradient(model.objective.loss.W),
            observed_gradient(reference_model.objective.loss.W),
        )
        optimizer.step()
        reference_optimizer.step()

    for actual_param, expected_param in zip(
        model.parameters(), reference_model.parameters()
    ):
        assert_close(actual_param, expected_param, tolerance=tolerances(dtype)[1])


def check_local_anchor_case(rank, device, dtype, sizes):
    """
    efficient=True keeps its local-anchor objective: local anchors, local
    reference gradients, detached remote references, and a world-size scale.
    """
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    world_size = torch.distributed.get_world_size()
    for use_reference in (False, True):
        query = inputs[selected].clone().requires_grad_()
        references = (
            (inputs + 0.15).requires_grad_() if use_reference else inputs.clone()
        )
        if not use_reference:
            references = torch.cat(
                (references[: selected.start], query, references[selected.stop :])
            )
        self_indices = (
            None
            if use_reference
            else torch.arange(selected.start, selected.stop, device=device)
        )
        expected = (
            contrastive_reference(
                query, labels[selected], references, labels, self_indices
            )
            * world_size
        )
        expected_gradient = torch.autograd.grad(expected, query)[0]

        local = query.detach().clone().requires_grad_()
        ref_emb = references.detach()[selected] if use_reference else None
        actual = DistributedLossWrapper(make_pair_loss(), efficient=True)(
            local,
            labels[selected],
            ref_emb=ref_emb,
            ref_labels=labels[selected] if use_reference else None,
        )
        actual.backward()
        assert_close(actual, expected)
        assert_close(observed_gradient(local), expected_gradient)


def check_local_miner(rank, device, dtype, sizes):
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    miner = DistributedMinerWrapper(make_miner(), efficient=True)
    for use_reference in (False, True):
        references = inputs + 0.15 if use_reference else inputs
        local = inputs[selected]
        actual = miner(
            local,
            labels[selected],
            ref_emb=references[selected] if use_reference else None,
            ref_labels=labels[selected] if use_reference else None,
        )
        distances = torch.cdist(local, references, p=2)
        positive = labels[selected, None] == labels[None, :]
        negative = ~positive
        if not use_reference:
            positive[
                torch.arange(len(local), device=device),
                torch.arange(selected.start, selected.stop, device=device),
            ] = False
        expected = (
            *torch.where(positive & (distances > 0.2)),
            *torch.where(negative & (distances < 0.9)),
        )
        for actual_indices, expected_indices in zip(actual, expected):
            assert_close(actual_indices, expected_indices, tolerance=0)


def check_memory(rank, device, dtype):
    """
    Every rank enqueues the complete gathered batch, so queues match the
    single-process memory, with or without an enqueue mask.
    """
    inputs, labels = make_inputs(device, dtype)
    world_size = torch.distributed.get_world_size()
    sizes = sizes_for_world(world_size, len(inputs))
    selected = rank_slice(sizes, rank)
    for mask in (None, torch.tensor([True, False, True, False, False], device=device)):
        reference = CrossBatchMemory(
            make_pair_loss(), embedding_size=2, memory_size=len(inputs)
        )
        wrapped = DistributedLossWrapper(
            CrossBatchMemory(
                make_pair_loss(), embedding_size=2, memory_size=len(inputs)
            ),
            efficient=False,
        )
        for step in range(4):
            query = (inputs + step * 0.2).requires_grad_()
            expected = reference(query, labels, enqueue_mask=mask)
            expected_gradient = torch.autograd.grad(expected, query)[0]

            local = query.detach()[selected].clone().requires_grad_()
            local_mask = mask[selected] if mask is not None else None
            actual = wrapped(local, labels[selected], enqueue_mask=local_mask)
            actual.backward()
            assert_close(actual, expected)
            assert_close(
                observed_gradient(local) / world_size,
                expected_gradient[selected],
            )
            assert_close(wrapped.loss.embedding_memory, reference.embedding_memory)
            assert_close(wrapped.loss.label_memory, reference.label_memory)
            assert wrapped.loss.queue_idx == reference.queue_idx
            assert wrapped.loss.has_been_filled == reference.has_been_filled


def check_inconsistent_arguments(rank, device):
    inputs, labels = make_inputs(device, torch.float32)
    local = inputs[:2].clone().requires_grad_()
    wrapper = DistributedLossWrapper(make_pair_loss())
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "same wrapper mode and optional arguments"
    ):
        wrapper(local, labels[:2], ref_emb=local.detach() if rank else None)
    malformed_labels = labels[:1] if rank else labels[:2]
    with unittest.TestCase().assertRaisesRegex(ValueError, "one label per embedding"):
        wrapper(local, malformed_labels)
    mask = torch.ones(3 if rank else 2, device=device, dtype=torch.bool)
    memory = DistributedLossWrapper(
        CrossBatchMemory(make_pair_loss(), embedding_size=2)
    )
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "same wrapper mode and optional arguments"
    ):
        memory(local, labels[:2], enqueue_mask=mask)
    with unittest.TestCase().assertRaisesRegex(ValueError, "boolean vector"):
        memory(local, labels[:2], enqueue_mask=torch.ones(2, device=device))
    # The mask above is valid, so this reaches the dispatch check that rejects
    # enqueue_mask on an ordinary loss.
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "enqueue_mask requires a CrossBatchMemory loss"
    ):
        wrapper(
            local,
            labels[:2],
            enqueue_mask=torch.ones(2, device=device, dtype=torch.bool),
        )


def run_references(rank, address, backend, world_size, use_gather_fallback=False):
    device = (
        torch.device("cuda:{}".format(rank))
        if backend == "nccl"
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if use_gather_fallback:
        distributed._functional_collectives = None
        distributed._dist_autograd_all_gather = None
    dist.init_process_group(
        backend,
        init_method=address,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        dtype = precision_dtype()
        check_global_pairs(rank, device, dtype, sizes_for_world(world_size, 5))
        check_global_pairs(rank, device, dtype, sizes_for_world(world_size, 9))
        check_reference_pairs(rank, device, dtype)
        check_trainable_loss(rank, device, dtype, sizes_for_world(world_size, 9))
        check_memory(rank, device, dtype)
        check_local_anchor_case(rank, device, dtype, sizes_for_world(world_size, 5))
        check_local_miner(rank, device, dtype, sizes_for_world(world_size, 5))
        check_inconsistent_arguments(rank, device)
    finally:
        dist.destroy_process_group()


class TestDistributedReferences(unittest.TestCase):
    def setUp(self):
        if TEST_DEVICE.type == "cuda":
            self.assertGreaterEqual(
                torch.cuda.device_count(),
                2,
                "Distributed CUDA tests require two visible GPUs",
            )

    def world_sizes(self):
        if TEST_DEVICE.type == "cuda":
            return [size for size in (2, 3) if size <= torch.cuda.device_count()]
        return [2, 3]

    def spawn_references(self, world_size, use_gather_fallback):
        backend = "nccl" if TEST_DEVICE.type == "cuda" else "gloo"
        with TemporaryDirectory() as directory:
            address = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(
                run_references,
                args=(address, backend, world_size, use_gather_fallback),
                nprocs=world_size,
                join=True,
            )

    def test_multirank_references(self):
        for world_size in self.world_sizes():
            self.spawn_references(world_size, use_gather_fallback=False)

    def test_multirank_references_gather_fallback(self):
        """
        The handwritten autograd gather, used when neither of PyTorch's
        autograd-aware collectives is available, must give the same results.
        """
        for world_size in self.world_sizes():
            self.spawn_references(world_size, use_gather_fallback=True)


class TestDistributedSingleProcess(unittest.TestCase):
    def test_single_proc(self):
        with TemporaryDirectory() as directory:
            address = (Path(directory) / "rendezvous").as_uri()
            dist.init_process_group("gloo", init_method=address, rank=0, world_size=1)
            try:
                _loss_fn = ContrastiveLoss()
                _miner_fn = PairMarginMiner()
                loss_fn = DistributedLossWrapper(loss=_loss_fn)
                miner_fn = DistributedMinerWrapper(miner=_miner_fn)

                emb = torch.randn(32, 128)
                labels = torch.randint(0, 3, size=(32,))
                pairs = miner_fn(emb, labels)
                loss = loss_fn(emb, labels, indices_tuple=pairs)
            finally:
                dist.destroy_process_group()

        self.assertEqual(loss, _loss_fn(emb, indices_tuple=_miner_fn(emb, labels)))

    def test_non_distributed_is_passthrough(self):
        emb = torch.randn(8, 4, requires_grad=True)
        labels = torch.randint(0, 2, (8,))
        reference = make_pair_loss()(emb, labels)
        with self.assertWarns(UserWarning):
            wrapped = DistributedLossWrapper(make_pair_loss())(emb, labels)
        self.assertEqual(reference, wrapped)


if __name__ == "__main__":
    unittest.main()
