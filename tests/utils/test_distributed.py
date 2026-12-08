import logging
import os
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from pytorch_metric_learning.distances import LpDistance
from pytorch_metric_learning.losses import (
    ContrastiveLoss,
    CrossBatchMemory,
    NormalizedSoftmaxLoss,
)
from pytorch_metric_learning.miners import PairMarginMiner
from pytorch_metric_learning.utils import distributed

from .. import TEST_DEVICE, TEST_DTYPES


# https://discuss.pytorch.org/t/check-if-models-have-same-weights/4351
def parameters_are_equal(model1, model2):
    output = True
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        output &= torch.allclose(p1.data, p2.data, rtol=1e-2)
    return output


### from https://pytorch.org/tutorials/intermediate/ddp_tutorial.html ###
def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ.setdefault("MASTER_PORT", "12358")

    dist_type = "gloo" if TEST_DEVICE == torch.device("cpu") else "nccl"
    # initialize the process group
    dist.init_process_group(dist_type, rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


class ToyMpModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net1 = torch.nn.Linear(10, 10)
        self.relu = torch.nn.ReLU()
        self.net2 = torch.nn.Linear(10, 5)

    def forward(self, x):
        x = self.relu(self.net1(x))
        return self.net2(x)


### from https://pytorch.org/tutorials/intermediate/ddp_tutorial.html ###
def single_process_function(
    rank,
    world_size,
    lr,
    iterations,
    model,
    inputs,
    labels,
    ref_inputs,
    ref_labels,
    loss_fn,
    miner_fn,
    original_model,
    efficient,
    pass_labels_to_loss_fn,
    use_xbm_enqueue_mask,
    enqueue_mask,
):
    setup(rank, world_size)
    if TEST_DEVICE == torch.device("cpu"):
        device = TEST_DEVICE
        device_ids = None
        output_device = None
    else:
        device = torch.device("cuda:{}".format(rank))
        device_ids = [rank]
        output_device = rank

    ddp_mp_model = DDP(
        model.to(device), device_ids=device_ids, output_device=output_device
    )

    loss_fn = distributed.DistributedLossWrapper(loss=loss_fn, efficient=efficient)

    if miner_fn:
        miner_fn = distributed.DistributedMinerWrapper(
            miner=miner_fn, efficient=efficient
        )

    optimizer = optim.SGD(ddp_mp_model.parameters(), lr=lr)

    original_model = original_model.to(device)
    assert not parameters_are_equal(original_model, ddp_mp_model.module)

    for i in range(iterations):
        optimizer.zero_grad()
        outputs = ddp_mp_model(inputs[i][rank].to(device))
        curr_labels = labels[i][rank]
        ref_outputs, curr_ref_labels = None, None
        if ref_inputs:
            ref_outputs = ddp_mp_model(ref_inputs[i][rank].to(device))
            curr_ref_labels = ref_labels[i][rank]
        indices_tuple = None
        if miner_fn:
            indices_tuple = miner_fn(outputs, curr_labels, ref_outputs, curr_ref_labels)
        if miner_fn and not pass_labels_to_loss_fn:
            loss = loss_fn(outputs, indices_tuple=indices_tuple, ref_emb=ref_outputs)
        elif use_xbm_enqueue_mask and isinstance(loss_fn.loss, CrossBatchMemory):
            loss = loss_fn(
                outputs, curr_labels, indices_tuple, enqueue_mask=enqueue_mask[rank]
            )
        else:
            loss = loss_fn(
                outputs, curr_labels, indices_tuple, ref_outputs, curr_ref_labels
            )

        dist.barrier()
        loss.backward()
        dist.barrier()
        optimizer.step()

    dist.barrier()
    assert parameters_are_equal(original_model, ddp_mp_model.module)
    dist.barrier()
    cleanup()


def create_efficient_batch(all_outputs, all_ref_outputs, i, batch_size):
    curr_source = all_outputs
    other_source = all_outputs if all_ref_outputs is None else all_ref_outputs
    s = i * batch_size
    e = (i + 1) * batch_size
    curr = curr_source[s:e]
    others = torch.cat([other_source[:s], other_source[e:]], dim=0).detach()
    if all_ref_outputs is None:
        others = torch.cat([curr, others], dim=0)
    else:
        others = torch.cat([other_source[s:e], others], dim=0)
    return curr, others


def create_inputs(batch_size, world_size, iterations, dtype):
    return [
        [torch.randn(batch_size, 10).type(dtype) for _ in range(world_size)]
        for _ in range(iterations)
    ]


def create_labels(batch_size, world_size, iterations):
    return [
        [torch.randint(low=0, high=2, size=(batch_size,)) for _ in range(world_size)]
        for _ in range(iterations)
    ]


def create_enqueue_mask(batch_size, world_size):
    # enqueue every other embedding
    local_enqueue_mask = [
        (torch.randint(0, 2, size=(batch_size,))).bool() for _ in range(world_size)
    ]
    global_enqueue_mask = torch.cat(local_enqueue_mask, dim=0)
    return local_enqueue_mask, global_enqueue_mask


def get_all_outputs_and_labels(inputs, labels, model, iteration):
    all_inputs = torch.cat(inputs[iteration], dim=0).to(TEST_DEVICE)
    all_labels = torch.cat(labels[iteration], dim=0).to(TEST_DEVICE)
    all_outputs = model(all_inputs)
    return all_outputs, all_labels


### Single-process references for the distributed wrappers ###
#
# These checks run the wrappers with two ranks, on batches whose sizes differ
# (including a rank with no samples), and compare the returned loss, the
# returned per-row gradients, and the encoder gradients against the same
# computation done on the concatenated batch in one process. The default mode
# must be numerically identical to that reference; efficient mode compares
# against its local-anchor definition.

REFERENCE_TOLERANCES = {
    torch.float64: dict(rtol=1e-10, atol=1e-10),
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
}


def assert_close(actual, expected):
    actual, expected = torch.as_tensor(actual), torch.as_tensor(expected)
    if actual.numel() == 0 and expected.numel() == 0:
        return
    tolerances = REFERENCE_TOLERANCES.get(actual.dtype, dict(rtol=1e-5, atol=1e-5))
    torch.testing.assert_close(actual, expected, **tolerances)


def contrastive_reference(
    query,
    query_labels,
    reference,
    reference_labels,
    self_indices=None,
    pairs=None,
    pos_margin=0.1,
    neg_margin=1.2,
):
    """A literal single-process ContrastiveLoss with LpDistance(p=2, no normalize)."""
    distances = torch.linalg.vector_norm(query[:, None] - reference[None, :], dim=-1)
    positive = query_labels[:, None] == reference_labels[None, :]
    negative = ~positive
    if self_indices is not None:
        positive[torch.arange(len(query), device=query.device), self_indices] = False
    if pairs is not None:
        positive = torch.zeros_like(positive)
        negative = torch.zeros_like(negative)
        positive[pairs[0], pairs[1]] = True
        negative[pairs[2], pairs[3]] = True
    positives = F.relu(distances[positive] - pos_margin)
    negatives = F.relu(neg_margin - distances[negative])
    return positives.sum() / positives.count_nonzero().clamp_min(
        1
    ) + negatives.sum() / negatives.count_nonzero().clamp_min(1)


def observed_gradient(tensor):
    gradient = tensor.grad
    assert gradient is not None
    return gradient


def make_pair_loss():
    return ContrastiveLoss(
        pos_margin=0.1,
        neg_margin=1.2,
        distance=LpDistance(normalize_embeddings=False),
    )


def make_inputs(device, dtype):
    embeddings = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.8, 0.5], [0.7, 0.1], [0.4, -0.2]],
        device=device,
        dtype=dtype,
    )
    return embeddings, torch.tensor([0, 0, 1, 1, 0], device=device)


def rank_slice(sizes, rank):
    start = sum(sizes[:rank])
    return slice(start, start + sizes[rank])


def check_global_pairs(rank, world_size, device, dtype):
    """Default mode matches the single-process loss and per-row gradients."""
    inputs, labels = make_inputs(device, dtype)
    for sizes in ((2, 3), (1, 4), (4, 1), (0, 5), (5, 0), (0, 0)):
        selected = rank_slice(sizes, rank)
        query = inputs[: sum(sizes)].clone().requires_grad_()
        query_labels = labels[: sum(sizes)]
        self_indices = torch.arange(len(query), device=device)
        expected = contrastive_reference(
            query, query_labels, query, query_labels, self_indices
        )
        expected_gradient = torch.autograd.grad(expected, query)[0]
        local = query.detach()[selected].clone().requires_grad_()
        actual = distributed.DistributedLossWrapper(make_pair_loss())(
            local, query_labels[selected]
        )
        actual.backward()
        assert_close(actual, expected)
        assert_close(observed_gradient(local) / world_size, expected_gradient[selected])


def check_reference_pairs(rank, world_size, device, dtype):
    """Explicit references are gathered with their own sizes and mined globally."""
    inputs, labels = make_inputs(device, dtype)
    query = inputs.clone().requires_grad_()
    reference = (inputs[:4] + 0.15).requires_grad_()
    reference_labels = torch.tensor([0, 1, 0, 1], device=device)
    query_slice, reference_slice = rank_slice((2, 3), rank), rank_slice((3, 1), rank)
    local = query.detach()[query_slice].clone().requires_grad_()
    local_reference = reference.detach()[reference_slice].clone().requires_grad_()
    miner = distributed.DistributedMinerWrapper(
        PairMarginMiner(
            pos_margin=0.2,
            neg_margin=0.9,
            distance=LpDistance(normalize_embeddings=False),
        )
    )
    pairs = miner(
        local,
        labels[query_slice],
        ref_emb=local_reference,
        ref_labels=reference_labels[reference_slice],
    )
    distances = torch.linalg.vector_norm(query[:, None] - reference[None, :], dim=-1)
    matches = labels[:, None] == reference_labels[None, :]
    expected_pairs = (
        *torch.where(matches & (distances > 0.2)),
        *torch.where(~matches & (distances < 0.9)),
    )
    for actual_indices, expected_indices in zip(pairs, expected_pairs):
        assert_close(actual_indices, expected_indices)
    expected = contrastive_reference(
        query, labels, reference, reference_labels, pairs=expected_pairs
    )
    query_gradient, reference_gradient = torch.autograd.grad(
        expected, (query, reference)
    )
    actual = distributed.DistributedLossWrapper(make_pair_loss())(
        local, indices_tuple=pairs, ref_emb=local_reference
    )
    actual.backward()
    assert_close(actual, expected)
    assert_close(observed_gradient(local) / world_size, query_gradient[query_slice])
    assert_close(
        observed_gradient(local_reference) / world_size,
        reference_gradient[reference_slice],
    )


class ProxyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2, bias=False)
        self.proxy_loss = NormalizedSoftmaxLoss(
            num_classes=2, embedding_size=2, temperature=0.5
        )
        self.objective = distributed.DistributedLossWrapper(self.proxy_loss)

    def forward(self, inputs, labels):
        return self.objective(self.encoder(inputs), labels)


def check_trainable_loss(rank, world_size, device, dtype, sizes=(2, 3)):
    """Encoder and trainable-loss parameters match the single-process gradients."""
    torch.manual_seed(0)
    model = ProxyModel().to(device=device, dtype=dtype)
    ddp = DDP(model, device_ids=[rank] if device.type == "cuda" else None)
    inputs, labels = make_inputs(device, dtype)
    encoder = model.encoder.weight.detach().clone().requires_grad_()
    proxies = model.proxy_loss.W.detach().clone().requires_grad_()
    embedded = F.normalize(F.linear(inputs, encoder), dim=1)
    logits = embedded @ F.normalize(proxies, dim=0) / 0.5
    expected = -F.log_softmax(logits, dim=1)[
        torch.arange(len(labels), device=device), labels
    ].mean()
    encoder_gradient, proxy_gradient = torch.autograd.grad(expected, (encoder, proxies))
    selected = rank_slice(sizes, rank)
    actual = ddp(inputs[selected], labels[selected])
    actual.backward()
    assert_close(actual.detach(), expected.detach())
    assert_close(observed_gradient(model.encoder.weight), encoder_gradient)
    assert_close(observed_gradient(model.proxy_loss.W), proxy_gradient)


def check_memory(rank, world_size, device, dtype, sizes):
    """CrossBatchMemory enqueues the gathered batch on every rank."""
    inputs, labels = make_inputs(device, dtype)
    total = sum(sizes)
    inputs, labels = inputs[:total], labels[:total]
    selected = rank_slice(sizes, rank)
    mask = None
    if total:
        mask = torch.tensor([True, False, True, False, True], device=device)[:total]
    for use_mask in (False, True) if mask is not None else (False,):
        enqueue_mask = mask if use_mask else None
        reference = CrossBatchMemory(make_pair_loss(), embedding_size=2, memory_size=7)
        wrapped_loss = CrossBatchMemory(
            make_pair_loss(), embedding_size=2, memory_size=7
        )
        wrapped = distributed.DistributedLossWrapper(wrapped_loss)
        for step in range(4):
            query = (inputs + step * 0.2).requires_grad_()
            expected = reference(query, labels, enqueue_mask=enqueue_mask)
            expected_gradient = torch.autograd.grad(expected, query)[0]
            local = query.detach()[selected].clone().requires_grad_()
            local_mask = enqueue_mask[selected] if enqueue_mask is not None else None
            actual = wrapped(local, labels[selected], enqueue_mask=local_mask)
            actual.backward()
            assert_close(actual, expected)
            assert_close(
                observed_gradient(local) / world_size, expected_gradient[selected]
            )
            assert_close(wrapped_loss.embedding_memory, reference.embedding_memory)
            assert_close(wrapped_loss.label_memory, reference.label_memory)
            assert wrapped_loss.queue_idx == reference.queue_idx
            assert wrapped_loss.has_been_filled == reference.has_been_filled


def check_local_anchor_case(rank, world_size, device, dtype, sizes):
    """Efficient mode: local anchors against the gathered, detached references."""
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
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
        actual = distributed.DistributedLossWrapper(make_pair_loss(), efficient=True)(
            local,
            labels[selected],
            ref_emb=ref_emb,
            ref_labels=labels[selected] if use_reference else None,
        )
        actual.backward()
        assert_close(actual, expected)
        assert_close(observed_gradient(local), expected_gradient)


def check_local_miner(rank, world_size, device, dtype, sizes):
    """Efficient mining: local anchors, global references, self-pairs excluded."""
    inputs, labels = make_inputs(device, dtype)
    selected = rank_slice(sizes, rank)
    miner = distributed.DistributedMinerWrapper(
        PairMarginMiner(
            pos_margin=0.2,
            neg_margin=0.9,
            distance=LpDistance(normalize_embeddings=False),
        ),
        efficient=True,
    )
    for use_reference in (False, True):
        references = inputs + 0.15 if use_reference else inputs
        local = inputs[selected]
        actual = miner(
            local,
            labels[selected],
            ref_emb=references[selected] if use_reference else None,
            ref_labels=labels[selected] if use_reference else None,
        )
        distances = torch.linalg.vector_norm(
            local[:, None] - references[None, :], dim=-1
        )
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
            assert_close(actual_indices, expected_indices)


def check_inconsistent_arguments(rank, world_size, device):
    """A mismatch on one rank raises on every rank instead of hanging."""
    inputs, labels = make_inputs(device, torch.float32)
    local = inputs[:2].clone().requires_grad_()
    wrapper = distributed.DistributedLossWrapper(make_pair_loss())
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "same wrapper mode and optional arguments"
    ):
        wrapper(local, labels[:2], ref_emb=local.detach() if rank else None)
    malformed_labels = labels[:1] if rank else labels[:2]
    with unittest.TestCase().assertRaisesRegex(ValueError, "one label per embedding"):
        wrapper(local, malformed_labels)
    mask = torch.ones(3 if rank else 2, device=device, dtype=torch.bool)
    memory = distributed.DistributedLossWrapper(
        CrossBatchMemory(make_pair_loss(), embedding_size=2)
    )
    with unittest.TestCase().assertRaisesRegex(
        ValueError, "same wrapper mode and optional arguments"
    ):
        memory(local, labels[:2], enqueue_mask=mask)
    with unittest.TestCase().assertRaisesRegex(ValueError, "boolean vector"):
        memory(local, labels[:2], enqueue_mask=torch.ones(2, device=device))


def run_references(rank, address, backend):
    device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    world_size = 2
    dist.init_process_group(
        backend,
        init_method=address,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        for dtype in TEST_DTYPES:
            check_global_pairs(rank, world_size, device, dtype)
            check_reference_pairs(rank, world_size, device, dtype)
            for sizes in ((2, 3), (0, 5), (5, 0)):
                check_trainable_loss(rank, world_size, device, dtype, sizes)
            for sizes in ((2, 3), (0, 5), (5, 0), (0, 0)):
                check_memory(rank, world_size, device, dtype, sizes)
            for sizes in ((2, 3), (0, 5), (5, 0)):
                check_local_anchor_case(rank, world_size, device, dtype, sizes)
                check_local_miner(rank, world_size, device, dtype, sizes)
        check_inconsistent_arguments(rank, world_size, device)
    finally:
        dist.destroy_process_group()


class TestDistributedReferences(unittest.TestCase):
    def test_two_rank_references(self):
        backend = "nccl" if TEST_DEVICE.type == "cuda" else "gloo"
        if backend == "nccl" and torch.cuda.device_count() < 2:
            self.skipTest("Distributed CUDA tests require two visible GPUs")
        with TemporaryDirectory() as directory:
            address = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(run_references, args=(address, backend), nprocs=2, join=True)


class TestDistributedLossWrapper(unittest.TestCase):
    def loss_and_miner_tester(
        self,
        loss_class,
        miner_class,
        efficient,
        xbm,
        use_ref,
        loss_kwargs=None,
        miner_kwargs=None,
        pass_labels_to_loss_fn=True,
        use_xbm_enqueue_mask=False,
    ):
        torch.manual_seed(75210)
        loss_kwargs = {} if loss_kwargs is None else loss_kwargs
        miner_kwargs = {} if miner_kwargs is None else miner_kwargs
        if TEST_DEVICE == torch.device("cpu"):
            return
        max_world_size = min(4, torch.cuda.device_count())
        if max_world_size < 1:
            logging.warning(
                "In GPU mode but no GPUs available. Skipping distributed test"
            )
            return
        for dtype in TEST_DTYPES:
            if dtype == torch.float16:
                continue
            for world_size in range(2, max_world_size + 1):
                batch_size = 20
                lr = 0.1
                iterations = 10
                original_model = ToyMpModel().type(dtype)
                model = ToyMpModel().type(dtype)
                model.load_state_dict(original_model.state_dict())
                self.assertTrue(parameters_are_equal(original_model, model))

                original_model = original_model.to(TEST_DEVICE)
                original_loss_fn = loss_class(**loss_kwargs)
                loss_fn = loss_class(**loss_kwargs)
                if xbm:
                    original_loss_fn = CrossBatchMemory(
                        original_loss_fn, embedding_size=5
                    )
                    loss_fn = CrossBatchMemory(loss_fn, embedding_size=5)

                if miner_class:
                    original_miner_fn = miner_class(**miner_kwargs)
                    miner_fn = miner_class(**miner_kwargs)
                else:
                    original_miner_fn = None
                    miner_fn = None

                optimizer = optim.SGD(original_model.parameters(), lr=lr)
                inputs = create_inputs(batch_size, world_size, iterations, dtype)
                labels = create_labels(batch_size, world_size, iterations)
                ref_inputs, ref_labels, all_ref_outputs, all_ref_labels = (
                    None,
                    None,
                    None,
                    None,
                )
                if use_ref:
                    ref_inputs = create_inputs(
                        batch_size, world_size, iterations, dtype
                    )
                    ref_labels = create_labels(batch_size, world_size, iterations)

                local_enqueue_mask, global_enqueue_mask = create_enqueue_mask(
                    batch_size, world_size
                )

                for aaa in range(iterations):
                    optimizer.zero_grad()
                    all_outputs, all_labels = get_all_outputs_and_labels(
                        inputs, labels, original_model, aaa
                    )
                    if use_ref:
                        all_ref_outputs, all_ref_labels = get_all_outputs_and_labels(
                            ref_inputs, ref_labels, original_model, aaa
                        )

                    indices_tuple = None
                    if efficient:
                        losses = []
                        for i in range(len(inputs[aaa])):
                            curr_emb, other_emb = create_efficient_batch(
                                all_outputs, all_ref_outputs, i, batch_size
                            )
                            curr_labels, other_labels = create_efficient_batch(
                                all_labels, all_ref_labels, i, batch_size
                            )
                            if original_miner_fn:
                                indices_tuple = distributed.get_indices_tuple(
                                    curr_labels,
                                    other_labels,
                                    embeddings=curr_emb,
                                    ref_emb=other_emb,
                                    miner=original_miner_fn,
                                )
                            else:
                                indices_tuple = distributed.get_indices_tuple(
                                    curr_labels, other_labels
                                )
                            loss = original_loss_fn(
                                curr_emb,
                                curr_labels,
                                indices_tuple,
                                other_emb,
                                other_labels,
                            )
                            losses.append(loss)
                        loss = sum(losses)
                    else:
                        if original_miner_fn:
                            indices_tuple = original_miner_fn(
                                all_outputs, all_labels, all_ref_outputs, all_ref_labels
                            )
                        if xbm:
                            enqueue_mask = (
                                global_enqueue_mask if use_xbm_enqueue_mask else None
                            )
                            loss = original_loss_fn(
                                all_outputs, all_labels, indices_tuple, enqueue_mask
                            )
                        else:
                            loss = original_loss_fn(
                                all_outputs,
                                all_labels,
                                indices_tuple,
                                all_ref_outputs,
                                all_ref_labels,
                            )

                    loss.backward()
                    optimizer.step()

                mp.spawn(
                    single_process_function,
                    args=(
                        world_size,
                        lr,
                        iterations,
                        model,
                        inputs,
                        labels,
                        ref_inputs,
                        ref_labels,
                        loss_fn,
                        miner_fn,
                        original_model,
                        efficient,
                        pass_labels_to_loss_fn,
                        use_xbm_enqueue_mask,
                        local_enqueue_mask,
                    ),
                    nprocs=world_size,
                    join=True,
                )

    def test_distributed_tuple_loss(self):
        for xbm in [False, True]:
            for use_ref in [False, True]:
                for use_xbm_enqueue_mask in [False, True]:
                    if xbm and use_ref:
                        continue
                    self.loss_and_miner_tester(
                        ContrastiveLoss,
                        None,
                        False,
                        xbm,
                        use_ref,
                        use_xbm_enqueue_mask=use_xbm_enqueue_mask,
                    )

    def test_distributed_tuple_loss_and_miner(self):
        for xbm in [False, True]:
            for use_ref in [False, True]:
                for pass_labels_to_loss_fn in [False, True]:
                    if xbm and use_ref or xbm and not pass_labels_to_loss_fn:
                        continue
                    self.loss_and_miner_tester(
                        ContrastiveLoss,
                        PairMarginMiner,
                        False,
                        xbm,
                        use_ref,
                        miner_kwargs={"pos_margin": 0.5, "neg_margin": 0.5},
                        pass_labels_to_loss_fn=pass_labels_to_loss_fn,
                    )

    def test_distributed_tuple_loss_efficient(self):
        for use_ref in [False, True]:
            self.loss_and_miner_tester(ContrastiveLoss, None, True, False, use_ref)

    def test_distributed_tuple_loss_and_miner_efficient(self):
        for use_ref in [False, True]:
            for pass_labels_to_loss_fn in [False, True]:
                self.loss_and_miner_tester(
                    ContrastiveLoss,
                    PairMarginMiner,
                    True,
                    False,
                    use_ref,
                    miner_kwargs={"pos_margin": 0.5, "neg_margin": 0.5},
                    pass_labels_to_loss_fn=pass_labels_to_loss_fn,
                )

    def test_single_proc(self):
        setup(0, 1)
        _loss_fn = ContrastiveLoss()
        _miner_fn = PairMarginMiner()
        loss_fn = distributed.DistributedLossWrapper(loss=_loss_fn)
        miner_fn = distributed.DistributedMinerWrapper(miner=_miner_fn)

        emb = torch.randn(32, 128, device=TEST_DEVICE)
        labels = torch.randint(0, 3, size=(32,))
        pairs = miner_fn(emb, labels)
        loss = loss_fn(emb, labels, indices_tuple=pairs)
        cleanup()

        self.assertEqual(loss, _loss_fn(emb, indices_tuple=_miner_fn(emb, labels)))


if __name__ == "__main__":
    unittest.main()
