import warnings

import torch

from ..losses import BaseMetricLossFunction, CrossBatchMemory
from ..miners import BaseMiner
from ..utils import common_functions as c_f
from ..utils import loss_and_miner_utils as lmu

try:
    from torch.distributed import _functional_collectives
except ImportError:  # pragma: no cover
    _functional_collectives = None

try:  # older PyTorch releases only expose the autograd gather here
    from torch.distributed.nn.functional import all_gather as _dist_autograd_all_gather
except ImportError:  # pragma: no cover
    _dist_autograd_all_gather = None

_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
)


# modified from https://github.com/allenai/allennlp
def is_distributed():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


# modified from https://github.com/JohnGiorgi/DeCLUTR
def all_gather(x):
    """
    Gather ``x`` from every other rank. All ranks must provide the same shape;
    use the wrapper classes for batches whose sizes differ across ranks.
    """
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
        return None
    rank = torch.distributed.get_rank()
    x_list = [torch.empty_like(x) for _ in range(world_size)]
    torch.distributed.all_gather(x_list, x.contiguous())
    # remove curr rank
    x_list.pop(rank)
    return torch.cat(x_list, dim=0)


# modified from https://github.com/JohnGiorgi/DeCLUTR
def all_gather_embeddings_and_labels(emb, labels):
    # If we are not using distributed training, this is a no-op.
    if not is_distributed():
        return None, None
    ref_emb = all_gather(emb)
    ref_labels = all_gather(labels) if labels is not None else None
    return ref_emb, ref_labels


def _dtype_index(tensor):
    return _DTYPES.index(tensor.dtype) if tensor.dtype in _DTYPES else -1


def _gather_metadata(metadata):
    rows = [
        torch.empty_like(metadata) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(rows, metadata)
    return torch.stack(rows).cpu().tolist()


def _batch_sizes(emb, labels):
    """
    Exchange each rank's batch size and input schema in a single collective, so
    that ranks with different (including zero-sized) batches agree on how to
    gather, and so that incompatible inputs raise on every rank instead of
    leaving peers waiting inside a payload collective.
    """
    label_shape_valid = labels is None or (
        emb.ndim > 0 and labels.ndim == 1 and len(labels) == len(emb)
    )
    metadata = torch.tensor(
        [
            emb.shape[0] if emb.ndim else 0,
            emb.shape[1] if emb.ndim == 2 else -1,
            _dtype_index(emb),
            _dtype_index(labels) if labels is not None else -1,
            int(labels is not None),
            int(emb.requires_grad),
            int(label_shape_valid),
        ],
        device=emb.device,
    )
    rows = _gather_metadata(metadata)
    for row in rows:
        if (
            row[1] < 0
            or row[2] not in range(4)
            or row[6] == 0
            or (row[4] and row[3] < 0)
            or row[1:6] != rows[0][1:6]
        ):
            raise ValueError(
                "Ranks must provide 2D embeddings with matching dimensions, dtypes, "
                "and requires_grad, and consistent labels with one label per embedding"
            )
    return [row[0] for row in rows]


class _AllGatherWithGrad(torch.autograd.Function):
    """
    Handwritten autograd-aware canonical (rank-ordered) gather for PyTorch
    releases without a differentiable functional all-gather. In global mode
    every rank computes the same loss, so the backward routes the full output
    gradient slice back to this rank's padded input and scales it by the
    world size; DDP's parameter average then recovers the reference gradient.
    """

    @staticmethod
    def forward(ctx, padded, sizes, padded_size):
        ctx.padded_size = padded_size
        ctx.rank = torch.distributed.get_rank()
        ctx.world_size = torch.distributed.get_world_size()
        rows = [torch.empty_like(padded) for _ in range(ctx.world_size)]
        torch.distributed.all_gather(rows, padded)
        return torch.cat(rows)

    @staticmethod
    def backward(ctx, grad_output):
        offset = ctx.rank * ctx.padded_size
        return (
            grad_output.narrow(0, offset, ctx.padded_size).clone() * ctx.world_size,
            None,
            None,
        )


def _all_gather_with_grad(padded, sizes, padded_size):
    group = torch.distributed.group.WORLD
    assert group is not None
    if _functional_collectives is not None:
        # Newer releases expose all_gather_tensor(tensor, gather_dim, group);
        # older ones used all_gather_single with the same positional layout.
        for name in ("all_gather_tensor", "all_gather_single"):
            func = getattr(_functional_collectives, name, None)
            if func is not None:
                return func(padded, 0, group)
    if _dist_autograd_all_gather is not None:  # pragma: no cover
        rows = _dist_autograd_all_gather(padded)
        return torch.cat(rows, dim=0)
    return _AllGatherWithGrad.apply(padded, sizes, padded_size)  # pragma: no cover


def _gather_tensor(tensor, sizes, remote_gradients=False):
    """
    Gather a tensor whose first dimension may differ across ranks, by padding it
    to the largest local size, gathering in fixed rank order, and slicing each
    rank's rows back to its actual size. The returned tensor is always in the
    canonical global order ``[rank 0 rows, rank 1 rows, ...]`` on every rank.
    If remote_gradients is False, each rank keeps its own rows connected to its
    local tensor, so gradients flow only for local anchors.
    """
    padded_size = max(max(sizes), 1)
    padding = tensor.new_zeros((padded_size - len(tensor), *tensor.shape[1:]))
    padded = torch.cat((tensor, padding)).contiguous()
    if remote_gradients:
        combined = _all_gather_with_grad(padded, sizes, padded_size)
        rows = combined.split(padded_size)
    else:
        rows = [torch.empty_like(padded) for _ in sizes]
        torch.distributed.all_gather(rows, padded)
        rows[torch.distributed.get_rank()] = padded
    return torch.cat([row[:size] for row, size in zip(rows, sizes)])


def _require_same_arguments(emb, flags):
    rows = _gather_metadata(torch.tensor(flags, device=emb.device, dtype=torch.long))
    if any(row != rows[0] for row in rows):
        raise ValueError("Ranks must use the same wrapper mode and optional arguments")


def gather(emb, labels, remote_gradients=False):
    """Gather embeddings and labels in canonical rank order."""
    sizes = _batch_sizes(emb, labels)
    if labels is not None:
        labels = c_f.to_device(labels, device=emb.device)
    all_emb = _gather_tensor(emb, sizes, remote_gradients)
    all_labels = _gather_tensor(labels, sizes) if labels is not None else None
    offset = sum(sizes[: torch.distributed.get_rank()])
    return all_emb, all_labels, labels, offset, sizes


def gather_emb_and_ref(
    emb, labels, ref_emb=None, ref_labels=None, remote_gradients=False
):
    all_emb, all_labels, labels, offset, sizes = gather(emb, labels, remote_gradients)
    all_ref_emb, all_ref_labels = None, None

    if ref_emb is not None:
        all_ref_emb, all_ref_labels, _, _, _ = gather(
            ref_emb, ref_labels, remote_gradients
        )

    return all_emb, all_labels, all_ref_emb, all_ref_labels, labels, offset, sizes


def get_indices_tuple(
    labels,
    ref_labels,
    embeddings=None,
    ref_emb=None,
    miner=None,
    *,
    offset=0,
    remove_self=True,
):
    """
    Args:
        labels: the (local) anchor labels
        ref_labels: labels of the reference set, in canonical gathered order
        embeddings: the (local) anchor embeddings, for the miner
        ref_emb: the gathered reference embeddings, for the miner
        miner: the miner to use, or None to use all pairs
        offset: the position of the local batch inside the gathered set
        remove_self: whether identical row positions denote self-comparisons.
            This is true only when the reference set is the gathered query set.
    """
    device = labels.device
    curr_batch_idx = torch.arange(len(labels), device=device) + offset
    if miner:
        indices_tuple = miner(embeddings, labels, ref_emb, ref_labels)
    else:
        indices_tuple = lmu.get_all_pairs_indices(labels, ref_labels)
    if remove_self and len(labels):
        return _remove_self_comparisons(indices_tuple, curr_batch_idx)
    return indices_tuple


def _remove_self_comparisons(indices_tuple, curr_batch_idx):
    """
    Remove identical-row (anchor, positive) comparisons. Anchors are local
    indices, and positives index the gathered reference set, so a positive is
    a self-comparison exactly when it equals the anchor's gathered position.
    Direct equality also handles single-row batches correctly, unlike the
    queue-based helper's contiguous-range shortcut.
    """
    if len(indices_tuple) == 3:
        a, p, n = indices_tuple
        keep = p != curr_batch_idx[a]
        return a[keep], p[keep], n[keep]
    a1, p, a2, n = indices_tuple
    keep = p != curr_batch_idx[a1]
    return a1[keep], p[keep], a2, n


def gather_enqueue_mask(enqueue_mask, device, sizes=None):
    if enqueue_mask is None:
        return enqueue_mask
    enqueue_mask = c_f.to_device(enqueue_mask, device=device)
    if sizes is None:
        # Backwards-compatible path for equal-sized ranks: gather in fixed
        # rank order so the mask matches the canonical gathered batch.
        world_size = torch.distributed.get_world_size()
        if world_size <= 1:
            return enqueue_mask
        mask_list = [torch.empty_like(enqueue_mask) for _ in range(world_size)]
        torch.distributed.all_gather(mask_list, enqueue_mask.contiguous())
        return torch.cat(mask_list, dim=0)
    return _gather_tensor(enqueue_mask, sizes)


def select_ref_or_regular(regular, ref):
    return regular if ref is None else ref


class DistributedLossWrapper(torch.nn.Module):
    def __init__(self, loss, efficient=False):
        super().__init__()
        if not isinstance(loss, (BaseMetricLossFunction, CrossBatchMemory)):
            raise TypeError(
                "The input loss must extend BaseMetricLossFunction or CrossBatchMemory"
            )
        if isinstance(loss, CrossBatchMemory) and efficient:
            raise ValueError(
                "CrossBatchMemory with efficient=True is not currently supported"
            )
        self.loss = loss
        self.efficient = efficient

    def forward(
        self,
        embeddings,
        labels=None,
        indices_tuple=None,
        ref_emb=None,
        ref_labels=None,
        enqueue_mask=None,
    ):
        if is_distributed():
            world_size = torch.distributed.get_world_size()
        else:
            world_size = 1
            warnings.warn(
                "DistributedLossWrapper is being used in a non-distributed setting. "
                "Returning the loss as is.",
                stacklevel=2,
            )

        valid_mask = enqueue_mask is None or (
            enqueue_mask.dtype == torch.bool
            and enqueue_mask.ndim == 1
            and embeddings.ndim > 0
            and len(enqueue_mask) == len(embeddings)
        )
        if world_size > 1:
            _require_same_arguments(
                embeddings,
                [
                    self.efficient,
                    isinstance(self.loss, CrossBatchMemory),
                    labels is not None,
                    indices_tuple is not None,
                    ref_emb is not None,
                    ref_labels is not None,
                    enqueue_mask is not None,
                    int(valid_mask),
                ],
            )
        if not valid_mask:
            raise ValueError(
                "enqueue_mask must be a boolean vector with one entry per embedding"
            )

        common_args = [
            embeddings,
            labels,
            indices_tuple,
            ref_emb,
            ref_labels,
            world_size,
        ]
        if isinstance(self.loss, CrossBatchMemory):
            return self.forward_cross_batch(*common_args, enqueue_mask)
        if enqueue_mask is not None:
            raise ValueError("enqueue_mask requires a CrossBatchMemory loss")
        return self.forward_regular_loss(*common_args)

    def forward_regular_loss(
        self, emb, labels, indices_tuple, ref_emb, ref_labels, world_size
    ):
        if world_size <= 1:
            return self.loss(emb, labels, indices_tuple, ref_emb, ref_labels)

        all_emb, all_labels, all_ref_emb, all_ref_labels, labels, offset, _ = (
            gather_emb_and_ref(emb, labels, ref_emb, ref_labels, not self.efficient)
        )

        if self.efficient:
            if all_labels is not None:
                all_labels = select_ref_or_regular(all_labels, all_ref_labels)
            all_emb = select_ref_or_regular(all_emb, all_ref_emb)
            if indices_tuple is None and labels is not None:
                indices_tuple = get_indices_tuple(
                    labels, all_labels, offset=offset, remove_self=ref_emb is None
                )
            loss = self.loss(emb, labels, indices_tuple, all_emb, all_labels)
        else:
            loss = self.loss(
                all_emb, all_labels, indices_tuple, all_ref_emb, all_ref_labels
            )

        return loss * world_size if self.efficient else loss

    def forward_cross_batch(
        self,
        emb,
        labels,
        indices_tuple,
        ref_emb,
        ref_labels,
        world_size,
        enqueue_mask,
    ):
        if ref_emb is not None or ref_labels is not None:
            raise ValueError(
                "CrossBatchMemory is not compatible with ref_emb and ref_labels"
            )
        if labels is None:
            raise ValueError("CrossBatchMemory requires labels")

        if world_size <= 1:
            return self.loss(emb, labels, indices_tuple, enqueue_mask)

        # Every rank gathers the same canonical, rank-ordered global batch.
        # Because each rank's CrossBatchMemory starts from the same reset state
        # and receives the same sequence, its ring queue evolves element-wise
        # identical to the single-process reference queue.
        all_emb, all_labels, _, _, _, _, sizes = gather_emb_and_ref(
            emb, labels, ref_emb, ref_labels, remote_gradients=True
        )
        enqueue_mask = gather_enqueue_mask(enqueue_mask, emb.device, sizes)
        loss = self.loss(all_emb, all_labels, indices_tuple, enqueue_mask)
        return loss


class DistributedMinerWrapper(torch.nn.Module):
    def __init__(self, miner, efficient=False):
        super().__init__()
        if not isinstance(miner, BaseMiner):
            raise TypeError("The input miner must extend BaseMiner")
        self.miner = miner
        self.efficient = efficient

    def forward(self, emb, labels, ref_emb=None, ref_labels=None):
        world_size = torch.distributed.get_world_size() if is_distributed() else 1
        if world_size <= 1:
            return self.miner(emb, labels, ref_emb, ref_labels)

        _require_same_arguments(
            emb, [self.efficient, ref_emb is not None, ref_labels is not None]
        )
        all_emb, all_labels, all_ref_emb, all_ref_labels, labels, offset, _ = (
            gather_emb_and_ref(emb, labels, ref_emb, ref_labels)
        )
        if self.efficient:
            all_labels = select_ref_or_regular(all_labels, all_ref_labels)
            all_emb = select_ref_or_regular(all_emb, all_ref_emb)
            return get_indices_tuple(
                labels,
                all_labels,
                emb,
                all_emb,
                self.miner,
                offset=offset,
                remove_self=ref_emb is None,
            )
        else:
            return self.miner(all_emb, all_labels, all_ref_emb, all_ref_labels)
