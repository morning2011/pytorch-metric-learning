# Distributed

Wrap a tuple loss or miner with these when using PyTorch's [DistributedDataParallel](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) (i.e. multiprocessing).

With no initialized process group, or an initialized group containing one rank,
both wrappers behave like the wrapped component. The loss wrapper warns when
there is no process group. Values, gradients, and mining indices are unchanged.

Gathered rows are ordered by rank, then by their original local order. Batch
sizes may differ across ranks, including a rank with no samples, subject to the
wrapped loss's own size requirements. The embedding width, dtype, gradient
requirement, wrapper mode, and presence of optional arguments must agree across
ranks; otherwise the wrapper raises `ValueError` on every rank. Labels contain
one value per embedding. Every rank must call forward and backward in the same
order.

## DistributedLossWrapper
```python
utils.distributed.DistributedLossWrapper(loss, efficient=False)
```

**Parameters**:

* **loss**: The loss function to wrap
* **efficient**:
    * ```False``` (default): each process computes the loss on the complete gathered batch. The returned value equals the single-process global-batch loss, and autograd-aware gathering plus DDP's gradient average recover that objective's encoder gradients, including those of trainable loss parameters. Each process repeats the global-batch computation.
    * ```True```: each process uses its own embeddings for anchors and the gathered embeddings for positives/negatives, with remote references detached. The returned value is world size times that process's local loss. Gradients will **not** be equal to those in non-distributed code; this optimizes a different objective, also when batch sizes differ. The benefit is reduced memory and faster training.

In ```efficient=False``` mode, supplied mining indices refer to the gathered
batch and must be identical across ranks; the distributed miner produces these
coordinates. In ```efficient=True``` mode, anchor indices refer to the local
batch while positive and negative indices refer to the gathered reference batch.
Without supplied indices, self-comparisons are removed by the anchor's offset in
the gathered batch. Explicit `ref_emb` and `ref_labels` form a separate set, so
equal row positions do not identify self-matches.

`DistributedLossWrapper` also accepts `CrossBatchMemory` with `efficient=False`.
Pass `enqueue_mask` by keyword to select the rows to enqueue; unselected rows are
anchors. Queue state is updated from the gathered batch in rank order, so all
replicas stay identical as long as they start identical. An empty batch leaves
the queue unchanged. Explicit `ref_emb` and `ref_labels` are unsupported for
memory losses, and `enqueue_mask` is unsupported for ordinary losses; these
combinations raise `ValueError`.

The returned scalar is the unscaled global loss. Do not multiply it by the world
size again; DDP already averages gradients over ranks.

Example usage:
```python
from pytorch_metric_learning import losses
from pytorch_metric_learning.utils import distributed as pml_dist

loss_func = losses.ContrastiveLoss()
loss_func = pml_dist.DistributedLossWrapper(loss_func)

# in each process during training
loss = loss_func(embeddings, labels)
```

## DistributedMinerWrapper
```python
utils.distributed.DistributedMinerWrapper(miner, efficient=False)
```

**Parameters**:

* **miner**: The miner to wrap
* **efficient**: If your distributed loss function has ```efficient=True``` then you must also set the distributed miner's ```efficient``` to True.

In ```efficient=True``` mode the miner receives the process's own anchors and the
gathered reference batch, with self-pairs removed from the candidates before
mining. A process with no anchors gets empty indices. In ```efficient=False```
mode the miner sees the complete gathered batch.

Example usage:
```python
from pytorch_metric_learning import miners
from pytorch_metric_learning.utils import distributed as pml_dist

miner = miners.MultiSimilarityMiner()
miner = pml_dist.DistributedMinerWrapper(miner)

# in each process
tuples = miner(embeddings, labels)
# pass into a DistributedLossWrapper
loss = loss_func(embeddings, labels, indices_tuple)
```
