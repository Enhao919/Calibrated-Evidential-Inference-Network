"""Exact sparse reference k-reciprocal ranking for a square distance matrix."""
import numpy as np
from .sparse_k_reciprocal import encode_graph, rank_neighbors

def partitioned_neighbors(distances, peak, top, chunk=256):
    """Keep reference ordering, including its tie order, without sorting every full column."""
    if top >= len(distances):
        return rank_neighbors(distances, peak, top, chunk)
    output = np.empty((len(distances), top), dtype=np.int32)
    for start in range(0, len(distances), chunk):
        stop = min(len(distances), start + chunk)
        divided = np.ascontiguousarray((distances[:, start:stop] / peak[start:stop]).T)
        ids = np.argpartition(divided, top, axis=1)[:, :top + 1]
        head = np.take_along_axis(divided, ids, axis=1)
        order = np.argsort(head, axis=1)
        values = np.take_along_axis(head, order, axis=1)
        nearest = np.take_along_axis(ids, order[:, :top], axis=1)
        tied = (values[:, 1:] == values[:, :-1]).any(axis=1)
        if tied.any():
            nearest[tied] = np.argsort(divided[tied], axis=1)[:, :top]
        output[start:stop] = nearest
    return output


def standard_rows(matrix, query_count, k1, k2, blend, verify=False):
    """Reference-equivalent reciprocal distances, including other query columns."""
    n = len(matrix)
    if matrix.shape != (n, n) or matrix.dtype != np.float32 or not 0 < query_count < n:
        raise ValueError("Expected square float32 distances and a nonempty query prefix")
    peak = matrix.max(axis=0)
    if not np.isfinite(peak).all() or (peak <= 0).any():
        raise ValueError("The global reciprocal graph needs finite positive normalization")
    width = max(k1 + 1, k2)
    near = partitioned_neighbors(matrix, peak, width)
    if verify and not np.array_equal(near, rank_neighbors(matrix, peak, width)):
        raise ValueError("Partitioned top-k failed reference ordering")
    row_graph = encode_graph(matrix, peak, near, k1, k2)
    keys = np.concatenate([part[0] for part in row_graph])
    values = np.concatenate([part[1] for part in row_graph])
    owners = np.repeat(np.arange(n, dtype=np.int32), [len(part[0]) for part in row_graph])
    by_key = np.argsort(keys, kind="stable")
    part_start = np.r_[0, np.bincount(keys, minlength=n).cumsum()]
    rows, weights = owners[by_key], values[by_key]
    distances = np.empty((query_count, n), dtype=np.float32)
    for query, (indices, vote) in enumerate(row_graph[:query_count]):
        shared = np.zeros(n, dtype=np.float16)
        for dest, weight in zip(indices, vote, strict=True):
            choices = slice(part_start[dest], part_start[dest + 1])
            outcome = rows[choices]
            shared[outcome] = shared[outcome] + np.minimum(weight, weights[choices])
        jaccard = 1 - shared / (2 - shared)
        appearance = (matrix[:, query] / peak[query]) * blend
        distances[query] = jaccard * (1 - blend) + appearance
    return distances

