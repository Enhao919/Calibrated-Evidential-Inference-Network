"""Evaluate all MSMT17 gallery images using the archived retrieval formula."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from temporal import FRAME_UNIT, metadata


GRAPH = (20, 6, .3)
CHUNK = 160
NEIGHBORS = (64, 32)


def two_scores_fit_in_memory(matrix_bytes):
    # Each of the two GPU slots can also hold feature and query-gallery arrays.
    room = 2 * (matrix_bytes + 16 * 1024**3)
    with open('/proc/meminfo', encoding='ascii') as stats:
        for line in stats:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024 >= room
    return False


class Ranking:
    def __init__(self, device, scratch):
        self.device = device
        self.work = TemporaryDirectory(dir=scratch, prefix='distances-')
        self.counter = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.work.cleanup()

    @torch.inference_mode()
    def appearance_distance(self, rgb, device, chunk_size=CHUNK):
        if device != self.device:
            raise ValueError('Appearance changed to a different scoring device')
        fg = F.normalize(rgb['foreground'].to(device=device, dtype=torch.float32), dim=-1)
        parts = F.normalize(rgb['parts'].to(device=device, dtype=torch.float32), dim=-1)
        visibility = rgb['visibility'].to(device=device, dtype=torch.float32)
        count = len(fg)
        if count < 35_000 or two_scores_fit_in_memory(count * count * 4):
            result = np.empty((count, count), dtype=np.float32)
        else:
            self.counter += 1
            result = np.memmap(Path(self.work.name) / f'native{self.counter}.bin', mode='w+',
                               shape=(count, count), dtype=np.float32)
        if count >= 35_000:
            print('MSMT_DISTANCE_BUFFER', 'disk' if isinstance(result, np.memmap) else 'ram', count, flush=True)
        fg_square = fg.square().sum(-1)
        part_square = parts.square().sum(-1)
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            line = slice(start, end)
            foreground = (fg_square[line, None] + fg_square[None] - (2 * fg[line]) @ fg.T).clamp_min_(0).sqrt_()
            total = torch.zeros_like(foreground)
            mass = torch.zeros_like(foreground)
            for i in range(parts.shape[1]):
                weights = visibility[line, i, None] * visibility[None, :, i]
                distance = (part_square[line, i, None] + part_square[None, :, i]
                            - (2 * parts[line, i]) @ parts[:, i].T).clamp_min_(0).sqrt_()
                total += weights * distance
                mass += weights
            block = torch.where(mass > 1e-6, (total + foreground) / (mass + 1), foreground)
            block[torch.arange(end-start, device=device), torch.arange(start, end, device=device)] = 0
            result[line] = block.cpu().numpy()
            if count > 35_000 and (end == count or end // 12_000 > start // 12_000):
                print('MSMT_APPEARANCE_DISTANCES', end, '/', count, flush=True)
        # Scoring reads this private mapping in the same process. The scratch
        # file is discarded afterward and does not need synchronous writeback.
        return result

    def add_time(self, native, rows, dataset, penalty, strength=.25):
        if dataset != 'msmt17':
            raise ValueError(dataset)
        timed = TimedIndex(native, rows, penalty, strength)
        if len(native) > 35_000:
            return timed
        result = np.empty_like(native)
        for start in range(0, len(rows), CHUNK):
            end = min(start + CHUNK, len(rows))
            result[start:end] = timed.block(start, end, self.device, transpose=False).cpu().numpy()
        return result

    @torch.inference_mode()
    def reciprocal(self, native, nq):
        from reid3d.sparse_k_reciprocal import encode_graph

        n = len(native)
        k1, k2, blend = GRAPH
        nearby = np.empty((n, k1+1), dtype=np.int32)
        peaks = np.empty(n, dtype=np.float32)
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            block = column_block(native, start, end, self.device)
            peak = block.amax(1)
            if not bool(torch.isfinite(peak).all() and (peak > 0).all()):
                raise ValueError('The full reciprocal graph requires finite, positive column maxima')
            block /= peak[:, None]
            values, positions = torch.topk(block, k1+2, largest=False, sorted=True, dim=1)
            ties = torch.nonzero((values[:, 1:] == values[:, :-1]).any(1), as_tuple=False).flatten()
            items = positions[:, :k1+1].cpu().numpy().astype(np.int32)
            if len(ties):
                items[ties.cpu().numpy()] = np.argsort(block[ties].cpu().numpy(), axis=1)[:, :k1+1]
            nearby[start:end] = items
            peaks[start:end] = peak.cpu().numpy()
            if n > 35_000 and (end == n or end // 20_000 > start // 20_000):
                print('MSMT_GRAPH_COLUMNS', end, '/', n, flush=True)
        encoding = encode_graph(native, peaks, nearby, k1, k2)
        nodes = np.concatenate([item[0] for item in encoding])
        weights = np.concatenate([item[1] for item in encoding])
        owners = np.repeat(np.arange(n, dtype=np.int32), [len(item[0]) for item in encoding])
        order = np.argsort(nodes, kind='stable')
        bins = np.r_[0, np.bincount(nodes, minlength=n).cumsum()]
        owners, weights = owners[order], weights[order]
        result = np.empty((nq, n-nq), dtype=np.float32)
        for q, (node, w) in enumerate(encoding[:nq]):
            overlap = np.zeros(n, dtype=np.float16)
            for item, weight in zip(node, w, strict=True):
                where = slice(bins[item], bins[item+1])
                other = owners[where]
                overlap[other] = overlap[other] + np.minimum(weight, weights[where])
            relevant = overlap[nq:]
            jaccard = 1 - relevant / (2 - relevant)
            result[q] = jaccard * (1 - blend) + (native[nq:, q] / peaks[q]) * blend
        return result, peaks[:nq]

    def make_graph_inputs(self, native, rows, dataset, penalty, nq):
        from reid3d.ranking import candidate_indices

        if dataset != 'msmt17':
            raise ValueError(dataset)
        time = TimedIndex(native, rows, penalty, .25)
        cameras = np.array([row.cam for row in rows], dtype=np.int32)
        arms = {}
        image_rr, _ = self.reciprocal(native, nq)
        image_selected = candidate_indices(native[:nq, nq:], image_rr, cameras)
        del image_rr
        rr, peak = self.reciprocal(time, nq)
        raw = np.empty_like(rr)
        for start in range(0, nq, CHUNK):
            end = min(start + CHUNK, nq)
            raw[start:end] = time.block(start, end, self.device, transpose=False)[:, nq:].cpu().numpy()
        time_selected = candidate_indices(raw, rr, cameras)
        codes = np.union1d(image_selected, time_selected)
        if not len(codes):
            raise ValueError('The full retrieval graph has no cross-camera candidates')
        q, g = np.divmod(codes, raw.shape[1])
        arms['time'] = dict(raw=raw, reranked=rr, selected=time_selected, peak=peak,
                            projection=np.searchsorted(codes, time_selected))
        arms['image'] = dict(selected=image_selected, projection=np.searchsorted(codes, image_selected))
        return arms, np.column_stack((q, g + nq))


def column_block(distances, start, end, device):
    if isinstance(distances, TimedIndex):
        return distances.block(start, end, device, transpose=True)
    return torch.from_numpy(np.ascontiguousarray(distances[:, start:end].T)).to(device, copy=True)


class TimedIndex:
    def __init__(self, native, rows, penalty, strength):
        self.native = native
        self.cam, self.session, self.frame = metadata(rows)
        self.penalty = penalty
        self.strength = np.float32(strength)
        self.positions = np.arange(len(native))
        self._cuda = None

    def __len__(self):
        return len(self.native)

    def __getitem__(self, key):
        left, right = key
        d = self.frame[right] - self.frame[left]
        origin = self.penalty.shape[-1] // 2
        index = (np.rint(d / FRAME_UNIT).astype(np.int32) + origin).clip(0, 2*origin)
        p = self.penalty[self.cam[left], self.cam[right], index]
        p = np.where(self.session[left] == self.session[right], p, np.float32(.5))
        p = np.where(self.positions[left] == self.positions[right], np.float32(0), p)
        return self.native[key] + p * self.strength

    @torch.inference_mode()
    def block(self, start, end, device, *, transpose):
        if self._cuda is None:
            self._cuda = [torch.as_tensor(values, device=device) for values in
                          (self.cam, self.session, self.frame, self.penalty)]
        cam, session, frame, penalty = self._cuda
        subset = slice(start, end)
        pairs = torch.from_numpy(np.ascontiguousarray(
            self.native[:, subset].T if transpose else self.native[subset])).to(device, copy=True)
        delta = frame[None, :] - frame[subset, None]
        sign = -1 if transpose else 1
        origin = penalty.shape[-1] // 2
        position = (sign * torch.div(delta, FRAME_UNIT, rounding_mode='trunc') + origin).clamp_(0, 2*origin)
        a, b = cam[subset, None], cam[None, :]
        value = penalty[b, a, position] if transpose else penalty[a, b, position]
        value = torch.where(session[subset, None] == session[None, :], value, .5)
        pairs += value * float(self.strength)
        pairs[torch.arange(end-start, device=device), torch.arange(start, end, device=device)] = 0
        return pairs


def correct(timer, correction, blend=GRAPH[2]):
    shape = timer['raw'].shape
    q, g = np.divmod(timer['selected'], shape[1])
    base = timer['raw'][q, g]
    updated = np.maximum(base + correction[timer['projection']], 0)
    timer['raw'][q, g] = updated
    timer['reranked'][q, g] += blend * (updated - base) / timer['peak'][q]
    return timer['raw'], timer['reranked']


@torch.inference_mode()
def assess(distance, rows, nq, device):
    ids = torch.tensor([row.pid for row in rows], device=device)
    cameras = torch.tensor([row.cam for row in rows], device=device)
    values = torch.empty((nq, 4), dtype=torch.float64, device=device)
    result = torch.empty((nq,), dtype=torch.bool, device=device)
    for start in range(0, nq, 48):
        end = min(start + 48, nq)
        matrix = torch.from_numpy(distance[start:end]).to(device)
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError('Nonfinite MSMT17 retrieval distances')
        order = matrix.argsort(dim=1, stable=True)
        target = ids[nq:][order]
        same = target == ids[start:end, None]
        keep = (target != -1) & ~(same & (cameras[nq:][order] == cameras[start:end, None]))
        correct = same & keep
        hits = correct.sum(1)
        effective_rank = keep.cumsum(1)
        ap = ((correct.cumsum(1) / effective_rank.clamp_min(1).double()) * correct).sum(1) / hits.clamp_min(1)
        first = torch.where(correct, effective_rank, len(rows) + 1).amin(1)
        values[start:end] = torch.column_stack((first.eq(1), ap, first.le(5), first.le(10)))
        result[start:end] = hits > 0
    means = values[result].mean(0).tolist()
    used = int(result.sum())
    if not used:
        raise ValueError('No valid cross-camera query')
    return dict(zip(('rank1', 'mAP', 'rank5', 'rank10'), means, strict=True),
                valid_queries=used, skipped_queries=nq-used)
