"""Rook-style width grouping for independent variable-length examples."""
import torch


def bucketed_mean(x, lengths, encode, *, widths=(32, 64, 128)):
    """Pool token representations while skipping unnecessary padded work.

    x has shape [batch, time, ...]. lengths is a CPU vector. The callback
    receives a cropped group and a boolean [group, time] mask, True for
    real tokens. Return [group, time, channels]. All results are restored
    to original order, including rows longer than the last width.
    """
    if x.ndim < 2 or not len(x):
        raise ValueError("Need a nonempty batch with a sequence axis")
    lengths = torch.as_tensor(lengths)
    if (lengths.device.type != "cpu" or lengths.shape != (len(x),)
            or lengths.dtype not in (torch.int32, torch.int64)
            or lengths.min() < 1 or lengths.max() > x.size(1)):
        raise ValueError("Use one CPU integer length in [1, time] per example")
    if any(type(w) is not int or w <= 0 for w in widths):
        raise ValueError("Widths must be positive integers")
    groups, indices = [], []
    prev = 0
    for width in sorted({min(w, x.size(1)) for w in widths} | {x.size(1)}):
        rows = torch.where((lengths > prev) & (lengths <= width))[0]
        prev = width
        if not len(rows):
            continue
        ids = rows.to(x.device)
        size = lengths[rows].to(x.device)
        valid = torch.arange(width, device=x.device)[None, :] < size[:, None]
        features = encode(x[:, :width].index_select(0, ids), valid)
        if features.ndim != 3 or features.shape[:2] != valid.shape:
            raise ValueError("Encoder must return [group, time, channels]")
        groups.append(features.masked_fill(~valid[..., None], 0).sum(1)
                      / size[:, None])
        indices.append(ids)
    return torch.cat(groups).index_select(0, torch.cat(indices).argsort())
