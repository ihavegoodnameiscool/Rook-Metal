"""Training-only margin for already verified ranking pairs, never a move prior."""
def mask(ds, y, legal):
    b, value, ids, history = ds[0], ds[4], ds[5], ds[14]
    win, rival = y[:, :1], y[:, 1:2]
    # Canonical board, mover is white. Exclude collapsed promotions and
    # en passant on either side, since the destination can be empty.
    def ordinary(move):
        src, dst = move // 64, move % 64
        pawn = b.gather(1, src) == 1
        occupied = b.gather(1, dst)
        ambiguous = pawn & ((dst >= 56) | ((occupied == 0) & (src % 8 != dst % 8)))
        return occupied, ~ambiguous
    first, precise = ordinary(win)
    other, supported = ordinary(rival)
    level = (value[:, None] >= .40) & (value[:, None] <= .60)
    early = (b != 0).sum(1, keepdim=True) > 20
    trusted = (history[:, :1] >= 20) & (history[:, 6:7] == 0) & (ds[8][:, 0, 11:12] == 0)
    return (legal & trusted & level & early & precise & supported &
            (win == ds[2][:, :1]) & (win > 0) & (rival > 0) &
            (ids == win).any(1, keepdim=True) & (first == 0) &
            (other >= 7) & (other <= 11))

def loss(ds, y, legal, margin):
    from torch.nn.functional import softplus
    # Raise separation by 0.25 logit only for qualifying pairs. Same 0.30
    # derivative bound. No additional loss on unlabelled moves.
    delta = .25 * mask(ds, y, legal).float()
    return .30 * (softplus(.5 + delta - margin) * legal).mean()
