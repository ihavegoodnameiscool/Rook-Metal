"""Batched move selection with legal-move masking (no search)."""

import chess
import torch
import numpy as np

from board import encode_fen, uci_to_idx


def encode_boards(boards: list[chess.Board]):
    enc = [encode_fen(b.fen()) for b in boards]
    pieces = np.stack([e[0] for e in enc]).astype(np.int32)
    aux = np.array([(e[1], e[2]) for e in enc], dtype=np.int32)
    return pieces, aux, [e[3] for e in enc]


def legal_moves(board: chess.Board, flip: bool):
    """(idx, move) pairs; under-promotions share the queen's from/to slot, so they are dropped."""
    out = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != chess.QUEEN:
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


class Engine:
    def __init__(self, model, batch: int = 512):
        self.model = model
        self.batch = batch

    def logits(self, boards: list[chess.Board]):
        pieces, aux, flips = encode_boards(boards)
        pol, val = [], []
        for i in range(0, len(boards), self.batch):
            p, v = self.model(torch.as_tensor(pieces[i : i + self.batch]), torch.as_tensor(aux[i : i + self.batch]))
            pol.append(p.detach().cpu().numpy())
            val.append(v.sigmoid().detach().cpu().numpy())
        return np.concatenate(pol), np.concatenate(val), flips

    def best_moves(self, boards: list[chess.Board], temperature: float = 0.0, rng=None):
        if not boards:
            return []
        pol, val, flips = self.logits(boards)
        out = []
        for b, logits, v, flip in zip(boards, pol, val, flips):
            legal = legal_moves(b, flip)
            scores = logits[[i for i, _ in legal]]
            if temperature > 0:
                p = np.exp((scores - scores.max()) / temperature)
                k = (rng or np.random).choice(len(legal), p=p / p.sum())
            else:
                k = int(scores.argmax())
            out.append(legal[k][1])
        return out


def puzzle_accuracy(engine: Engine, path: str = "data/puzzles.csv", limit: int | None = None, output=None, failures=None):
    """DeepMind's protocol: Moves[0] is the opponent's move, the model plays every odd ply and
    must match the solution exactly, except that any mating move also counts as solved."""
    import csv

    with open(path) as f:
        rows = list(csv.DictReader(f))[:limit]
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    failed = [0] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        for i, mv in zip(need, engine.best_moves([boards[i] for i in need]), strict=True):
            if mv.uci() != moves[i][ply]:
                boards[i].push(mv)
                solved[i] = boards[i].is_checkmate()
                if not solved[i]:
                    failed[i] = 1 + ply // 2
            else:
                boards[i].push(mv)
        ply += 1
    ratings = np.array([int(r["Rating"]) for r in rows])
    solved = np.array(solved, dtype=bool)
    if output is not None:
        from recipe import write
        write(output,solved.astype(int).tolist())
    if failures is not None:
        from recipe import write
        if not np.array_equal(np.array(failed)==0, solved):raise ValueError('Inconsistent failure index')
        write(failures,failed)
    bands = {}
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            bands[f"{lo}-{lo + 399}"] = (float(solved[m].mean()), int(m.sum()))
    return float(solved.mean()), bands
