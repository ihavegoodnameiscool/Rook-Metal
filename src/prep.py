"""Stream the Lichess evaluation dump from stdin and write training shards.

    curl -s https://database.lichess.org/lichess_db_eval.jsonl.zst \
      | zstd -dc | uv run prep.py --max 180000000

Per position we store the board, a soft policy over the (up to 5) Stockfish
multi-PV moves, and the side-to-move win probability.
"""

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

from board import encode_fen, fen_key, pv_wp_white, uci_to_idx

K = 5
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
POLICY_TAU = 0.02  # win-probability gap that costs a factor of e in target mass
EXCLUDE: set = set()


def puzzle_keys(path: str) -> set:
    import csv

    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def parse(lines):
    n = len(lines)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    pol_idx = np.full((n, K), 65535, np.uint16)
    pol_p = np.zeros((n, K), np.float16)
    value = np.zeros(n, np.float16)
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d["fen"]
        if fen_key(fen) in EXCLUDE or not d["evals"]:
            continue
        ev = max(d["evals"], key=lambda e: (e["depth"], len(e["pvs"])))
        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        for pv in ev["pvs"][:K]:
            if not pv.get("line"):
                continue
            wp = pv_wp_white(pv)
            mv = pv["line"].split()[0]
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))
        if not moves:
            continue
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        boards[j] = b
        aux[j] = (c, e)
        for k, (m, x) in enumerate(zip(moves, w)):
            pol_idx[j, k] = m
            pol_p[j, k] = x / s
        value[j] = wps[0]
        j += 1
    return boards[:j], aux[:j], pol_idx[:j], pol_p[:j], value[:j]


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def save(out, name, parts):
    cat = [np.concatenate(x) for x in zip(*parts)]
    np.savez(os.path.join(out, name), boards=cat[0], aux=cat[1], pol_idx=cat[2], pol_p=cat[3], value=cat[4])


