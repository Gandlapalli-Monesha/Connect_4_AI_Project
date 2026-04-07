"""
Connect Four AI — Python Backend
FastAPI + Minimax with Alpha-Beta Pruning

Run:
    pip install fastapi uvicorn
    python server.py

Then open http://localhost:8081 in your browser — no need to open index.html manually.
"""

import time
import random
import logging
from pathlib import Path
from typing import List
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, field_validator
import uvicorn

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("connect4")

# ─── Constants ────────────────────────────────────────────────────────────────
ROWS, COLS = 6, 7
PLAYER, AI = 1, 2
MOVE_ORDER = [3, 2, 4, 1, 5, 0, 6]
TIME_LIMIT = 1.4

# ─── Zobrist hashing ──────────────────────────────────────────────────────────
_rng = random.Random(0xC4A1)
ZOBRIST: List[List[int]] = [
    [_rng.getrandbits(64) for _ in range(3)]
    for _ in range(ROWS * COLS)
]

def compute_hash(board: List[List[int]]) -> int:
    h = 0
    for r in range(ROWS):
        for c in range(COLS):
            if board[r][c]:
                h ^= ZOBRIST[r * COLS + c][board[r][c]]
    return h

# ─── Transposition table ──────────────────────────────────────────────────────
_ttable: dict = {}

# ─── Board helpers ────────────────────────────────────────────────────────────
def is_valid(board, col):
    return 0 <= col < COLS and board[0][col] == 0

def drop_row(board, col):
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == 0:
            return r
    return -1

def is_draw(board):
    return all(board[0][c] != 0 for c in range(COLS))

# ─── Win detection ────────────────────────────────────────────────────────────
def check_win(board, p):
    for r in range(ROWS):
        for c in range(COLS - 3):
            if board[r][c]==p and board[r][c+1]==p and board[r][c+2]==p and board[r][c+3]==p:
                return True
    for c in range(COLS):
        for r in range(ROWS - 3):
            if board[r][c]==p and board[r+1][c]==p and board[r+2][c]==p and board[r+3][c]==p:
                return True
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            if board[r][c]==p and board[r+1][c+1]==p and board[r+2][c+2]==p and board[r+3][c+3]==p:
                return True
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            if board[r][c]==p and board[r-1][c+1]==p and board[r-2][c+2]==p and board[r-3][c+3]==p:
                return True
    return False

# ─── Heuristic ────────────────────────────────────────────────────────────────
def _all_windows(board):
    for r in range(ROWS):
        for c in range(COLS - 3):
            yield (board[r][c], board[r][c+1], board[r][c+2], board[r][c+3])
    for c in range(COLS):
        for r in range(ROWS - 3):
            yield (board[r][c], board[r+1][c], board[r+2][c], board[r+3][c])
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            yield (board[r][c], board[r+1][c+1], board[r+2][c+2], board[r+3][c+3])
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            yield (board[r][c], board[r-1][c+1], board[r-2][c+2], board[r-3][c+3])

def _score_window(window, piece, w3, w2):
    p = window.count(piece)
    e = window.count(0)
    if p + e < 4: return 0
    if p == 4: return 10_000
    if p == 3 and e == 1: return w3
    if p == 2 and e == 2: return w2
    return 0

def evaluate(board):
    score = 0
    for r in range(ROWS):
        if board[r][3] == AI:     score += 6
        if board[r][3] == PLAYER: score -= 5
    for w in _all_windows(board):
        score += _score_window(w, AI,     w3=50, w2=10)
        score -= _score_window(w, PLAYER, w3=80, w2=12)
    return score

# ─── Minimax ──────────────────────────────────────────────────────────────────
def minimax(board, depth, maximising, alpha, beta, node_count, current_hash, deadline):
    if time.monotonic() > deadline:
        return 0

    node_count[0] += 1

    cached = _ttable.get(current_hash)
    if cached and cached[1] >= depth:
        s, d, flag = cached
        if flag == 0: return s
        if flag == 1: alpha = max(alpha, s)
        if flag == 2: beta  = min(beta,  s)
        if alpha >= beta: return s

    if check_win(board, AI):     return  100_000 + depth
    if check_win(board, PLAYER): return -100_000 - depth
    if is_draw(board) or depth == 0:
        return evaluate(board)

    alpha_orig = alpha
    best = -10**9 if maximising else 10**9

    for col in MOVE_ORDER:
        if not is_valid(board, col): continue
        row = drop_row(board, col)
        piece = AI if maximising else PLAYER
        board[row][col] = piece
        new_hash = current_hash ^ ZOBRIST[row * COLS + col][piece]
        score = minimax(board, depth - 1, not maximising, alpha, beta, node_count, new_hash, deadline)
        board[row][col] = 0

        if time.monotonic() > deadline: return 0

        if maximising:
            if score > best: best = score
            alpha = max(alpha, best)
        else:
            if score < best: best = score
            beta = min(beta, best)
        if beta <= alpha: break

    flag = 2 if best <= alpha_orig else (1 if best >= beta else 0)
    _ttable[current_hash] = (best, depth, flag)
    return best

# ─── Root search ──────────────────────────────────────────────────────────────
def find_best_move(board, max_depth):
    start    = time.monotonic()
    deadline = start + TIME_LIMIT
    nodes    = [0]

    for col in MOVE_ORDER:
        if not is_valid(board, col): continue
        row = drop_row(board, col)
        board[row][col] = AI
        wins = check_win(board, AI)
        board[row][col] = 0
        if wins:
            log.info("Immediate win → col %d", col)
            return {"col": col, "nodes": 1, "depthReached": 1, "timeMs": 0}

    for col in MOVE_ORDER:
        if not is_valid(board, col): continue
        row = drop_row(board, col)
        board[row][col] = PLAYER
        threat = check_win(board, PLAYER)
        board[row][col] = 0
        if threat:
            log.info("Blocking player → col %d", col)
            return {"col": col, "nodes": 1, "depthReached": 1, "timeMs": 0}

    current_hash = compute_hash(board)
    best_col, depth_reached = 3, 0

    for depth in range(1, max_depth + 1):
        if time.monotonic() > deadline * 0.8: break

        best_score, best_col_d, timed_out = -10**9, 3, False
        for col in MOVE_ORDER:
            if not is_valid(board, col): continue
            row = drop_row(board, col)
            board[row][col] = AI
            new_hash = current_hash ^ ZOBRIST[row * COLS + col][AI]
            score = minimax(board, depth - 1, False, -10**9, 10**9, nodes, new_hash, deadline)
            board[row][col] = 0
            if time.monotonic() > deadline: timed_out = True; break
            if score > best_score: best_score = score; best_col_d = col

        if timed_out: break
        best_col, depth_reached = best_col_d, depth

    elapsed = int((time.monotonic() - start) * 1000)
    log.info("AI → col=%d  depth=%d  nodes=%d  time=%dms", best_col, depth_reached, nodes[0], elapsed)
    return {"col": best_col, "nodes": nodes[0], "depthReached": depth_reached, "timeMs": elapsed}

# ─── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Connect Four AI", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class MoveRequest(BaseModel):
    board: List[List[int]]
    depth: int = 5

    @field_validator("board")
    @classmethod
    def validate_board(cls, v):
        if len(v) != ROWS:
            raise ValueError(f"Board must have {ROWS} rows")
        for row in v:
            if len(row) != COLS:
                raise ValueError(f"Each row must have {COLS} columns")
            for cell in row:
                if cell not in (0, 1, 2):
                    raise ValueError("Cell values must be 0, 1, or 2")
        return v

    @field_validator("depth")
    @classmethod
    def validate_depth(cls, v):
        return v if 1 <= v <= 10 else 5

# ─── Serve the HTML frontend at root ─────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    """Serve index.html so the browser never uses file:// (which blocks fetch)."""
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found — put it next to server.py</h2>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))

@app.post("/move")
def get_move(req: MoveRequest):
    board = [row[:] for row in req.board]
    return find_best_move(board, req.depth)

@app.get("/move/health")
def health():
    return "OK"

# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  Connect Four AI")
    print("  ─────────────────────────────────────────")
    print("  Open this in Chrome:  http://localhost:8081")
    print("  (Don't open index.html directly — use the link above)")
    print("  Press Ctrl+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=8081, log_level="warning")
