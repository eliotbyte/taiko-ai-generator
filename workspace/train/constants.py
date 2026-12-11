"""Shared enums for chart-slot training."""

from __future__ import annotations

# REST + 12 unified note types (training_plan §1.4)
NOTE_CLASSES: tuple[str, ...] = (
    "REST",
    "DON",
    "KA",
    "DON_BIG",
    "KA_BIG",
    "ROLL_START",
    "ROLL_BIG_START",
    "BALLOON_START",
    "ROLL_END",
    "BALLOON_BIG_START",
    "DON_2P",
    "KA_2P",
    "HIDDEN",
)

NOTE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(NOTE_CLASSES)}
N_NOTE_CLASSES = len(NOTE_CLASSES)

# v0.1 experiment: REST | DON | KA on Normal only
V01_NOTE_CLASSES: tuple[str, ...] = ("REST", "DON", "KA")
N_V01_CLASSES = len(V01_NOTE_CLASSES)
V01_STAGE = "Normal"

# Common scroll multipliers in ESE charts
SCROLL_BUCKETS: tuple[float, ...] = (
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    4.0,
)

N_SCROLL_BUCKETS = len(SCROLL_BUCKETS)

BEATS_PER_CHUNK = 8
SUBDIV_PER_BEAT = 4
SLOTS_PER_CHUNK = BEATS_PER_CHUNK * SUBDIV_PER_BEAT  # 32 @ 16th-note grid

# v0.3 song context: past-chunk conditioning + GRU + overlap stitch at inference
OVERLAP_BEATS = 4
CHUNK_STRIDE_BEATS = BEATS_PER_CHUNK - OVERLAP_BEATS  # 4 → 50% overlap
OVERLAP_SLOTS = OVERLAP_BEATS * SUBDIV_PER_BEAT  # 16
RECURRENT_HIDDEN = 256
CONTEXT_SEQ_LEN = 8  # TBPTT unroll during training

# v0.4 AR event tokens (gap + type pairs, full Normal notation)
V04_TOK_PAD = 0
V04_TOK_BOS = 1
V04_TOK_EOS = 2
V04_TOK_DON = 3
V04_TOK_KA = 4
V04_TOK_DON_BIG = 5
V04_TOK_KA_BIG = 6
V04_TOK_ROLL_START = 7
V04_TOK_ROLL_BIG = 8
V04_TOK_ROLL_END = 9
V04_TOK_BALLOON = 10
V04_TOK_GAP_BASE = 11  # GAP_0 .. GAP_31
V04_MAX_GAP = 32
V04_VOCAB_SIZE = V04_TOK_GAP_BASE + V04_MAX_GAP  # 43
V04_TYPE_TOKENS: tuple[int, ...] = (
    V04_TOK_DON,
    V04_TOK_KA,
    V04_TOK_DON_BIG,
    V04_TOK_KA_BIG,
    V04_TOK_ROLL_START,
    V04_TOK_ROLL_BIG,
    V04_TOK_ROLL_END,
    V04_TOK_BALLOON,
)
V04_MAX_AUDIO_SLOTS = 2048
V04_MAX_SEQ_LEN = 2048
V04_D_MODEL = 256
V04_N_LAYERS = 4
V04_N_HEADS = 4

# M1 default overfit target (short, constant BPM, multi-type Easy)
DEFAULT_SONG_ID = "02 Anime/S・M・I・L・E"

# Cascade stages Easy → Oni
STAGES: tuple[str, ...] = ("Easy", "Normal", "Hard", "Oni")
STAGE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(STAGES)}
N_STAGES = len(STAGES)
PRIOR_STAGE: dict[str, str | None] = {
    "Easy": None,
    "Normal": "Easy",
    "Hard": "Normal",
    "Oni": "Hard",
}
PRIOR_STAGE_IDX: dict[int, int | None] = {
    0: None,
    1: 0,
    2: 1,
    3: 2,
}

N_SECTIONS = 7
STYLE_DIM = 32

# GPU defaults for RTX 4080 16GB — model is tiny; feed GPU via large batch + RAM cache
DEFAULT_BATCH_SIZE = 4096
DEFAULT_NUM_WORKERS = 4
DEFAULT_PREFETCH_FACTOR = 4
DEFAULT_MAX_VRAM_GB = 14.0
# Prefer host-RAM chunk cache over per-step mmap (mmap + workers was hang-prone / slow)
DEFAULT_STORAGE = "ram"
