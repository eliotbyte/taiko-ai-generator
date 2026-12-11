# v0.9 event-based chart pipeline

Normal only: output vocabulary is `BOS, EOS, GAP_0..63, DON, KA`; REST is encoded
only by `GAP`, never predicted as a class. This removes the 79% REST loss prior
that drives v0.8 frame collapse. Long rests use several GAP tokens.

Audio remains on the 16th-note grid, but each memory position is a 9-slot
(`±4`) mel/onset context window via same-padded Conv1d. Features add sin/cos
beat phase, bar phase and local BPM derived from adjacent grid times. A 4-layer,
d=256 event Transformer decoder cross-attends to all song memory; event sequence
cap 1024 keeps VRAM at or below v0.8's 2048-slot target decoding.

Train uses token CE (report GAP CE and DON/KA CE separately), grammar-masked
generation, and no REST weight. Evaluate timing onset P/R/F1 at ±1 slot and
matched type macro-F1; also density error, KA ratio, alternation, gap/type
entropy, unique bars, top-bar %, syncopation and existing boredom score. Golden
holdout stays evaluation-only. A checkpoint with low CE but zero-KA/one-bar
collapse is rejected.

Pipeline: `v09_dataset` groups existing Normal chunk cache into songs and emits
events plus BPM features; `v09_model` encodes local audio context and decodes
events; `train_v09` supports `--max-batches` smoke; `pipeline_v09` decodes events
to TJA slots. v0.8 is untouched.
