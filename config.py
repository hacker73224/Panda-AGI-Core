import os, shutil
from pathlib import Path
HOME=Path.home()
ROOT=Path(__file__).resolve().parent
DRIVE=Path(os.environ.get("PANDA_V8_DRIVE", str(HOME))).expanduser().resolve()
STORE=DRIVE/"Panda-V8"
TEACHER=STORE/"models/Qwen2.5-7B-4bit"
DATA=STORE/"datasets/v8_examples.jsonl"
ATTEMPTS=STORE/"logs/v8_attempts.jsonl"
TOK=STORE/"datasets/v8_tokenizer.model"
CHECK=STORE/"checkpoints/student_v8"
LOG=STORE/"logs/student_v8.jsonl"
def guard(min_external=8,min_internal=8):
    if not DRIVE.is_dir(): raise RuntimeError(f"Storage directory unavailable: {DRIVE}")
    for path,minimum in [(DRIVE,min_external),(HOME,min_internal)]:
        free=shutil.disk_usage(path).free/1024**3
        if free<minimum: raise RuntimeError(f"Low free disk space at {path}: {free:.1f} GiB (need {minimum})")
    for p in [DATA.parent,CHECK,LOG.parent]: p.mkdir(parents=True,exist_ok=True)
