---
name: splitting-jsonl-file
description: Splits a large jsonl file into several smaller files (500 lines by default, also can specify another number). Use when a jsonl file is larger than 10MB or larger than 5000 lines.
---

# Splitting JSONL File

Split large JSONL datasets into manageable parts.


### Usage

**Default (500 lines per file):**
```bash
python ./scripts/split_jsonl.py data.jsonl
```

**Custom line count:**
```bash
python ./scripts/split_jsonl.py data.jsonl --lines 2000
```