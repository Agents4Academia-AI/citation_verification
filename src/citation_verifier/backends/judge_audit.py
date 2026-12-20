"""Local records of the exact application prompts used for citation judgments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4


class JudgeAudit:
    def __init__(self, directory: str | Path | None, request: dict) -> None:
        self.path = Path(directory) / uuid4().hex if directory is not None else None
        if self.path is not None:
            self.path.mkdir(parents=True, mode=0o700)
            self.write("request.json", request)

    def write(self, name: str, value: dict) -> None:
        if self.path is None:
            return
        raw = json.dumps(value, ensure_ascii=False, indent=2).encode()
        with os.fdopen(os.open(self.path / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(raw)

    @staticmethod
    def evidence_hashes(payload: list[dict]) -> list[dict]:
        return [{"cite_key": item["cite_key"],
                 "claim_ids": [c["claim_id"] for c in item["claims"]],
                 "evidence_sha256": hashlib.sha256(item["evidence"].encode()).hexdigest()}
                for item in payload]
