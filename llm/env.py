"""Minimal .env loader (KEY=VALUE lines) so scripts see the same config."""
from __future__ import annotations

import os


def load_env(*paths):
    tried = []
    for p in paths or ("/root/tagc/.env", "/root/.env"):
        if not os.path.exists(p):
            continue
        tried.append(p)
        for line in open(p, "r", encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().replace("export ", "")
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    return tried
