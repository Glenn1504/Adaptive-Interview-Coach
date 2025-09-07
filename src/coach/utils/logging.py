from __future__ import annotations
import logging

_DEF_FMT = "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"

_def_handler = logging.StreamHandler()
_def_handler.setFormatter(logging.Formatter(_DEF_FMT))

logger = logging.getLogger("coach")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(_def_handler)