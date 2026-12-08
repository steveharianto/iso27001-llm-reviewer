from functools import lru_cache
import re
from typing import Dict, List, Literal, Optional, Tuple

import yaml

from .config import CONTROLS_PATH

RoutingMethod = Literal["explicit", "regex_id", "keyword", "unscoped"]

DEFAULT_AUDIT_CONTROL_IDS: List[str] = [
    "A.5.1",
    "A.5.15",
    "A.5.24",
    "A.6.3",
    "A.7.1",
    "A.8.5",
    "A.8.13",
    "A.8.24",
]

_CONTROL_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])A\.([5-8])(?:\.(\d{1,2}))?(?![A-Za-z0-9\.])",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def load_controls() -> List[dict]:
    """Load and cache ISO/IEC 27001:2022 Annex A controls from YAML."""
    with open(CONTROLS_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    return data


def _normalize_control_id(control_id: str) -> str:
    cleaned = control_id.strip().upper()
    match = re.fullmatch(r"A\.([5-8])(?:\.0*(\d{1,2}))?", cleaned)
    if not match:
        return cleaned
    theme_num = match.group(1)
    sub_num = match.group(2)
    if sub_num is not None:
        return f"A.{theme_num}.{int(sub_num)}"
    return f"A.{theme_num}"


@lru_cache(maxsize=1)
def _controls_index() -> Dict[str, dict]:
    return {c["id"].upper(): c for c in load_controls()}


def get_control(control_id: str) -> Optional[dict]:
    """Look up a control or theme by normalized ID (case-insensitive)."""
    if not control_id or not control_id.strip():
        return None
    normalized = _normalize_control_id(control_id)
    return _controls_index().get(normalized.upper())


def list_controls(
    theme: Optional[str] = None, include_themes: bool = True
) -> List[dict]:
    """List controls from the catalog, optionally filtered by theme (e.g., A.5)."""
    controls = load_controls()
    normalized_theme = _normalize_control_id(theme) if theme else None

    result: List[dict] = []
    for ctrl in controls:
        if not include_themes and ctrl.get("is_theme", False):
            continue
        if normalized_theme and ctrl.get("theme", "").upper() != normalized_theme:
            continue
        result.append(ctrl)
    return result


def _score_keyword_match(question_lower: str, ctrl: dict) -> int:
    score = 0
    title = (ctrl.get("title") or "").strip().lower()
    if title and re.search(rf"\b{re.escape(title)}\b", question_lower):
        score += 100 + len(title.split()) * 10

    for kw in ctrl.get("keywords", []) or []:
        kw_clean = kw.strip().lower()
        if not kw_clean:
            continue
        if re.search(rf"\b{re.escape(kw_clean)}\b", question_lower):
            word_count = len(kw_clean.split())
            score += 20 + word_count * 10
    return score


def route_control(
    question: str, explicit_control_id: Optional[str] = None
) -> Tuple[Optional[dict], RoutingMethod]:
    """Deterministically route a query to an ISO 27001:2022 control or theme.

    Priority order:
      1. Explicit control_id (raises ValueError if unknown)
      2. Regex control-ID extraction (specific sub-controls preferred over themes)
      3. Deterministic keyword/title boundary matching
      4. Unscoped fallback
    """
    if explicit_control_id is not None and explicit_control_id.strip():
        ctrl = get_control(explicit_control_id)
        if ctrl is None:
            raise ValueError(
                f"Unknown ISO 27001 control ID: {explicit_control_id.strip()}"
            )
        return ctrl, "explicit"

    text = (question or "").strip()
    if not text:
        return None, "unscoped"

    # 2. Regex extraction
    matches: List[Tuple[bool, int, dict]] = []
    for idx, m in enumerate(_CONTROL_ID_PATTERN.finditer(text)):
        theme_num = m.group(1)
        sub_num = m.group(2)
        candidate_id = (
            f"A.{theme_num}.{int(sub_num)}" if sub_num is not None else f"A.{theme_num}"
        )
        ctrl = get_control(candidate_id)
        if ctrl is not None:
            is_subcontrol = sub_num is not None
            matches.append((not is_subcontrol, idx, ctrl))

    if matches:
        # Prefer specific sub-controls (False < True), then earliest occurrence
        matches.sort(key=lambda item: (item[0], item[1]))
        return matches[0][2], "regex_id"

    # 3. Deterministic keyword matching
    question_lower = text.lower()
    best_ctrl: Optional[dict] = None
    best_rank: Tuple[int, int] = (0, 0)

    for ctrl in load_controls():
        score = _score_keyword_match(question_lower, ctrl)
        if score <= 0:
            continue
        specificity = 1 if not ctrl.get("is_theme", False) else 0
        rank = (score, specificity)
        if rank > best_rank:
            best_rank = rank
            best_ctrl = ctrl

    if best_ctrl is not None:
        return best_ctrl, "keyword"

    return None, "unscoped"


def detect_control(question: str) -> Optional[str]:
    """Return the routed ISO 27001 control ID for a question, if any."""
    ctrl, _ = route_control(question)
    return ctrl["id"] if ctrl else None
