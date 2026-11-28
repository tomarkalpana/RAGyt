"""Small intent checks used to choose transcript retrieval strategies."""

import re


_OVERVIEW_PATTERNS = (
    r"\bwhat(?:'s|s| is) (?:this |the )?(?:video|clip) about\b",
    r"\bwhat (?:does|is) (?:this |the )?(?:video|clip) (?:mainly )?(?:discuss|cover|teach|explain)\b",
    r"\bgive me (?:a|an) (?:quick )?(?:summary|overview)\b",
    r"\bsummar(?:y|ies|ize|ise|ized|ised|izing|ising)\b",
    r"\boverview\b",
    r"\bmain (?:topics?|ideas?|themes?)\b",
)


def is_overview_question(question: str) -> bool:
    """Return whether a question asks for a whole-video summary or overview."""
    normalized = question.casefold().replace("’", "'")
    return any(re.search(pattern, normalized) for pattern in _OVERVIEW_PATTERNS)
