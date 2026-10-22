"""T-unit features from the spaCy dependency parse."""

from ..utils.nlp_setup import get_nlp


def _extract_t_units(text: str) -> tuple:
    """T-unit lengths and the number of dependent clauses.

    A T-unit is the subtree of a verb that is the root of a sentence or is coordinated with
    another verb (dependency label conj). Its length is its number of tokens, without punctuation
    and spaces. Dependent clauses are the tokens labelled advcl, ccomp, xcomp, acl, relcl or
    csubj in those subtrees.
    """
    doc = get_nlp()(text)
    t_unit_lengths, dep_clause_count = [], 0
    for token in doc:
        if token.pos_ == "VERB" and token.dep_ in ("ROOT", "conj"):
            subtree = doc[token.left_edge.i: token.right_edge.i + 1]
            length = sum(not (t.is_punct or t.is_space) for t in subtree)
            if length:
                t_unit_lengths.append(length)
            dep_clause_count += sum(t.dep_ in ("advcl", "ccomp", "xcomp", "acl", "relcl", "csubj") for t in subtree)
    return t_unit_lengths, dep_clause_count


def num_t_units(text: str) -> int:
    """Number of T-units."""
    t_unit_lengths, _ = _extract_t_units(text)
    return len(t_unit_lengths)


def mean_length_t_unit(text: str) -> float:
    """Mean T-unit length in words; 0 if there are none."""
    t_unit_lengths, _ = _extract_t_units(text)
    
    if not t_unit_lengths:
        return 0.0
    
    return sum(t_unit_lengths) / len(t_unit_lengths)


def dependent_clauses_per_t_unit(text: str) -> float:
    """Dependent clauses per T-unit; 0 if there are none."""
    t_unit_lengths, dep_count = _extract_t_units(text)
    
    if not t_unit_lengths:
        return 0.0
    
    return dep_count / len(t_unit_lengths)
