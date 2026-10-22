"""Error count from LanguageTool, and a WordNet-based count of words not in their primary form."""

from nltk.corpus import wordnet

from ..utils.nlp_setup import get_nlp

# Lazy loading for language_tool_python
_language_tool = None
_wordnet_lemmas = None


def _get_language_tool():
    """Start LanguageTool on first use; starting it takes several seconds."""
    global _language_tool
    if _language_tool is None:
        import language_tool_python
        _language_tool = language_tool_python.LanguageTool('en-US')
    return _language_tool


def error_count(text: str) -> int:
    """Number of issues LanguageTool reports (grammar, spelling, punctuation, style). Needs Java 17 or later.

    Texts shorter than 10 characters are not checked and count 0.
    """
    if not text or len(text) < 10:
        return 0
    
    tool = _get_language_tool()
    matches = tool.check(text)
    return len(matches)


def context_sensitive_count(text: str) -> int:
    """Number of words whose form differs from the first lemma of their first WordNet sense.

    Only alphabetic tokens whose spaCy lemma is a WordNet entry are considered.
    """
    global _wordnet_lemmas
    if _wordnet_lemmas is None:
        _wordnet_lemmas = set(wordnet.all_lemma_names())
    count = 0
    for token in get_nlp()(text):
        if token.is_alpha and token.lemma_ in _wordnet_lemmas:
            synsets = wordnet.synsets(token.text)
            if synsets and synsets[0].lemmas()[0].name() != token.text.lower():
                count += 1
    return count
