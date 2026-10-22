"""Helpers shared by the feature modules."""


def count_syllables(word: str) -> int:
    """Syllables in a word, estimated as its groups of vowels (a final e not counted). At least 1."""
    word = word.lower().strip()
    if len(word) <= 3:
        return 1
    
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    
    for char in word:
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    
    if word.endswith("e") and count > 1:
        count -= 1
    
    return max(1, count)
