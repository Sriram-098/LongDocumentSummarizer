"""
Patent text cleaning helpers.
Ported from BigPatent dataset builder (Eva Sharma, evasharma@ccs.neu.edu).
"""

import re

_FIG_EXP1 = re.compile(r"(FIG\.)\s+(\d)(,*)\s*(\d*)")
_FIG_EXP2 = re.compile(r"(FIGS\.)\s+(\d)(,*)\s*(\d*)")
_FIG_EXP3 = re.compile(r"(FIGURE)\s+(\d)(,*)\s*(\d*)")
_NON_EMPTY_LINES = re.compile(r"^\s*\[(\d+)\]")
_TABLE_HEADER = re.compile(r"^(\s*)TABLE\s+\d+(\s+(.*))?$")

_ENGLISH_WORDS: frozenset = None


def _get_english_words() -> frozenset:
    global _ENGLISH_WORDS
    if _ENGLISH_WORDS is None:
        try:
            import nltk
            nltk.download("words", quiet=True)
            from nltk.corpus import words as nltk_words
            _ENGLISH_WORDS = frozenset(nltk_words.words())
        except Exception:
            _ENGLISH_WORDS = frozenset()
    return _ENGLISH_WORDS


def remove_excessive_whitespace(text: str) -> str:
    return " ".join(w for w in text.split(" ") if w)


def clean_abstract(text: str) -> str:
    text = re.sub(r"[\(\{\[].*?[\}\)\]]", "", text).strip()
    return remove_excessive_whitespace(text)


def _remove_references(text: str) -> str:
    text = _FIG_EXP1.sub(r"FIG\2 ", text)
    text = _FIG_EXP2.sub(r"FIG\2 ", text)
    text = _FIG_EXP3.sub(r"FIG\2 ", text)
    return text


def _non_empty_lines(text: str):
    return [
        _NON_EMPTY_LINES.sub("", s).strip()
        for s in text.strip().splitlines(True)
        if s.strip()
    ]


def _remove_tables(sentences):
    new_sentences, i, in_table = [], 0, False
    while i < len(sentences):
        sentence = sentences[i]
        if not in_table:
            if _TABLE_HEADER.match(sentence):
                in_table = True
            else:
                new_sentences.append(sentence)
        else:
            words = sentence.strip("\t").split()
            eng = sum(1 for w in words if w.isalpha() and w in _get_english_words())
            if eng > 20:
                in_table = False
                new_sentences.append(sentence)
        i += 1
    return new_sentences


def _remove_short_lines(sentences, min_unique_words: int = 10):
    return [s for s in sentences if len(set(s.split())) > min_unique_words]


def clean_description(text: str) -> str:
    sentences = _non_empty_lines(text)
    sentences = _remove_tables(sentences)
    sentences = _remove_short_lines(sentences)
    text = "\n".join(sentences)
    text = _remove_references(text)
    return remove_excessive_whitespace(text)
