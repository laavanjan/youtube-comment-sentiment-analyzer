"""Text cleaning for the LightGBM + TF-IDF model.

This is the only copy of the cleaning rules. The DVC pipeline uses it to
prepare training data and the Flask API uses it on incoming comments, so the
two always match.
"""
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

NLTK_PACKAGES = ("stopwords", "wordnet")
SETUP_HINT = "Run this once to download it:  python -m nltk.downloader stopwords wordnet"

# Words that matter for sentiment, so they are kept even though NLTK lists them as stopwords.
KEEP_WORDS = {"not", "but", "however", "no", "yet"}

# Curly and other look-alike apostrophes are turned into a plain ' first.
_APOSTROPHES = str.maketrans({
    "’": "'", "‘": "'", "ʼ": "'", "′": "'", "´": "'", "`": "'",
})

# Contractions written with an apostrophe that the general rules below get wrong.
_SPECIAL = {
    "won't": "will not", "can't": "can not", "shan't": "shall not", "ain't": "is not",
    "let's": "let us", "y'all": "you all",
    "it's": "it is", "that's": "that is", "what's": "what is", "there's": "there is",
    "here's": "here is", "he's": "he is", "she's": "she is", "who's": "who is",
    "where's": "where is", "how's": "how is",
}
# General rules for the rest. Other 's endings are possessive and are left alone.
_SUFFIXES = (("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'d", " would"), ("'m", " am"))

# The same contractions written without an apostrophe, as they are in the Reddit
# training data ("dont", "cant"). Only unambiguous words are listed: "its",
# "ill", "were" and "id" are real words, so they are left alone.
_NO_APOSTROPHE = {
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not", "arent": "are not",
    "wasnt": "was not", "werent": "were not", "havent": "have not", "hasnt": "has not", "hadnt": "had not",
    "wouldnt": "would not", "shouldnt": "should not", "couldnt": "could not", "mustnt": "must not",
    "neednt": "need not", "cant": "can not", "wont": "will not", "aint": "is not",
    "im": "i am", "ive": "i have", "youre": "you are", "youve": "you have", "theyre": "they are",
    "theyve": "they have", "weve": "we have", "thats": "that is", "whats": "what is",
}

_WITH_APOSTROPHE_RE = re.compile(r"\b[a-z]+'[a-z]+\b")
_NO_APOSTROPHE_RE = re.compile(r"\b(" + "|".join(sorted(_NO_APOSTROPHE, key=len, reverse=True)) + r")\b")

_stop_words = None
_all_stop_words = None
_lemmatizer = None


class NltkDataMissing(RuntimeError):
    pass


def ensure_nltk_data():
    """Load the NLTK data once, or fail with a message that says how to fix it."""
    global _stop_words, _all_stop_words, _lemmatizer
    if _stop_words is not None:
        return
    try:
        words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("checks")  # wordnet is only loaded on first use
    except LookupError as exc:
        raise NltkDataMissing(f"NLTK data is missing. {SETUP_HINT}") from exc
    _all_stop_words = frozenset(words)
    _stop_words = words - KEEP_WORDS
    _lemmatizer = lemmatizer


def english_stopwords() -> frozenset:
    """All of NLTK's English stopwords, including the sentiment words cleaning keeps."""
    ensure_nltk_data()
    return _all_stop_words


def _expand_with_apostrophe(match):
    word = match.group(0)
    if word in _SPECIAL:
        return _SPECIAL[word]
    for suffix, replacement in _SUFFIXES:
        if word.endswith(suffix):
            return word[: -len(suffix)] + replacement
    return word


def expand_contractions(text: str) -> str:
    """Expand contractions in lower-case text: "don't" and "dont" both become "do not"."""
    text = text.translate(_APOSTROPHES)
    text = _WITH_APOSTROPHE_RE.sub(_expand_with_apostrophe, text)
    return _NO_APOSTROPHE_RE.sub(lambda m: _NO_APOSTROPHE[m.group(0)], text)


def clean_comment(comment: str) -> str:
    """Clean one comment for the TF-IDF vectorizer."""
    ensure_nltk_data()
    text = expand_contractions(comment.lower().strip())
    text = text.replace("\n", " ")
    text = re.sub(r"[^a-z0-9\s!?.,]", "", text)
    words = [w for w in text.split() if w not in _stop_words]
    return " ".join(_lemmatizer.lemmatize(w) for w in words)

