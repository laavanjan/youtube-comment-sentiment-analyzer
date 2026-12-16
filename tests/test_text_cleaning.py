import pytest

from src.text_cleaning import clean_comment, expand_contractions


@pytest.mark.parametrize("text, expected", [
    ("don't", "do not"),
    ("dont", "do not"),
    ("don’t", "do not"),        # curly apostrophe
    ("don‘t", "do not"),
    ("can't", "can not"),
    ("cant", "can not"),
    ("won't", "will not"),
    ("wont", "will not"),
    ("isn't", "is not"),
    ("i'm", "i am"),
    ("they've", "they have"),
    ("you'll", "you will"),
    ("it's", "it is"),
])
def test_expand_contractions(text, expected):
    assert expand_contractions(text) == expected


def test_possessive_and_real_words_are_left_alone():
    assert expand_contractions("john's car") == "john's car"
    for word in ["its", "ill", "were", "id", "want", "point", "cantaloupe", "dontopolis"]:
        assert expand_contractions(word) == word


def test_negation_survives_cleaning():
    # Before the fix "don't" became "dont", a word the model barely knew.
    assert clean_comment("I don't like this") == "not like"
    assert clean_comment("I don’t like this") == "not like"
    assert clean_comment("i dont like this") == "not like"


def test_cleaning_basics():
    assert clean_comment("  Great VIDEOS\nThanks!!  ") == "great video thanks!!"
    assert clean_comment("") == ""
    assert clean_comment("\U0001F602\U0001F602") == ""      # emoji only
    assert "but" in clean_comment("good but long").split()  # sentiment words are kept


def test_cleaning_is_the_same_object_in_api_and_pipeline():
    from flask_api import main
    from src.data import data_preprocessing

    assert main.clean_comment is clean_comment
    assert data_preprocessing.clean_comment is clean_comment
