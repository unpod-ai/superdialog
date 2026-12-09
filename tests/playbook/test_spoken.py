from superdialog.playbook._spoken import hindi_words
from superdialog.playbook.models import Playbook
from superdialog.playbook.render import render_template
from superdialog.playbook.state import ConversationState
from superdialog.playbook.events import EventLog
from tests.playbook.test_models import MINIMAL_YAML


def test_hindi_words() -> None:
    assert hindi_words(1799) == "ek hazaar saat sau ninyaanve"
    assert hindi_words(1799.0) == "ek hazaar saat sau ninyaanve"
    assert hindi_words("1,849") == "ek hazaar aath sau unchaas"
    assert hindi_words(49) == "unchaas"
    assert hindi_words(0) == "shunya"
    assert hindi_words(100) == "ek sau"
    assert hindi_words(250000) == "do lakh pachaas hazaar"
    assert hindi_words(12345678) == "ek crore teyees lakh paintaalees hazaar chhe sau athattar"


def test_hindi_words_leaves_non_numbers() -> None:
    assert hindi_words(None) is None
    assert hindi_words("") == ""
    assert hindi_words("abc") == "abc"


def test_hindi_words_is_a_template_filter() -> None:
    pb = Playbook.from_yaml(MINIMAL_YAML)
    state = ConversationState.fold(EventLog())
    assert render_template("{{ 1799|hindi_words }} rupaye", pb, state) == (
        "ek hazaar saat sau ninyaanve rupaye"
    )
