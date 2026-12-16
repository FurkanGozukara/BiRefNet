"""The Version History tab: its newest entry is the app's current version."""
from rmbg_app import VERSION
from rmbg_app.ui.changelog import CHANGELOG_ENTRIES


def test_newest_entry_is_current_version():
    assert CHANGELOG_ENTRIES, "no releases listed"
    assert CHANGELOG_ENTRIES[0][0].startswith(f"V{VERSION} "), CHANGELOG_ENTRIES[0][0]


def test_entries_have_text():
    for title, body in CHANGELOG_ENTRIES:
        assert title.strip() and len(body.strip()) > 40, title
