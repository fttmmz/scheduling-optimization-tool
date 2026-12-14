"""The rules a saved preference must satisfy, login by instructor id, and how a save reaches the table."""
import pytest
from pydantic import ValidationError

from backend.preferences import (
    INSTRUCTOR_EMAIL_DOMAIN,
    PreferenceIn,
    find_instructor,
    load_preference,
    login_email,
    save_preference,
)


class FakeTable:
    """Records the calls a query builder receives, and answers with canned rows."""

    def __init__(self, rows):
        self.rows = rows
        self.upserted = None
        self.on_conflict = None
        self.filters = {}

    def select(self, *_):
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def limit(self, _):
        return self

    def upsert(self, row, on_conflict=None):
        self.upserted, self.on_conflict = row, on_conflict
        self.rows = [row]
        return self

    def execute(self):
        return type("Response", (), {"data": self.rows})()


class FakeClient:
    def __init__(self, rows=()):
        self.fake_table = FakeTable(list(rows))

    def table(self, _name):
        return self.fake_table


def test_digits_are_an_instructor_id_and_anything_else_is_an_email():
    assert login_email(" 1711 ") == f"1711@{INSTRUCTOR_EMAIL_DOMAIN}"
    assert login_email("admin@example.com") == "admin@example.com"


def test_an_empty_preference_is_valid():
    assert PreferenceIn().days_priority is None


def test_a_full_preference_is_valid():
    PreferenceIn(
        preferred_days=["M", "W"], avoid_days=["R"], days_priority="high",
        preferred_times=["morning"], time_priority="low",
        gaps_priority="medium", fewer_days_priority="low",
        max_classes_per_day=3, max_classes_priority="high",
    )


@pytest.mark.parametrize("fields", [
    {"preferred_days": ["M"], "avoid_days": ["M"], "days_priority": "low"},     # preferred and avoided
    {"preferred_days": ["M"]},                                                  # days with no priority
    {"days_priority": "low"},                                                   # priority with no days
    {"preferred_days": ["X"], "days_priority": "low"},                          # not a day letter
    {"preferred_days": ["U"], "days_priority": "low"},                          # Sunday is not offered
    {"avoid_days": ["F"], "days_priority": "low"},                              # Friday is not offered
    {"preferred_times": ["morning"]},                                           # times with no priority
    {"time_priority": "low"},                                                   # priority with no times
    {"preferred_times": ["night"], "time_priority": "low"},                     # not a time band
    {"max_classes_per_day": 3},                                                 # limit with no priority
    {"max_classes_priority": "low"},                                            # priority with no limit
    {"max_classes_per_day": 0, "max_classes_priority": "low"},                  # limit too low
    {"max_classes_per_day": 11, "max_classes_priority": "low"},                 # limit too high
    {"gaps_priority": "urgent"},                                                # not a priority
])
def test_invalid_preferences_are_rejected(fields):
    with pytest.raises(ValidationError):
        PreferenceIn(**fields)


def test_a_save_replaces_the_instructors_row_and_marks_it_manual():
    client = FakeClient()
    saved = save_preference(client, 1711, PreferenceIn(gaps_priority="high"))
    assert client.fake_table.on_conflict == "inst_id"
    assert saved["inst_id"] == 1711
    assert saved["source"] == "manual"
    assert saved["gaps_priority"] == "high"
    assert saved["updated_at"]


def test_an_instructor_and_a_preference_are_found_by_their_ids():
    client = FakeClient([{"inst_id": 1711}])
    assert find_instructor(client, 7) == {"inst_id": 1711}
    assert client.fake_table.filters == {"user_id": 7}
    assert load_preference(client, 1711) == {"inst_id": 1711}


def test_missing_rows_come_back_as_none():
    client = FakeClient()
    assert find_instructor(client, 7) is None
    assert load_preference(client, 1711) is None
