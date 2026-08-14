import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from src.storage import store


@pytest.fixture(autouse=True)
def clean_store():
    """Очищує in-memory сховище завдань перед кожним тестом, аби тести не впливали одне на одне."""
    store.clear()
    yield
    store.clear()
