import logging

from findex.timing import timed


@timed
def add(a, b):
    """Add two numbers."""
    return a + b


@timed(level=logging.DEBUG)
def sub(a, b):
    return a - b


def test_wraps_keeps_name_and_doc():
    assert add.__name__ == "add"
    assert add.__doc__ == "Add two numbers."


def test_logs_elapsed_time(caplog):
    with caplog.at_level(logging.DEBUG, logger="findex.timed"):
        assert add(1, 2) == 3
        assert sub(5, 2) == 3
    levels = {r.getMessage().split()[0]: r.levelno for r in caplog.records}
    assert levels == {"add": logging.INFO, "sub": logging.DEBUG}
    assert all("ms" in r.getMessage() for r in caplog.records)
