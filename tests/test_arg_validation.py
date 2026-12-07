import pytest
from src.arg_validation import validate_int_input
from src.exceptions import ParseError


@pytest.mark.parametrize("value, name, is_valid", [
    (1, "max_chunk_size", True),
    (2000, "max_chunk_size", True),
    (2001, "max_chunk_size", False),
    (0, "max_chunk_size", False),
    (-1, "k", False),
    (2001, "k", True),
    ("10", "k", False),
    (2.5, "k", False),
    (True, "k", False),
    (False, "k", False),
    (None, "k", False),
])
def test_arg_validation(value, name, is_valid):
    if is_valid:
        assert validate_int_input(value, name) is None
    else:
        with pytest.raises(ParseError):
            validate_int_input(value, name)
