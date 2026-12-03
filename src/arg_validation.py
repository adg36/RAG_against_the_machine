from .exceptions import ParseError


def validate_int_input(value: int, name: str) -> None:
    """Validate a positive integer command-line argument.

    Reject non-integer values, including booleans. For the
    max_chunk_size argument, also enforce an upper limit of 2000.

    Args:
        input: Argument value to validate.
        name: Argument name used in validation and error messages.

    Raises:
        ParseError: If the value is not a positive integer or if
            max_chunk_size exceeds 2000.
    """

    if not isinstance(value, int):
        raise ParseError(
            f"{name} must be an integer. "
            f"Got '{value}' ({type(value).__name__})")
    if isinstance(value, bool):
        raise ParseError(
            f"{name} must be a positive integer, but got True. "
            f"If you wrote --{name} with nothing after it, "
            f"add a number, like --{name} [number].")

    if value <= 0:
        raise ParseError(
            f"{name} must be an integer between 1 and 2000. Got {value}")
    if name == "max_chunk_size":
        if value > 2000:
            raise ParseError(
                f"{name} must be an integer between 1 and 2000. Got {value}")
