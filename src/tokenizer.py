from typing_extensions import List
import re


def _is_camel_case(s: str) -> bool:
    """Determine whether a token resembles a CamelCase identifier.

    Args:
        s: Token to inspect.

    Returns:
        True if the token contains mixed case and at least one
        internal uppercase character, without separator characters.
        False otherwise.
    """

    return (
        s != s.lower() and s != s.upper()
        and "_" not in s and "." not in s
        and "-" not in s and sum(i.isupper() for i in s[1:-1]) >= 1)


def _camel_case_split(s: str) -> List[str]:
    """Extract capitalized words and uppercase acronyms from a token.

    Args:
        s: CamelCase identifier to split.

    Returns:
        List of extracted components in their original case.
    """

    return re.findall(r'[A-Z](?:[a-z]+|[A-Z]*(?=[A-Z]|$))', s)


def tokenize(string: str) -> List[str]:
    """Tokenize text for lexical retrieval of technical content.

    Extract word-like tokens and expand compound identifiers by
    splitting them at separators and CamelCase boundaries.
    Preserve the original tokens alongside their components
    and normalize all tokens to lowercase.

    Args:
        string: Source text to tokenize.

    Returns:
        List of lowercase tokens, including original compound
        identifiers and their extracted components.
    """

    # First pass to get broader tokens

    pattern = r"\w+(?:[-.]\w+)*"
    tokenized_string = re.findall(pattern, string)

    # Second pass to strip leading and trailing punctuation

    tokenized_string = [token.strip("._-") for token in tokenized_string]

    # Third pass to split CamelCase, underscores, dots and hyphens,
    # keeping all previously created tokens

    separators = r"[_.\-]+"
    for token in tokenized_string:
        if "_" in token or "-" in token or "." in token:
            split_token = re.split(separators, token)
            split_token = [tkn for tkn in split_token if len(tkn) < len(token)]
            tokenized_string.extend(split_token)
        elif _is_camel_case(token):
            tokenized_string.extend(_camel_case_split(token))
        else:
            continue

    # Fourth pass to lowercase all tokens

    tokenized_string = [token.lower() for token in tokenized_string]

    # Fifth and final pass to remove empty strings

    tokenized_string = [token for token in tokenized_string if token != ""]

    return tokenized_string
