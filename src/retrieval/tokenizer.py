"""Light normalization and regex tokens for English Unix questions."""

import html
import re
import unicodedata


TOKENIZER_VERSION = "unix_regex_v1"
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_TOKENS = re.compile(
    r"(?P<variable>\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*|[0-9@*?#$!_-]))"
    r"|(?P<path>(?<!\w)(?:~?/|\.\.?/|[\w.~*?+@%=-]+/)"
    r"(?:[\w./~*?+@%=-]*[\w/~*?+@%=-])?)"
    r"|(?P<option>(?<!\w)--?[\w][\w-]*)"
    r"|(?P<filename>(?<!\w)\.[\w]+(?:[.-]\w+)*|[\w]+(?:\.[\w]+)+)"
    r"|(?P<operator>[0-9]*>&[0-9]+|<<<|<<-|>>|<<|&&|\|\||--|[|<>])"
    r"|(?P<word>\w+(?:[-']\w+)*(?:\+\+|#)?)"
)


def normalize_text(text: str) -> str:
    """Normalize a search view; original corpus text remains unchanged."""
    return unicodedata.normalize("NFC", html.unescape(text)).translate(_QUOTES)


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKENS.finditer(normalize_text(text)):
        value = match.group()
        if match.lastgroup == "word":
            value = value.lower()
        elif match.lastgroup == "variable" and value.startswith("${"):
            value = "$" + value[2:-1]
        tokens.append(value)
    return tokens
