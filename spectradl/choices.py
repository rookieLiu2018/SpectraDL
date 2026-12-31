"""Read a TSL option without truncating intervals, type names or decimals."""
import re

# Some exported TSLs end annotated options in ".[if ...]." or use two
# terminal periods. Match annotations only after the option delimiter.
_CHOICE = re.compile(r"(.+?)\.\s*((?:\[[^\[\]]+\]\s*)*)\.?")
_ANNOTATION = re.compile(r"\[([^\[\]]+)\]")


def split_choice(line: str):
    match = _CHOICE.fullmatch(line)
    if not match or not match[1].strip():
        raise ValueError(f"Invalid TSL choice: {line!r}")
    return match[1].strip(), _ANNOTATION.findall(match[2])
