"""Check that an article quotes this demo exactly.

    python3 book_library/verify_article.py path/to/article.md
    python3 book_library/verify_article.py path/to/article.md --claims

The script runs walkthrough.py, then reads the article, which is Markdown.
It exits with 0 when every check passes, and with 1 otherwise.

    output blocks   Each ```text block is a run of whole lines of the output
                    of walkthrough.py, byte for byte.
    code blocks     Each ```python block is a run of whole lines of one
                    source file of this folder, byte for byte.
    commands        Each line of a ```bash block is a command of this
                    repository that can run as written.
    other code      The article has no other kind of code block. A fence is
                    ``` at the start of a line, and it closes with ``` alone.
                    No line has a fence inside a quote or a list, a ~~~
                    fence, or an HTML tag, and no line starts an indented
                    code block.
    numbers         Each number in the prose is a number that walkthrough.py
                    printed. A thousands separator may differ. A number that
                    has a sign in the prose was printed with that sign. A
                    number in words, such as twenty-nine or thirteenth, is
                    checked too, also when it is a part of a title.
    terms           Each other word with a digit in it, such as NDCG@10 or
                    p99.9, and each `code span` is in the output or in a
                    source file of the demo, as a whole word. This script
                    is not one of those source files.
    style           The text is printable ASCII, and it has no banned phrase,
                    no placeholder, no HTML, no dash, no link to another
                    site, and no link with a title.
    length          The prose, which is the article without its blocks, is
                    within the word limits. The words in the blocks are
                    counted apart and reported.
    bio and figure  The article ends with the author's bio. Figure 1 has alt
                    text, and its caption is right after the image.

The script proves that each number of the prose is in the output. It cannot
prove that the sentence around the number is true: "the score rises by
1.54%" passes when the demo printed 1.54% for a fall. With --claims, the
script also prints each sentence that has a number, next to the output lines
that print those numbers, so that a person can check each sentence.

The article is not a file of this repository. Pass the path of your copy.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from walkthrough import SECTIONS

HERE = Path(__file__).resolve().parent
WALKTHROUGH = HERE / "walkthrough.py"
REPOSITORY = "https://github.com/anishw95/reproducible-evaluations-demo"
DESCRIPTION = "Check that an article quotes this demo exactly."

BIO = (
    "Anish Walawalkar is a search and ML platform engineer. He led development of"
    " an in-house search engine that cut p99.9 latency by 50% and hardware costs by"
    " 75%, and built a GenAI prompt-generation and evaluation platform that lets"
    " product teams launch AI initiatives up to 5x faster."
)

MIN_WORDS = 2200
MAX_WORDS = 2800
LONG_SENTENCE_WORDS = 30

# A number in the prose that no run of the demo prints, and why it is allowed.
ALLOWED_NUMBERS = {
    "3.10": "the oldest Python version that the demo supports",
}

RUN_DEMO = "python3 book_library/walkthrough.py"
RUN_VERIFIER = "python3 book_library/verify_article.py"
COMMANDS = (
    "python3 -m unittest discover -s book_library/tests",
    "python3 book_library/pipeline_figure.py",
    f"git clone {REPOSITORY}",
    f"git clone {REPOSITORY}.git",
    "cd reproducible-evaluations-demo",
)

BANNED_PHRASES = (
    "a testament to",
    "additionally",
    "at the end of the day",
    "crucial",
    "deep dive",
    "delve",
    "dive into",
    "elevate",
    "ever-evolving",
    "fast-paced",
    "foster",
    "furthermore",
    "game changer",
    "game-changer",
    "groundbreaking",
    "holistic",
    "in conclusion",
    "in order to",
    "in the realm of",
    "in today's",
    "it is important to note",
    "it is worth noting",
    "it's worth noting",
    "landscape",
    "leverage",
    "moreover",
    "navigate the",
    "not just",
    "not merely",
    "not only",
    "paradigm",
    "pivotal",
    "robust",
    "seamless",
    "showcase",
    "supercharge",
    "synergy",
    "tapestry",
    "testament",
    "underscore",
    "unleash",
    "unlock",
    "utilize",
    "vibrant",
)

# A placeholder in capitals is a whole word. The others match in any case.
PLACEHOLDER_WORDS = ("TODO", "TBD", "FIXME", "XXX")
PLACEHOLDERS = ("[ANISH", "lorem ipsum", "[citation", "???")

NUMBER = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?%?")
UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9,
}  # fmt: skip
TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}  # fmt: skip
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
SMALL_NUMBERS = {"zero": 0, **UNITS, **TEENS}
MULTIPLIERS = {"dozen": 12, "hundred": 100, "thousand": 1000, "million": 10**6}
# "first" and "second" alone are not in this list: "the second phase" is a name.
ORDINALS = {
    "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
    "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
    "fortieth": 40, "fiftieth": 50, "sixtieth": 60, "seventieth": 70,
    "eightieth": 80, "ninetieth": 90, "hundredth": 100, "thousandth": 1000,
}  # fmt: skip
UNIT_ORDINALS = {
    "first": 1, "second": 2,
    **{word: value for word, value in ORDINALS.items() if value < 10},
}  # fmt: skip
EDGE_PUNCTUATION = ".,;:!?\"'()[]{}*_`<>|"
FENCE = "```"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"`])")
CODE_SPAN = re.compile(r"`([^`]+)`")
QUOTE_MARKS = re.compile(r"^(?: {0,3}> ?)+")
LIST_MARKER = re.compile(r"(?:[-*+]|\d+[.)])\s")
NUMBERED = re.compile(r"^\s*\d+\.\s")
HEADING_NUMBER = re.compile(r"^\s*#+\s*\d+\.\s")
ATTRIBUTE = r"""\s+[A-Za-z_:][\w.:-]*(?:\s*=\s*(?:[^\s"'=<>`]+|'[^']*'|"[^"]*"))?"""
HTML_TAG = re.compile(
    rf"<[A-Za-z][A-Za-z0-9-]*(?:{ATTRIBUTE})*\s*/?>|</[A-Za-z][A-Za-z0-9-]*\s*>"
    r"|<!--|<[!?]"
)
LONE_SIGN = re.compile(r"(?<!\S)[-+]+(?!\S)")
LINK = re.compile(r"\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])")
LINK_TITLE = re.compile(r"\]\(\s*[^)\s]+\s+[^)]*\)")
PRINTABLE = frozenset(map(chr, range(32, 127))) | {"\t"}
BULLET = re.compile(r"^\s*(?:>\s*)*[-*+]\s")
HTML_ENTITY = re.compile(r"&(?:#\d+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]*);")
URL = re.compile(
    r"\b[a-z][a-z0-9+.-]*://[^\s)>\]]+|(?<![:/\w])//[\w.-]+[^\s)>\]]*|\bwww\.[^\s)>\]]+",
    re.IGNORECASE,
)
LINK_TARGET = re.compile(r"\]\(\s*([^)\s]*)")
LINK_DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(\S*)")
LOCAL_TARGET = re.compile(r"(?:[\w.-]+(?:/[\w.-]+)*)?(?:#[\w-]+)?")
ARTICLE_PATH = re.compile(r"[\w./-]+\.md")


@dataclass(frozen=True)
class Block:
    """One fenced block of the article."""

    language: str
    line: int  # the line of the article that opens the block, from 1
    lines: tuple[str, ...]


@dataclass
class Report:
    """What the checks found. problems is empty when the article passes."""

    facts: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.problems


def parse(article: str) -> tuple[list[tuple[int, str]], list[Block], list[str]]:
    """Split an article into its prose lines, its fenced blocks, and parse problems.

    Only a line that starts with ``` opens a block, and only a line that is
    ``` alone closes it. Any other line that Markdown would render as code is
    a problem, because no check reads it as code.
    """
    prose, blocks, problems = [], [], []
    opened, language, body = 0, "", []
    indents = _Indents()
    for number, line in enumerate(article.split("\n"), start=1):
        if opened and line.startswith(FENCE):
            if line.strip() != FENCE:
                problems.append(
                    f"line {number}: a block must close with {FENCE} alone on the line"
                )
            blocks.append(Block(language, opened, tuple(body)))
            opened, body = 0, []
        elif opened:
            body.append(line)
        elif line.startswith(FENCE):
            opened, language = number, line[len(FENCE) :].strip()
            indents = _Indents()
        else:
            if FENCE in line or "~~~" in line:
                problems.append(
                    f"line {number}: a block must open and close with {FENCE}"
                    " at the start of the line"
                )
            elif indents.is_code(line):
                problems.append(
                    f"line {number}: an indented line is a code block in Markdown."
                    f" Put it in a {FENCE} block"
                )
            prose.append((number, line))
    if opened:
        problems.append(f"line {opened}: the block that opens here is never closed")
    return prose, blocks, problems


class _Indents:
    """Decide, line by line, whether Markdown renders a line as indented code.

    A line is indented code when it starts a block with an indent of 4
    columns or more. The indent counts from the text of the list item that
    the line belongs to. A line that follows a line of a paragraph continues
    that paragraph, whatever its indent is.
    """

    def __init__(self) -> None:
        self.offset = 0  # The column where the text of the open list item starts.
        self.in_paragraph = False
        self.in_code = False

    def is_code(self, line: str) -> bool:
        inner = QUOTE_MARKS.sub("", line).expandtabs(4)
        text = inner.lstrip(" ")
        indent = len(inner) - len(text)
        if not text:
            self.in_paragraph = False
            return False
        if self.in_paragraph:
            code = False
        elif indent - self.offset >= 4 or (self.in_code and indent >= 4):
            code = True
        else:
            code = False
            if indent < self.offset:
                self.offset = 0
        marker = None if code else LIST_MARKER.match(text)
        if marker and not self.in_paragraph:
            self.offset = indent + marker.end()
            after = text[marker.end() :]
            code = len(after) - len(after.lstrip(" ")) >= 4
        self.in_code = code
        self.in_paragraph = not code and not text.startswith("#")
        return code


def find_run(lines: tuple[str, ...], text: str) -> int | None:
    """Return the first line of text, from 1, where lines occur as whole lines in a row."""
    haystack = text.split("\n")
    for start in range(len(haystack) - len(lines) + 1):
        if tuple(haystack[start : start + len(lines)]) == lines:
            return start + 1
    return None


def words_with_digits(text: str) -> list[str]:
    """Return each word of a text that has a digit, without its edge punctuation."""
    found = []
    for word in text.split():
        word = word.strip(EDGE_PUNCTUATION)
        if any(character.isdigit() for character in word):
            found.append(word)
    return found


def normal(number: str) -> str:
    """Drop the sign and the thousands separators of a number."""
    return number.lstrip("+-").replace(",", "")


def numbers_of(text: str, signed: bool = False) -> set[str]:
    """Return every number of a text, without its thousands separators.

    The sign of a number is dropped too, unless signed is true.
    """
    numbers = {word for word in words_with_digits(text) if NUMBER.fullmatch(word)}
    return {word.replace(",", "") if signed else normal(word) for word in numbers}


def spelled_numbers(words: list[str]) -> list[tuple[int, str, str]]:
    """Find the numbers that a list of words spells out.

    Return (position of the first word, the words, the number) for each one:
    "twelve" is 12, "twenty-nine" and "twenty nine" are 29, "two thousand" is
    2000, and "thirteenth" is 13. A number word can be a part of a longer
    word, as in "nineteen-pair". "one", "first", and "second" alone are not
    numbers, because they have other uses. A word that ends a clause, such as
    "two," ends the number.
    """
    parts = [
        (position, part.lower(), word[-1:] in ".,;:!?)" and part is pieces[-1])
        for position, word in enumerate(words)
        if (pieces := re.findall(r"[A-Za-z]+", word))
        for part in pieces
    ]
    found, index = [], 0

    def next_in(numbers: dict[str, int]) -> bool:
        ends_clause = parts[index][2]
        return (
            not ends_clause
            and index + 1 < len(parts)
            and parts[index + 1][1] in numbers
        )

    while index < len(parts):
        start = index
        word = parts[index][1]
        whole = True
        if word in TENS:
            value = TENS[word]
            if next_in(UNITS) or next_in(UNIT_ORDINALS):
                index += 1
                whole = parts[index][1] in UNITS
                value += {**UNITS, **UNIT_ORDINALS}[parts[index][1]]
        elif word in SMALL_NUMBERS:
            value = SMALL_NUMBERS[word]
        elif word in MULTIPLIERS:
            value = MULTIPLIERS[word]
        elif word in ORDINALS:
            value, whole = ORDINALS[word], False
        else:
            index += 1
            continue
        while whole and next_in(MULTIPLIERS):
            index += 1
            value *= MULTIPLIERS[parts[index][1]]
        spelled = " ".join(part for _, part, _ in parts[start : index + 1])
        if spelled != "one":
            found.append((parts[start][0], spelled, str(value)))
        index += 1
    return found


def has_term(term: str, text: str) -> bool:
    """Say whether a text has a term as a whole, as "rank" is not in "ranker".

    No letter, digit, or underscore is right next to the term, and no
    decimal part follows it.
    """
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_]|\.\d)"
    return bool(re.search(pattern, text))


def sentences(line: str) -> list[str]:
    """Split a line of prose into its sentences, without emphasis marks."""
    return SENTENCE_END.split(line.replace("*", "").strip())


def run_walkthrough() -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(WALKTHROUGH)], capture_output=True, text=True, check=False
    )


def sources() -> dict[str, str]:
    return {path.name: path.read_text() for path in sorted(HERE.glob("*.py"))}


def demo_sources() -> str:
    """Return the source of the demo, without this script.

    This script holds the bio and the lists of banned words, which are not
    statements about the demo.
    """
    this = Path(__file__).name
    return "\n".join(text for name, text in sources().items() if name != this)


def check_blocks(blocks: list[Block], output: str, report: Report) -> list[Block]:
    """Check each block, and return the blocks that quote the output exactly."""
    files = sources()
    counts = {"text": [0, 0], "python": [0, 0], "bash": [0, 0]}
    quoted = []
    for block in blocks:
        where = f"block at line {block.line}"
        if block.language not in counts:
            report.problems.append(
                f"{where}: the language is {block.language!r}."
                " Use text for output, python for source, or bash for commands"
            )
            continue
        counts[block.language][1] += 1
        if not any(line.strip() for line in block.lines):
            report.problems.append(f"{where}: the block is empty")
        elif block.language == "text":
            start = find_run(block.lines, output)
            if start is None:
                report.problems.append(
                    f"{where}: these {len(block.lines)} lines are not a run of lines"
                    f" of the output of walkthrough.py. First line: {block.lines[0]!r}"
                )
                continue
            counts["text"][0] += 1
            quoted.append(block)
            end = start + len(block.lines) - 1
            report.facts.append(f"  {where}: output lines {start} to {end}")
        elif block.language == "python":
            matches = [
                (name, start)
                for name, text in files.items()
                if (start := find_run(block.lines, text)) is not None
            ]
            if not matches:
                report.problems.append(
                    f"{where}: these {len(block.lines)} lines are not a run of lines"
                    f" of a source file. First line: {block.lines[0]!r}"
                )
                continue
            counts["python"][0] += 1
            name, start = matches[0]
            end = start + len(block.lines) - 1
            report.facts.append(f"  {where}: {name} lines {start} to {end}")
        else:
            unknown = [
                line for line in block.lines if line.strip() and not _known(line)
            ]
            for line in unknown:
                report.problems.append(f"{where}: unknown command {line.strip()!r}")
            counts["bash"][0] += not unknown
    summary = (
        ("output blocks", "text", "match the output of walkthrough.py byte for byte"),
        ("code blocks", "python", "match a source file byte for byte"),
        ("command blocks", "bash", "hold only commands that this script knows"),
    )
    for title, language, claim in summary:
        good, total = counts[language]
        report.facts.append(f"{title}: {good} of {total} {claim}")
    return quoted


class _Refused(Exception):
    """The arguments of a command line are not ones that this script takes."""


class _StrictParser(argparse.ArgumentParser):
    """A parser that raises where argparse would print a message and exit."""

    def error(self, message: str):
        raise _Refused(message)

    def exit(self, status: int = 0, message: str | None = None):
        raise _Refused(message or "")

    def print_help(self, file=None):
        pass


def _parser(kind: type[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    parser = kind(description=DESCRIPTION, allow_abbrev=False)
    parser.add_argument("article", type=Path, help="the Markdown file of the article")
    parser.add_argument("--min-words", type=int, default=MIN_WORDS)
    parser.add_argument("--max-words", type=int, default=MAX_WORDS)
    parser.add_argument(
        "--no-bio-and-figure",
        action="store_true",
        help="skip the checks for the bio and for Figure 1, for a draft",
    )
    parser.add_argument(
        "--claims",
        action="store_true",
        help="print each sentence with a number next to the output lines that print it",
    )
    return parser


def _known(line: str) -> bool:
    """Say whether a line is a command of this repository that can run as written."""
    command = line.strip()
    if command.startswith(RUN_DEMO):
        sections = command[len(RUN_DEMO) :]
        starts_new_word = not sections or sections[0] == " "
        return starts_new_word and all(name in SECTIONS for name in sections.split())
    if command.startswith(RUN_VERIFIER + " "):
        try:
            options = _parser(_StrictParser).parse_args(
                command[len(RUN_VERIFIER) :].split()
            )
        except _Refused:
            return False
        return bool(ARTICLE_PATH.fullmatch(options.article.as_posix()))
    return command in COMMANDS


def statements(prose: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Return each line of prose without the parts that state nothing.

    Those parts are the number of a list item or of a heading, the target of
    a link, and a URL. A number at the start of a line is the number of a
    list item only when the line starts a paragraph or follows a list item.
    In the middle of a paragraph, it is a number of the prose.
    """
    found = []
    before, in_list = 0, False
    for number, line in prose:
        starts_paragraph = number != before + 1 or not found or not found[-1][1].strip()
        is_item = bool(LIST_MARKER.match(line.lstrip()))
        if HEADING_NUMBER.match(line):
            line = HEADING_NUMBER.sub("", line)
        elif NUMBERED.match(line) and (starts_paragraph or in_list):
            line = NUMBERED.sub("", line)
        in_list = is_item and (starts_paragraph or in_list)
        before = number
        found.append((number, URL.sub("", re.sub(r"\]\([^)]*\)", "]", line))))
    return found


def paragraphs(lines: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Group lines that follow each other without an empty line between them."""
    groups: list[list[tuple[int, str]]] = []
    before = 0
    for number, line in lines:
        if not line.strip():
            before = 0
            continue
        if number != before + 1 or not groups:
            groups.append([])
        groups[-1].append((number, line))
        before = number
    return groups


def check_numbers(
    prose: list[tuple[int, str]], quoted: list[Block], output: str, report: Report
) -> None:
    """Ground each number, each term with a digit, and each code span of the prose."""
    printed, printed_signed = numbers_of(output), numbers_of(output, signed=True)
    quoted_numbers = numbers_of(
        "\n".join(line for block in quoted for line in block.lines)
    )
    code = demo_sources()
    seen: dict[str, str] = {}
    spans: set[str] = set()
    stated = [(number, line) for number, line in statements(prose) if not _is_bio(line)]
    for number, line in stated:
        for span in CODE_SPAN.findall(line):
            if NUMBER.fullmatch(span):
                continue
            if not (has_term(span, output) or has_term(span, code)):
                report.problems.append(
                    f"line {number}: the code span `{span}` is neither in the output"
                    " of walkthrough.py nor in a source file"
                )
            spans.add(span)
        for word in words_with_digits(line):
            if word in seen:
                continue
            if NUMBER.fullmatch(word):
                value = normal(word)
                if word[0] in "+-" and word.replace(",", "") not in printed_signed:
                    report.problems.append(
                        f"line {number}: the number {word} is not a number"
                        " that walkthrough.py printed with that sign"
                    )
                elif value in quoted_numbers:
                    seen[word] = "quoted"
                elif value in printed:
                    seen[word] = "output"
                elif value in ALLOWED_NUMBERS:
                    seen[word] = "allowed"
                else:
                    report.problems.append(
                        f"line {number}: the number {word} is not a number"
                        " that walkthrough.py printed"
                    )
            elif has_term(word, output):
                seen[word] = "term"
            elif has_term(word, code):
                seen[word] = "term in source"
            else:
                report.problems.append(
                    f"line {number}: {word!r} is neither in the output of"
                    " walkthrough.py nor in a source file"
                )
    for paragraph in paragraphs(stated):
        words = [(number, word) for number, line in paragraph for word in line.split()]
        for position, spelled, value in spelled_numbers([word for _, word in words]):
            if value not in printed:
                report.problems.append(
                    f"line {words[position][0]}: the number word {spelled!r} is not"
                    " a number that walkthrough.py printed"
                )
    by_source = {
        source: sorted(word for word, found in seen.items() if found == source)
        for source in ("quoted", "output", "allowed", "term", "term in source")
    }
    report.facts.append(
        f"numbers in the prose: {len(by_source['quoted'])} are in a quoted block,"
        f" {len(by_source['output'])} are only in the output of walkthrough.py,"
        f" {len(by_source['allowed'])} are allowed by name"
    )
    if by_source["output"]:
        report.facts.append("  only in the output: " + ", ".join(by_source["output"]))
    for word in by_source["allowed"]:
        report.facts.append(f"  allowed: {word}, {ALLOWED_NUMBERS[normal(word)]}")
    terms = by_source["term"] + by_source["term in source"]
    report.facts.append(
        f"terms with a digit: {len(terms)}, each in the output or a source"
    )
    report.facts.append(f"code spans: {len(spans)}, each in the output or a source")


def check_style(article: str, prose: list[tuple[int, str]], report: Report) -> None:
    before = len(report.problems)
    for number, line in enumerate(article.replace("\r\n", "\n").split("\n"), start=1):
        strange = sorted(set(line) - PRINTABLE)
        if strange:
            names = ", ".join(f"U+{ord(character):04X}" for character in strange)
            report.problems.append(f"line {number}: not printable ASCII: {names}")
    for number, line in prose:
        if "``" in line:
            report.problems.append(
                f"line {number}: a code span must use one backtick on each side"
            )
        elif line.count("`") % 2:
            report.problems.append(
                f"line {number}: a code span must open and close on one line"
            )
        plain = CODE_SPAN.sub("", line)
        for found in HTML_ENTITY.findall(plain):
            report.problems.append(f"line {number}: HTML entity: {found}")
        if LONE_SIGN.search(BULLET.sub("", plain)):
            report.problems.append(
                f"line {number}: a - or a + that stands alone. Write a sign next to"
                " its number, and do not use a hyphen as a dash"
            )
    plain = "\n".join(CODE_SPAN.sub("", line) for _, line in prose)
    for match in HTML_TAG.finditer(plain):
        number = prose[plain.count("\n", 0, match.start())][0]
        tag = " ".join(match.group().split())
        report.problems.append(f"line {number}: HTML tag: {tag}")
    text = " ".join(line for _, line in prose)
    lowered = " ".join(text.lower().replace("*", "").replace("_", "").split())
    unlinked = LINK.sub(r"\1", lowered)
    for phrase in BANNED_PHRASES:
        if re.search(rf"(?<![a-z]){_with_endings(phrase)}(?![a-z])", unlinked):
            report.problems.append(f"banned phrase: {phrase!r}")
    for mark in PLACEHOLDERS:
        if mark.lower() in lowered:
            report.problems.append(f"placeholder: {mark!r}")
    for mark in PLACEHOLDER_WORDS:
        if re.search(rf"(?<![A-Za-z]){mark}(?![A-Za-z])", text):
            report.problems.append(f"placeholder: {mark!r}")
    for url in URL.findall(article):
        url = url.rstrip(".,;:!?")
        if not _in_repository(url):
            report.problems.append(f"link to another site: {url}")
    for number, line in prose:
        targets = LINK_TARGET.findall(line) + LINK_DEFINITION.findall(line)
        for target in targets:
            if not URL.fullmatch(target) and not LOCAL_TARGET.fullmatch(target):
                report.problems.append(
                    f"link that is not to the repository or to a file: {target!r}"
                )
        if LINK_TITLE.search(line) or re.match(r" {0,3}\[[^\]]+\]:\s*\S+\s+\S", line):
            report.problems.append(
                f"line {number}: a link with a title. No check reads the title"
            )
    if len(report.problems) == before:
        report.facts.append(
            "style: printable ASCII only, no banned phrase, no placeholder, no HTML,"
            " no link to another site"
        )
    for number, line in prose:
        if _is_bio(line) or line.lstrip().startswith(("#", "|", "![")):
            continue
        for sentence in sentences(line):
            count = len(sentence.split())
            if count > LONG_SENTENCE_WORDS:
                report.warnings.append(
                    f"line {number}: a sentence of {count} words: {sentence[:60]}..."
                )


def _with_endings(phrase: str) -> str:
    """Return a pattern for a banned phrase and the common endings of its last word.

    "leverage" also matches "leverages", "leveraged", and "leveraging", and
    "robust" also matches "robustly".
    """
    if " " in phrase or "-" in phrase or "'" in phrase:
        return re.escape(phrase)
    if phrase.endswith("e"):
        return re.escape(phrase[:-1]) + "(?:e|es|ed|ing|ely)"
    return re.escape(phrase) + "(?:s|es|ed|ing|ly)?"


def _in_repository(url: str) -> bool:
    """Say whether a URL is the repository of the demo or a page of it.

    The host, the owner, and the name of a repository have no case.
    """
    rest = url[len(REPOSITORY) :]
    return (
        url[: len(REPOSITORY)].lower() == REPOSITORY.lower()
        and (rest in ("", ".git") or rest.startswith("/"))
        and ".." not in rest.split("/")
    )


def _is_bio(line: str) -> bool:
    """Say whether a line is the bio, with or without emphasis marks around it."""
    return line.strip().strip("*_") == BIO


def count_words(lines: list[str]) -> int:
    return sum(
        any(character.isalnum() for character in word)
        for line in lines
        for word in line.split()
    )


def check_length(
    prose: list[tuple[int, str]],
    blocks: list[Block],
    report: Report,
    min_words: int,
    max_words: int,
) -> None:
    in_prose = count_words([line for _, line in prose])
    in_blocks = count_words([line for block in blocks for line in block.lines])
    report.facts.append(
        f"length: {in_prose:,} words of prose (the limits are {min_words:,} and"
        f" {max_words:,}), and {in_blocks:,} words in blocks"
    )
    if in_prose < min_words:
        report.problems.append(
            f"the prose has {in_prose:,} words, fewer than {min_words:,}"
        )
    if in_prose > max_words:
        report.problems.append(
            f"the prose has {in_prose:,} words, more than {max_words:,}"
        )


def check_bio_and_figure(
    prose: list[tuple[int, str]], blocks: list[Block], report: Report
) -> None:
    """Check that the article ends with the bio, and that Figure 1 is complete.

    Nothing follows the bio, not even a block. The caption of the figure is
    the paragraph right after its image.
    """
    lines = [(number, line.strip()) for number, line in prose if line.strip()]
    after_bio = [block for block in blocks if lines and block.line > lines[-1][0]]
    if not lines or not _is_bio(lines[-1][1]) or after_bio:
        report.problems.append(
            "the last paragraph is not the author's bio, word for word"
        )
    else:
        report.facts.append("bio: the last paragraph, word for word")
    texts = [line for _, line in lines]
    images = [
        index
        for index, line in enumerate(texts)
        if re.match(r"!\[[^\]]+\]\([^)]+\)", line)
    ]
    captions = [
        index
        for index, line in enumerate(texts)
        if line.strip("*_").startswith("Figure 1.")
    ]
    if not images:
        report.problems.append(
            "no image with alt text, such as ![alt text](figure.png)"
        )
    if not captions:
        report.problems.append('no caption that starts with "Figure 1."')
    elif images and images[0] + 1 not in captions:
        report.problems.append("the caption of Figure 1 is not right after its image")
    if images and captions and images[0] + 1 in captions:
        report.facts.append("figure: Figure 1 has alt text and a caption")


def verify(
    article: str,
    output: str,
    *,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
    bio_and_figure: bool = True,
) -> Report:
    """Run every check on the text of an article, given the output of the demo."""
    report = Report()
    prose, blocks, problems = parse(article.replace("\r\n", "\n"))
    report.problems += problems
    quoted = check_blocks(blocks, output, report)
    check_numbers(prose, quoted, output, report)
    check_style(article, prose, report)
    check_length(prose, blocks, report, min_words, max_words)
    if bio_and_figure:
        check_bio_and_figure(prose, blocks, report)
    return report


def claims(article: str, output: str) -> list[str]:
    """Pair each sentence of the prose that has a number with its evidence.

    The evidence of a sentence is the output line that prints the most of its
    numbers, then the line that prints the most of the rest, and so on. Among
    equal lines, the one that shares the most words with the sentence wins.
    """
    prose, _, _ = parse(article.replace("\r\n", "\n"))
    lines = output.split("\n")
    printed = [numbers_of(line) for line in lines]
    vocabulary = [_vocabulary(line) for line in lines]
    found = []
    for number, line in statements(prose):
        if _is_bio(line):
            continue
        line = re.sub(r"^!\[(.*)\]$", r"\1", line.strip())
        for sentence in sentences(_without_label(line)):
            spelled = {value for _, _, value in spelled_numbers(sentence.split())}
            wanted = numbers_of(sentence) | spelled
            if not wanted:
                continue
            found.append(f"line {number}: {sentence}")
            spoken = _vocabulary(sentence)
            while wanted:
                best = max(
                    range(len(lines)),
                    key=lambda index: (
                        len(wanted & printed[index]),
                        len(spoken & vocabulary[index]),
                        -index,
                    ),
                )
                if not wanted & printed[best]:
                    break
                found.append(f"    output line {best + 1}: {lines[best].strip()}")
                wanted -= printed[best]
            for value in sorted(wanted):
                found.append(f"    not in the output: {value}")
    return found


def _without_label(line: str) -> str:
    """Drop the label of a caption, such as "Figure 1."."""
    return re.sub(r"^([*_]*)Figure \d+\.\s*", r"\1", line)


def _vocabulary(text: str) -> set[str]:
    """Return the words of a text that have at least 4 characters."""
    return set(re.findall(r"[a-z][a-z0-9@-]{3,}", text.lower()))


def main(arguments: list[str]) -> int:
    options = _parser(argparse.ArgumentParser).parse_args(arguments)
    result = run_walkthrough()
    if result.returncode != 0 or result.stderr:
        print(f"walkthrough.py failed with exit code {result.returncode}:")
        print(result.stderr)
        return 1
    article = options.article.read_text()
    report = verify(
        article,
        result.stdout,
        min_words=options.min_words,
        max_words=options.max_words,
        bio_and_figure=not options.no_bio_and_figure,
    )
    print(f"Article: {options.article}")
    print(f"Demo:    {WALKTHROUGH} on Python {sys.version.split()[0]}")
    print()
    for fact in report.facts:
        print(fact)
    for title, items in (("WARNING", report.warnings), ("PROBLEM", report.problems)):
        if items:
            print()
        for item in items:
            print(f"{title}: {item}")
    if options.claims:
        print()
        print("CLAIMS: each sentence with a number, and the output lines that print it")
        for line in claims(article, result.stdout):
            print(line)
    print()
    print(
        "RESULT: PASS"
        if report.passed
        else f"RESULT: FAIL ({len(report.problems)} problems)"
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
