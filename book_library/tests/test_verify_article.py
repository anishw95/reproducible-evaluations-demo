"""Tests for book_library/verify_article.py, on small articles built here.

Most tests give verify() a made-up output of the demo, so that each article
fails for one reason. The last class runs the real command on an article
that quotes the real output.

    python3 -m unittest discover -s book_library/tests
"""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "book_library"
SCRIPT = FOLDER / "verify_article.py"
sys.path.insert(0, str(FOLDER))

import verify_article
from verify_article import (
    BIO,
    REPOSITORY,
    Block,
    claims,
    find_run,
    has_term,
    parse,
    spelled_numbers,
    statements,
    verify,
)

OUTPUT = """\
== 1. Dataset ==
Request log: 2,000 requests over 14 days
  slice        matched  drawn
  all clients  2,426    2,000
  mobile       991      991
== 2. Verdict ==
  candidate  NDCG@10  -1.54%  [-1.56%, +0.02%]  signal
  p99.9      123.6
Spread of 3 runs: 6.61%
"""

FIGURE = (
    "![The pipeline as a row of boxes.](figure-1.png)\n\n*Figure 1. The pipeline.*\n"
)


def article(body, figure=FIGURE, bio=BIO):
    """Wrap a body in the parts that every article needs."""
    return f"# A title\n\n{figure}\n{body}\n\n{bio}\n"


def check(body, **options):
    options.setdefault("min_words", 0)
    return verify(article(body), OUTPUT, **options)


def fenced(language, *lines):
    return "\n".join((f"```{language}", *lines, "```"))


class ParseTest(unittest.TestCase):
    def test_parse_splits_prose_from_blocks_and_numbers_the_lines_from_1(self):
        text = "one\n```text\ntwo\nthree\n```\nfour\n```python\nfive\n```\n"
        prose, blocks, problems = parse(text)
        self.assertEqual(prose, [(1, "one"), (6, "four"), (10, "")])
        self.assertEqual(
            blocks,
            [Block("text", 2, ("two", "three")), Block("python", 7, ("five",))],
        )
        self.assertEqual(problems, [])

    def test_a_block_that_is_never_closed_is_a_problem(self):
        _, blocks, problems = parse("prose\n```text\nnever closed\n")
        self.assertEqual(blocks, [])
        self.assertEqual(
            problems, ["line 2: the block that opens here is never closed"]
        )

    def test_a_fence_of_tildes_or_an_indented_fence_is_a_problem(self):
        for opening in ("~~~text", "   ```text", " ~~~"):
            with self.subTest(opening=opening):
                closing = opening.replace("text", "")
                _, blocks, problems = parse(f"prose\n{opening}\nquoted\n{closing}\n")
                self.assertEqual(blocks, [])
                self.assertEqual(
                    problems,
                    [
                        f"line {number}: a block must open and close with ```"
                        " at the start of the line"
                        for number in (2, 4)
                    ],
                )

    def test_an_indented_line_outside_a_block_is_a_problem(self):
        for line in (
            "    quoted output",
            "\tquoted output",
            " \tquoted output",
            ">     quoted output",
            "> >     quoted output",
            "-     quoted output",
            "1.     quoted output",
        ):
            with self.subTest(line=line):
                _, _, problems = parse(f"prose\n\n{line}\n")
                self.assertEqual(len(problems), 1)
                self.assertIn("line 3: an indented line is a code block", problems[0])
        self.assertEqual(parse("prose\n\n   three spaces\n    \n")[2], [])
        self.assertEqual(parse("```text\n    indented output\n```\n")[2], [])

    def test_a_nested_list_item_and_a_quote_are_not_code(self):
        for text in (
            "- item\n    - nested item\n        1. deeper item\n",
            "> a quoted line\n>  with two spaces\n",
            "- item   with spaces inside\n",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse(text)[2], [])

    def test_a_line_is_indented_code_only_where_markdown_starts_a_code_block(self):
        # Each case: the text, and the lines that Markdown renders as code.
        cases = (
            ("prose\n\n    code\n", [3]),
            ("prose\n    a paragraph goes on\n", []),
            ("1. item\n    the item goes on\n", []),
            ("> quote\n>     the quote goes on\n", []),
            ("- item\n\n    a paragraph of the item\n", []),
            ("- item\n\n        code in the item\n", [3]),
            ("1. item\n\n   text of the item\n", []),
            ("1. item\n\n       code in the item\n", [3]),
            ("## Heading\n    code\n", [2]),
            ("```text\nx\n```\n    code\n", [4]),
            ("    code\n", [1]),
            ("prose\n\n    code\n    more code\n", [3, 4]),
            ("prose\n\n    - not an item\n", [3]),
            ("1. a\n2. b\n\nprose\n\n    code\n", [6]),
            ("- a\n- b\n- c\n", []),
            ("| a | b |\n| :-- | :-- |\n| 1 | 2 |\n", []),
        )
        for text, code in cases:
            with self.subTest(text=text):
                problems = parse(text)[2]
                self.assertEqual(
                    problems,
                    [
                        f"line {number}: an indented line is a code block in"
                        " Markdown. Put it in a ``` block"
                        for number in code
                    ],
                )

    def test_a_fence_inside_a_quote_or_a_list_item_is_a_problem(self):
        for opening in ("> ```text", "- ```text", "1. ```text", "text ``` text"):
            with self.subTest(opening=opening):
                _, blocks, problems = parse(f"prose\n{opening}\nquoted\n")
                self.assertEqual(blocks, [])
                self.assertEqual(
                    problems,
                    [
                        (
                            "line 2: a block must open and close with ```"
                            " at the start of the line"
                        )
                    ],
                )

    def test_a_closing_fence_with_text_after_it_is_a_problem(self):
        for closing in ("```text", "``` and more", "````"):
            with self.subTest(closing=closing):
                _, blocks, problems = parse(f"```text\nquoted\n{closing}\nprose\n")
                self.assertEqual(
                    problems, ["line 3: a block must close with ``` alone on the line"]
                )
                self.assertEqual(blocks, [Block("text", 1, ("quoted",))])
        self.assertEqual(parse("```text\nquoted\n```  \nprose\n")[2], [])

    def test_find_run_finds_whole_lines_in_a_row_and_counts_from_1(self):
        text = "a\nb\nc\nb\nc\nd"
        self.assertEqual(find_run(("b", "c"), text), 2)
        self.assertEqual(find_run(("b", "c", "d"), text), 4)
        self.assertEqual(find_run(("a",), text), 1)
        self.assertIsNone(find_run(("c", "b", "a"), text))
        self.assertIsNone(find_run(("b", "d"), text))

    def test_find_run_does_not_match_a_part_of_a_line(self):
        self.assertIsNone(find_run(("all clients",), OUTPUT))
        self.assertIsNone(find_run(("all clients  2,426    2,000",), OUTPUT))
        self.assertEqual(find_run(("  all clients  2,426    2,000",), OUTPUT), 4)


class OutputBlockTest(unittest.TestCase):
    def test_a_block_of_whole_output_lines_in_a_row_passes(self):
        report = check(
            fenced(
                "text", "  slice        matched  drawn", "  all clients  2,426    2,000"
            )
        )
        self.assertEqual(report.problems, [])
        self.assertIn("  block at line 7: output lines 3 to 4", report.facts)
        self.assertIn(
            "output blocks: 1 of 1 match the output of walkthrough.py byte for byte",
            report.facts,
        )

    def test_one_changed_digit_fails(self):
        report = check(fenced("text", "  all clients  2,427    2,000"))
        self.assertEqual(len(report.problems), 1)
        self.assertIn("block at line 7", report.problems[0])
        self.assertIn("not a run of lines of the output", report.problems[0])

    def test_changed_spacing_fails(self):
        for line in ("all clients  2,426    2,000", "  all clients  2,426    2,000 "):
            with self.subTest(line=line):
                self.assertEqual(len(check(fenced("text", line)).problems), 1)

    def test_lines_that_are_not_next_to_each_other_in_the_output_fail(self):
        report = check(
            fenced("text", "  all clients  2,426    2,000", "Spread of 3 runs: 6.61%")
        )
        self.assertEqual(len(report.problems), 1)

    def test_a_changed_output_line_in_any_other_kind_of_code_block_fails(self):
        changed = "  candidate  NDCG@10  -1.54%  [-1.56%, +0.02%]  noise"
        good = "  candidate  NDCG@10  -1.54%  [-1.56%, +0.02%]  signal"
        self.assertNotIn(changed, OUTPUT)
        self.assertIn(good, OUTPUT)
        for body in (
            f"~~~text\n{changed}\n~~~",
            f"   ```text\n{changed}\n   ```",
            f"    {changed}",
            f" \t{changed}",
            f"<pre>{changed}</pre>",
            f"<pre\n>\n{changed}\n</pre\n>",
            f"> ```text\n> {changed}\n> ```",
            f">     {changed}",
            f"- ```text\n  {changed}\n  ```",
            f"```text\n{good}\n```text\n{changed}\n```",
        ):
            with self.subTest(body=body):
                self.assertNotEqual(check(body).problems, [])

    def test_an_article_with_windows_line_ends_is_read_like_any_other(self):
        body = fenced(
            "text", "  all clients  2,426    2,000", "  mobile       991      991"
        )
        windows = article(body).replace("\n", "\r\n")
        self.assertEqual(verify(windows, OUTPUT, min_words=0).problems, [])

    def test_an_empty_block_fails(self):
        for body in ("```text\n```", "```bash\n   \n```", "```python\n\n\n```"):
            with self.subTest(body=body):
                self.assertEqual(
                    check(body).problems, ["block at line 7: the block is empty"]
                )

    def test_a_block_with_another_language_or_none_fails(self):
        for language in ("", "console", "json", "py"):
            with self.subTest(language=language):
                report = check(fenced(language, "Spread of 3 runs: 6.61%"))
                self.assertEqual(len(report.problems), 1)
                self.assertIn(f"the language is {language!r}", report.problems[0])


class CodeBlockTest(unittest.TestCase):
    SOURCE = (FOLDER / "metrics.py").read_text().split("\n")

    def lines_of(self, first_line, count):
        start = self.SOURCE.index(first_line)
        return self.SOURCE[start : start + count]

    def test_a_run_of_whole_lines_of_one_source_file_passes(self):
        lines = self.lines_of("def wrp_at_k(grades: list[int], k: int) -> float:", 3)
        report = check(fenced("python", *lines))
        self.assertEqual(report.problems, [])
        self.assertTrue(
            any(
                fact.startswith("  block at line 7: metrics.py lines ")
                for fact in report.facts
            ),
            report.facts,
        )

    def test_one_changed_character_in_the_code_fails(self):
        lines = self.lines_of("def wrp_at_k(grades: list[int], k: int) -> float:", 3)
        lines[2] = lines[2].replace("grade / rank", "grade * rank")
        report = check(fenced("python", *lines))
        self.assertEqual(len(report.problems), 1)
        self.assertIn("not a run of lines of a source file", report.problems[0])

    def test_lines_of_two_source_files_in_one_block_fail(self):
        other = (FOLDER / "noise.py").read_text().split("\n")
        lines = [self.SOURCE[0], other[0]]
        self.assertNotEqual(lines[0], lines[1])
        self.assertEqual(len(check(fenced("python", *lines)).problems), 1)

    def test_code_that_no_source_file_has_fails(self):
        report = check(fenced("python", "def ndcg(page):", "    return 1.0"))
        self.assertEqual(len(report.problems), 1)


class CommandBlockTest(unittest.TestCase):
    def test_the_commands_of_the_repository_pass(self):
        report = check(
            fenced(
                "bash",
                f"git clone {REPOSITORY}",
                "cd reproducible-evaluations-demo",
                "python3 book_library/walkthrough.py",
                "python3 book_library/walkthrough.py trace fix",
                "python3 -m unittest discover -s book_library/tests",
                "python3 book_library/pipeline_figure.py",
                "python3 book_library/verify_article.py path/to/article.md",
                "python3 book_library/verify_article.py draft.md --no-bio-and-figure",
                "python3 book_library/verify_article.py --claims v6-article.md",
                "python3 book_library/verify_article.py a.md --min-words 0 --max-words 3000",
            )
        )
        self.assertEqual(report.problems, [])
        self.assertIn(
            "command blocks: 1 of 1 hold only commands that this script knows",
            report.facts,
        )

    def test_any_other_command_fails_and_is_named(self):
        for line in (
            "pip install search-eval",
            "python3 walkthrough.py",
            "python3 book_library/walkthrough.pyc",
            "python3 book_library/walkthrough.pytrace",
            "python3 book_library/walkthrough.py && rm -rf results",
            "python3 -m unittest discover -s tests",
            "python3 book_library/verify_article.py",
            "python3 book_library/verify_article.py 31.7%",
            "python3 book_library/verify_article.py2.md",
            "python3 book_library/verify_article.py 'a.md'",
            "python3 book_library/verify_article.py ~/a.md",
            "python3 book_library/verify_article.py a.md --min-words $N",
            "python3 book_library/verify_article.py a.md # a note",
            "python3 book_library/verify_article.py article.txt",
            "python3 book_library/verify_article.py a.md b.md",
            "python3 book_library/verify_article.py a.md --fast",
            "python3 book_library/verify_article.py a.md --no-bio",
            "python3 book_library/verify_article.py a.md --claim",
            "python3 book_library/verify_article.py a.md --max-words many",
            "python3 book_library/verify_article.py --help",
            "python3 book_library/verify_article.py >book_library/walkthrough.py",
            "python3 book_library/verify_article.py a.md > report.md",
            "python3 book_library/walkthrough.py trace | tee out.md",
            "python3 book_library/walkthrough.py; cd reproducible-evaluations-demo",
        ):
            with self.subTest(line=line):
                report = check(fenced("bash", line))
                self.assertEqual(
                    report.problems, [f"block at line 7: unknown command {line!r}"]
                )

    def test_a_clone_of_another_repository_fails(self):
        line = f"git clone {REPOSITORY}-fork"
        self.assertIn(
            f"block at line 7: unknown command {line!r}",
            check(fenced("bash", line)).problems,
        )

    def test_the_command_has_only_the_options_that_its_help_lists(self):
        parser = verify_article._parser(verify_article.argparse.ArgumentParser)
        options = {name for action in parser._actions for name in action.option_strings}
        self.assertEqual(
            options,
            {
                "-h",
                "--help",
                "--min-words",
                "--max-words",
                "--no-bio-and-figure",
                "--claims",
            },
        )

    def test_a_section_that_the_walkthrough_does_not_have_fails(self):
        report = check(fenced("bash", "python3 book_library/walkthrough.py latency"))
        self.assertEqual(len(report.problems), 1)


class NumberTest(unittest.TestCase):
    def problems(self, sentence):
        return check(sentence).problems

    def test_a_number_that_the_demo_printed_passes(self):
        self.assertEqual(self.problems("The log has 14 days. The spread is 6.61%."), [])

    def test_a_number_may_lack_the_sign_and_the_thousands_separator_of_the_output(
        self,
    ):
        self.assertEqual(
            self.problems("It falls by 1.54% and draws 2000 of 2,426."), []
        )

    def test_a_signed_number_may_lack_the_thousands_separator_of_the_output(self):
        output = "== 1. Changes ==\ndelta  +1,234  -5,678\n"
        for sentence in ("It gains +1,234 points.", "It gains +1234 and loses -5,678."):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    verify(article(sentence), output, min_words=0).problems, []
                )
        self.assertEqual(
            len(verify(article("It loses -1,234."), output, min_words=0).problems), 1
        )

    def test_a_number_with_a_sign_needs_that_sign_in_the_output(self):
        self.assertEqual(self.problems("From -1.56% to +0.02%, mean -1.54%."), [])
        for number in ("+1.54%", "-0.02%", "+6.61%", "-6.61%", "+2,426"):
            with self.subTest(number=number):
                self.assertEqual(
                    self.problems(f"The change is {number}."),
                    [
                        (
                            f"line 7: the number {number} is not a number"
                            " that walkthrough.py printed with that sign"
                        )
                    ],
                )

    def test_a_sign_that_stands_apart_from_its_number_fails(self):
        for sentence in (
            "The score changes by - 1.54% there.",
            "The score changes by + 1.54% there.",
            "The score - the mean - fell.",
            "The score -- the mean -- fell.",
        ):
            with self.subTest(sentence=sentence):
                problems = self.problems(sentence)
                self.assertEqual(len(problems), 1)
                self.assertIn("a - or a + that stands alone", problems[0])
        for sentence in (
            "- A bullet with a well-known word.",
            "> - A quoted bullet.",
            "DCG adds `(2^grade - 1) / log2(rank + 1)` per result.",
            "The range is -1.56% to +0.02%.",
            "Run it with the option --claims.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(self.problems(sentence), [])

    def test_a_number_in_a_command_block_does_not_make_the_number_printed(self):
        command = fenced("bash", "python3 book_library/verify_article.py v77.md")
        report = check(f"The score rises by 77%.\n\n{command}")
        self.assertEqual(
            report.problems,
            ["line 7: the number 77% is not a number that walkthrough.py printed"],
        )

    def test_a_number_in_a_code_block_does_not_make_the_number_printed(self):
        source = (FOLDER / "verify_article.py").read_text().split("\n")
        line = next(line for line in source if line.startswith("MAX_WORDS = "))
        report = check(f"The fix gains 2,800 points.\n\n{fenced('python', line)}")
        self.assertEqual(
            report.problems,
            ["line 7: the number 2,800 is not a number that walkthrough.py printed"],
        )

    def test_a_number_that_starts_a_line_in_the_middle_of_a_paragraph_is_checked(self):
        self.assertEqual(
            self.problems("The spread of the runs is\n4242. That is high."),
            ["line 8: the number 4242 is not a number that walkthrough.py printed"],
        )
        self.assertEqual(self.problems("Intro.\n\n4242. First item.\n4243. Next."), [])
        self.assertEqual(self.problems("- A bullet.\n4242. An item."), [])

    def test_a_number_in_a_block_that_does_not_match_is_not_a_quoted_number(self):
        report = check(
            "The spread is 6.62%.\n\n" + fenced("text", "Spread of 3 runs: 6.62%")
        )
        self.assertEqual(len(report.problems), 2)
        self.assertIn(
            "line 7: the number 6.62% is not a number that walkthrough.py printed",
            report.problems,
        )

    def test_a_number_that_the_demo_did_not_print_fails_with_its_line(self):
        self.assertEqual(
            self.problems("The spread is 6.62%."),
            ["line 7: the number 6.62% is not a number that walkthrough.py printed"],
        )

    def test_a_percent_sign_is_part_of_the_number(self):
        self.assertEqual(len(self.problems("The spread is 6.61.")), 1)
        self.assertEqual(len(self.problems("The slice has 991% of them.")), 1)

    def test_another_precision_is_another_number(self):
        self.assertEqual(len(self.problems("The spread is 6.6%.")), 1)
        self.assertEqual(len(self.problems("The value is 123.60.")), 1)

    def test_a_number_in_brackets_quotes_or_code_font_is_checked_too(self):
        self.assertEqual(self.problems('It matched (2,426), "991", and `14`.'), [])
        self.assertEqual(len(self.problems("It matched (2,427).")), 1)
        self.assertEqual(len(self.problems("It matched `992`.")), 1)

    def test_a_number_in_a_table_row_is_checked(self):
        self.assertEqual(self.problems("| slice | matched |\n| mobile | 991 |"), [])
        self.assertEqual(len(self.problems("| slice | matched |\n| mobile | 990 |")), 1)

    def test_a_number_word_is_checked_as_its_number(self):
        self.assertEqual(self.problems("The demo has three runs."), [])
        self.assertEqual(
            self.problems("The demo has Seven runs."),
            [
                (
                    "line 7: the number word 'seven' is not a number"
                    " that walkthrough.py printed"
                )
            ],
        )

    def test_a_number_word_above_twelve_is_checked_too(self):
        self.assertEqual(self.problems("The log has fourteen days."), [])
        for words, number in (
            ("thirteen", "13"),
            ("Twenty-eight", "28"),
            ("twenty nine", "29"),
            ("ninety", "90"),
            ("thirty-one", "31"),
            ("a hundred", "100"),
            ("one hundred", "100"),
            ("two dozen", "24"),
            ("two hundred thousand", "200000"),
        ):
            with self.subTest(words=words):
                spelled = words.lower().replace("-", " ").removeprefix("a ")
                self.assertEqual(
                    spelled_numbers(words.split()),
                    [(int(words.startswith("a ")), spelled, number)],
                )
                self.assertEqual(
                    self.problems(f"The sample has {words} requests."),
                    [
                        (
                            f"line 7: the number word {spelled!r} is not a number"
                            " that walkthrough.py printed"
                        )
                    ],
                )

    def test_each_number_word_spells_its_number(self):
        spelled = {
            "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
            "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
            "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
            "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
            "seventy": 70, "eighty": 80, "ninety": 90, "dozen": 12,
            "hundred": 100, "thousand": 1000, "million": 1000000,
            "twenty one": 21, "ninety nine": 99, "two million": 2000000,
            "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
            "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
            "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
            "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
            "sixtieth": 60, "seventieth": 70, "eightieth": 80, "ninetieth": 90,
            "hundredth": 100, "thousandth": 1000, "twenty second": 22,
            "thirty first": 31,
        }  # fmt: skip
        for words, number in spelled.items():
            with self.subTest(words=words):
                self.assertEqual(
                    spelled_numbers(words.split()), [(0, words, str(number))]
                )

    def test_a_number_word_inside_a_longer_word_and_an_ordinal_are_checked(self):
        for sentence, spelled in (
            ("It is a nineteen-pair comparison.", "nineteen"),
            ("It is the thirteenth of the queries.", "thirteenth"),
            ("It has thirteen/fourteen pairs.", "thirteen"),
            ("It gains thirteen% there.", "thirteen"),
            ("It is the twenty-first run.", "twenty first"),
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    self.problems(sentence),
                    [
                        (
                            f"line 7: the number word {spelled!r} is not a number"
                            " that walkthrough.py printed"
                        )
                    ],
                )
        self.assertEqual(
            self.problems("It is the third run of a fourteen-day log."), []
        )

    def test_number_words_that_spell_a_printed_number_together_pass(self):
        self.assertEqual(self.problems("It draws two thousand requests."), [])
        self.assertEqual(self.problems("It draws two\nthousand requests."), [])
        self.assertEqual(
            self.problems("It draws twenty\nnine requests."),
            [
                (
                    "line 7: the number word 'twenty nine' is not a number"
                    " that walkthrough.py printed"
                )
            ],
        )

    def test_a_word_that_ends_a_clause_ends_the_number(self):
        words = ["two,", "three.", "Twenty,", "nine"]
        self.assertEqual(
            [value for _, _, value in spelled_numbers(words)], ["2", "3", "20", "9"]
        )

    def test_one_and_words_that_only_look_like_numbers_are_not_number_words(self):
        words = [
            "one",
            "first",
            "second",
            "twice",
            "tent",
            "well-known",
            "hundreds",
            "one",
        ]
        self.assertEqual(spelled_numbers(words), [])
        self.assertEqual(self.problems("One run is the first one."), [])
        self.assertEqual(self.problems("The second phase keeps the first page."), [])

    def test_a_term_with_a_digit_passes_when_the_output_has_it(self):
        self.assertEqual(self.problems("NDCG@10 and p99.9 are terms."), [])

    def test_a_term_that_is_only_a_part_of_a_longer_term_fails(self):
        self.assertTrue(has_term("NDCG@10", OUTPUT))
        for term in ("NDCG@1", "DCG@10", "p9"):
            with self.subTest(term=term):
                self.assertFalse(has_term(term, OUTPUT))
                self.assertEqual(
                    self.problems(f"The team tracks {term} too."),
                    [
                        (
                            f"line 7: {term!r} is neither in the output of"
                            " walkthrough.py nor in a source file"
                        )
                    ],
                )

    def test_a_term_ends_where_a_letter_a_digit_an_underscore_or_a_decimal_follows(
        self,
    ):
        for text, term in (
            ("p99.9  123.6", "p99"),
            ("the p99, and", "p9"),
            ("took_ms", "took"),
            ("wrp_at_k", "at"),
            ("ranker-v3", "rank"),
            ("v10", "v1"),
        ):
            with self.subTest(text=text, term=term):
                self.assertFalse(has_term(term, text))
        for text, term in (
            ("the p99, and", "p99"),
            ("p99. Next", "p99"),
            ("(took_ms)", "took_ms"),
            ("ranker-v3", "ranker"),
            ("grade / rank.", "grade / rank"),
        ):
            with self.subTest(text=text, term=term):
                self.assertTrue(has_term(term, text))

    def test_a_term_that_only_this_script_has_fails(self):
        self.assertIn("5x", BIO)
        self.assertEqual(
            self.problems("The fix is 5x faster."),
            [
                (
                    "line 7: '5x' is neither in the output of walkthrough.py"
                    " nor in a source file"
                )
            ],
        )
        self.assertEqual(len(self.problems("The `MAX_WORDS` limit is high.")), 1)

    def test_a_code_span_must_be_one_pair_of_backticks_on_one_line(self):
        self.assertEqual(
            self.problems("WRP adds `grade *\nrank` per result."),
            [
                "line 7: a code span must open and close on one line",
                "line 8: a code span must open and close on one line",
            ],
        )
        self.assertEqual(
            self.problems("WRP adds ``rank ` rank`` per result."),
            ["line 7: a code span must use one backtick on each side"],
        )

    def test_a_code_span_passes_when_the_output_or_a_source_file_has_it(self):
        self.assertIn("all clients", OUTPUT)
        self.assertEqual(self.problems("The slice is `all clients`."), [])
        self.assertFalse(has_term("Spread of 3 runs", verify_article.demo_sources()))
        self.assertEqual(self.problems("The line is `Spread of 3 runs`."), [])
        self.assertEqual(self.problems("WRP adds `grade / rank` per result."), [])
        report = check("WRP adds `grade / rank` in `wrp_at_k`.")
        self.assertIn("code spans: 2, each in the output or a source", report.facts)

    def test_a_code_span_that_nothing_has_fails(self):
        for span in ("grade * rank", "all client", "wrp_at"):
            with self.subTest(span=span):
                self.assertEqual(
                    self.problems(f"The code says `{span}`."),
                    [
                        (
                            f"line 7: the code span `{span}` is neither in the output"
                            " of walkthrough.py nor in a source file"
                        )
                    ],
                )

    def test_a_term_with_a_digit_passes_when_only_a_source_file_has_it(self):
        self.assertNotIn("log2(i", OUTPUT)
        self.assertEqual(self.problems("The discount is `log2(i + 1)`."), [])

    def test_a_term_with_a_digit_that_nothing_has_fails(self):
        self.assertEqual(
            self.problems("The team tracks MRR@77 too."),
            [
                (
                    "line 7: 'MRR@77' is neither in the output of walkthrough.py"
                    " nor in a source file"
                )
            ],
        )

    def test_a_number_joined_to_a_word_is_a_term_and_not_a_number(self):
        self.assertEqual(len(self.problems("The 14-day log is long.")), 1)
        self.assertEqual(len(self.problems("It took 14ms.")), 1)

    def test_the_marker_of_a_numbered_list_is_not_a_number_of_the_prose(self):
        self.assertEqual(self.problems("77. Do the queries match?"), [])
        self.assertEqual(self.problems("## 77. Do the queries match?"), [])
        self.assertEqual(len(self.problems("Question 77 is the last one.")), 1)
        self.assertEqual(len(self.problems("## Question 77")), 1)

    def test_statements_drop_list_numbers_link_targets_and_urls(self):
        prose = [
            (1, "## 3. A heading"),
            (2, ""),
            (3, "1. An item with [a link](figure-9.png)."),
            (4, "2. An item with https://example.com/77 in it."),
            (5, "A line that ends a sentence with the number"),
            (6, "9. Then more text."),
            (8, "5. A line after a block."),
        ]
        self.assertEqual(
            [line for _, line in statements(prose)],
            [
                "A heading",
                "",
                "An item with [a link].",
                "An item with  in it.",
                "A line that ends a sentence with the number",
                "9. Then more text.",
                "A line after a block.",
            ],
        )

    def test_the_target_of_a_link_is_not_checked(self):
        self.assertEqual(
            self.problems(f"See [the demo]({REPOSITORY}/tree/main/v77)."), []
        )

    def test_the_numbers_of_the_bio_are_not_checked(self):
        for number in ("50%", "75%", "5x"):
            self.assertIn(number, BIO)
            self.assertNotIn(number, OUTPUT)
        self.assertEqual(check("No number here.").problems, [])

    def test_an_allowed_number_passes_and_is_named_with_its_reason(self):
        report = check("The demo needs Python 3.10 or newer.")
        self.assertEqual(report.problems, [])
        self.assertIn(
            "  allowed: 3.10, the oldest Python version that the demo supports",
            report.facts,
        )

    def test_the_report_says_where_each_number_was_found(self):
        report = check(
            "The spread is 6.61%, after 14 days.\n\n"
            + fenced("text", "Spread of 3 runs: 6.61%")
        )
        self.assertEqual(report.problems, [])
        self.assertIn(
            "numbers in the prose: 1 are in a quoted block,"
            " 2 are only in the output of walkthrough.py, 0 are allowed by name",
            report.facts,
        )
        self.assertIn("  only in the output: 1, 14", report.facts)


class StyleTest(unittest.TestCase):
    def test_a_dash_or_a_curly_quote_fails_with_its_line_and_code_point(self):
        cases = {
            "The score \u2014 the mean \u2014 fell.": "line 7: not printable ASCII: U+2014",
            "The range is 1\u20132.": "line 7: not printable ASCII: U+2013",
            "The \u201cscore\u201d fell.": "line 7: not printable ASCII: U+201C, U+201D",
        }
        for sentence, problem in cases.items():
            with self.subTest(sentence=sentence):
                self.assertIn(problem, check(sentence).problems)

    def test_a_character_outside_ascii_in_a_block_fails_too(self):
        report = check(fenced("text", "Spread of 3 runs: 6.61\u2030"))
        self.assertIn("line 8: not printable ASCII: U+2030", report.problems)

    def test_a_control_character_fails(self):
        for character, name in (
            ("\x08", "U+0008"),
            ("\x1b", "U+001B"),
            ("\x7f", "U+007F"),
        ):
            with self.subTest(name=name):
                self.assertIn(
                    f"line 7: not printable ASCII: {name}",
                    check(f"The score{character} fell.").problems,
                )

    def test_a_banned_phrase_fails_whatever_its_case(self):
        for sentence, phrase in (
            ("Let us delve into search.", "delve"),
            ("In today's fast-paced world, search matters.", "in today's"),
            ("The search Landscape changed.", "landscape"),
            ("It is not just a score, it is a signal.", "not just"),
            ("This is a game-changer.", "game-changer"),
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(f"banned phrase: {phrase!r}", check(sentence).problems)

    def test_a_banned_phrase_inside_a_longer_word_passes(self):
        self.assertEqual(
            check("The fosterling met a landscaper and an elevator.").problems, []
        )

    def test_a_banned_word_with_a_common_ending_fails(self):
        for word, phrase in (
            ("leverages", "leverage"),
            ("leveraging", "leverage"),
            ("utilized", "utilize"),
            ("delving", "delve"),
            ("robustly", "robust"),
            ("seamlessly", "seamless"),
            ("unlocks", "unlock"),
            ("showcased", "showcase"),
        ):
            with self.subTest(word=word):
                self.assertEqual(
                    check(f"The team {word} the search.").problems,
                    [f"banned phrase: {phrase!r}"],
                )

    def test_a_banned_phrase_that_is_split_over_two_lines_fails(self):
        self.assertIn(
            "banned phrase: 'in order to'",
            check("The team sampled the log in\norder to measure it.").problems,
        )

    def test_a_banned_phrase_that_a_link_splits_fails(self):
        for sentence in (
            "The team sampled [the log in](README.md) order to measure it.",
            "The team sampled [the log in][log] order to measure it.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(
                    check(sentence).problems, ["banned phrase: 'in order to'"]
                )

    def test_a_banned_phrase_with_emphasis_marks_inside_fails(self):
        for sentence in (
            "The team sampled the log in *order* to measure it.",
            "The team sampled the log in _order_ to measure it.",
            "This is a **game**-changer.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(len(check(sentence).problems), 1)
                self.assertIn("banned phrase: ", check(sentence).problems[0])

    def test_an_html_entity_or_tag_fails(self):
        for sentence, problem in (
            ("The score&nbsp;&mdash; the mean.", "line 7: HTML entity: &nbsp;"),
            ("The score&nbsp;&mdash; the mean.", "line 7: HTML entity: &mdash;"),
            ("A dash &#8212; here.", "line 7: HTML entity: &#8212;"),
            ("A dash &#x2014; here.", "line 7: HTML entity: &#x2014;"),
            ("A dash &#X2014; here.", "line 7: HTML entity: &#X2014;"),
            ("The <PRE>score</PRE> fell.", "line 7: HTML tag: <PRE>"),
            ("The score</pre> fell.", "line 7: HTML tag: </pre>"),
            ("The score</pre\n> fell.", "line 7: HTML tag: </pre >"),
            ("A <?php tag.", "line 7: HTML tag: <?"),
            ("The <b>score</b> fell.", "line 7: HTML tag: <b>"),
            ("A break<br/>here.", "line 7: HTML tag: <br/>"),
            ("A note. <!-- hidden -->", "line 7: HTML tag: <!--"),
            ('An image.\n<img\nsrc="x.png">', 'line 8: HTML tag: <img src="x.png">'),
        ):
            with self.subTest(sentence=sentence):
                self.assertIn(problem, check(sentence).problems)

    def test_a_comparison_sign_or_an_ampersand_in_the_prose_passes(self):
        self.assertEqual(
            check("The cutoff drops rank 14 > top 3, and R&D is < happy.").problems, []
        )
        self.assertEqual(
            check("The cutoff keeps 3 <rank 14 or above> 3 records.").problems, []
        )

    def test_a_link_in_angle_brackets_to_the_repository_passes(self):
        self.assertEqual(check(f"The demo is at <{REPOSITORY}>.").problems, [])
        self.assertEqual(
            check("The demo is at <https://example.com/x>.").problems,
            ["link to another site: https://example.com/x"],
        )

    def test_a_placeholder_fails(self):
        for sentence, mark in (
            ("[ANISH: add a number here]", "[ANISH"),
            ("[anish: add a number here]", "[ANISH"),
            ("TODO: explain the metric.", "TODO"),
            ("The value is TBD.", "TBD"),
            ("Lorem ipsum dolor sit amet.", "lorem ipsum"),
        ):
            with self.subTest(mark=mark):
                self.assertIn(f"placeholder: {mark!r}", check(sentence).problems)

    def test_a_word_that_only_contains_a_placeholder_passes(self):
        self.assertEqual(
            check("A mastodon wrote a todo list in a FIXMEUP mood.").problems, []
        )

    def test_a_link_to_another_site_fails_and_a_link_to_the_repository_passes(self):
        self.assertEqual(check(f"See [the demo]({REPOSITORY}).").problems, [])
        self.assertEqual(
            check("See [the docs](https://example.com/docs).").problems,
            ["link to another site: https://example.com/docs"],
        )

    def test_a_link_in_any_other_form_to_another_site_fails(self):
        for link, problem in (
            (
                "[docs](HTTPS://example.com)",
                "link to another site: HTTPS://example.com",
            ),
            ("[docs](//example.com/x)", "link to another site: //example.com/x"),
            ("see www.example.com.", "link to another site: www.example.com"),
            (
                "<ftp://example.com/file>",
                "link to another site: ftp://example.com/file",
            ),
            (
                f"[fork]({REPOSITORY}-fork)",
                f"link to another site: {REPOSITORY}-fork",
            ),
            (
                f"[fork]({REPOSITORY}.example.com/x)",
                f"link to another site: {REPOSITORY}.example.com/x",
            ),
            (
                f"[other]({REPOSITORY}/../../other/repo)",
                f"link to another site: {REPOSITORY}/../../other/repo",
            ),
            (
                "[x]\n\n[x]: https://example.com/x",
                "link to another site: https://example.com/x",
            ),
        ):
            with self.subTest(link=link):
                self.assertIn(problem, check(f"Read {link}").problems)

    def test_a_link_target_that_is_no_url_and_no_file_fails(self):
        for target in (
            "mailto:someone@example.com",
            "/etc/passwd",
            "javascript:x",
            "http:example.com/x",
            "https\\://example.com/x",
        ):
            problem = f"link that is not to the repository or to a file: {target!r}"
            with self.subTest(target=target):
                self.assertIn(problem, check(f"Read [this]({target}).").problems)
                self.assertIn(
                    problem, check(f"Read [this][x].\n\n[x]: {target}").problems
                )

    def test_a_link_with_a_title_fails(self):
        for body in (
            'See [it](README.md "the score rises by 99%").',
            "See [it](README.md 'a title').",
            'See [it][x].\n\n[x]: README.md "a title"',
        ):
            with self.subTest(body=body):
                problems = check(body).problems
                self.assertEqual(len(problems), 1)
                self.assertIn(
                    "a link with a title. No check reads the title", problems[0]
                )

    def test_a_link_to_a_page_of_the_repository_or_to_a_local_file_passes(self):
        owner = REPOSITORY.replace("anishw95", "Anishw95").replace("https", "HTTPS")
        body = (
            f"See [the folder]({REPOSITORY}/tree/main/book_library),"
            f" the clone address {REPOSITORY}.git, [the figure](images/figure-1.png),"
            " [the tests](book_library/README.md#run-the-tests),"
            f" [question 1](#1-do-the-queries-match), and [the demo]({owner}).\n\n"
            f"[demo]: {REPOSITORY}/blob/main/README.md"
        )
        self.assertEqual(check(body).problems, [])

    def test_the_style_fact_is_reported_only_when_the_style_passes(self):
        fact = (
            "style: printable ASCII only, no banned phrase, no placeholder, no HTML,"
            " no link to another site"
        )
        self.assertIn(fact, check("A plain sentence.").facts)
        self.assertNotIn(fact, check("Let us delve into search.").facts)

    def test_a_long_sentence_is_a_warning_and_not_a_problem(self):
        long = "Word " + " ".join(["word"] * 30) + "."
        report = check(f"A short sentence. {long} Another short sentence.")
        self.assertEqual(report.problems, [])
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("line 7: a sentence of 31 words", report.warnings[0])
        self.assertEqual(check("Word " + " ".join(["word"] * 29) + ".").warnings, [])
        self.assertEqual(check("**A bold start.** " + long[:-6] + ".").warnings, [])


class LengthTest(unittest.TestCase):
    BODY = " ".join(["word"] * 100) + "\n\n" + fenced("text", "Spread of 3 runs: 6.61%")

    def words(self, report):
        return next(fact for fact in report.facts if fact.startswith("length: "))

    def test_the_report_counts_the_prose_and_the_blocks_apart(self):
        report = verify(
            self.BODY, OUTPUT, min_words=0, max_words=10**6, bio_and_figure=False
        )
        self.assertEqual(
            self.words(report),
            "length: 100 words of prose (the limits are 0 and 1,000,000),"
            " and 5 words in blocks",
        )

    def test_a_word_is_a_run_of_characters_with_a_letter_or_a_digit(self):
        report = verify(
            "a - b | c :---- 1 ## d", OUTPUT, min_words=0, bio_and_figure=False
        )
        self.assertIn("length: 5 words of prose", self.words(report))

    def test_too_little_prose_fails(self):
        report = verify(self.BODY, OUTPUT, min_words=101, bio_and_figure=False)
        self.assertEqual(report.problems, ["the prose has 100 words, fewer than 101"])
        passing = verify(self.BODY, OUTPUT, min_words=100, bio_and_figure=False)
        self.assertEqual(passing.problems, [])

    def test_too_much_prose_fails_and_the_words_in_blocks_do_not_count(self):
        report = verify(
            self.BODY, OUTPUT, min_words=0, max_words=99, bio_and_figure=False
        )
        self.assertEqual(report.problems, ["the prose has 100 words, more than 99"])
        passing = verify(
            self.BODY, OUTPUT, min_words=0, max_words=100, bio_and_figure=False
        )
        self.assertEqual(passing.problems, [])

    def test_the_default_limits_are_2200_and_2800_words_of_prose(self):
        self.assertEqual(
            (verify_article.MIN_WORDS, verify_article.MAX_WORDS), (2200, 2800)
        )
        block = fenced("text", "Spread of 3 runs: 6.61%")
        for prose_words, problems in (
            (2199, ["the prose has 2,199 words, fewer than 2,200"]),
            (2200, []),
            (2800, []),
            (2801, ["the prose has 2,801 words, more than 2,800"]),
        ):
            with self.subTest(prose_words=prose_words):
                body = " ".join(["word"] * prose_words) + "\n\n" + block
                report = verify(body, OUTPUT, bio_and_figure=False)
                self.assertEqual(report.problems, problems)


class ClaimsTest(unittest.TestCase):
    def test_each_sentence_with_a_number_is_paired_with_the_lines_that_print_it(self):
        found = claims(
            "The mobile slice matched 991 requests. No number here.\n"
            "The candidate falls by 1.54%, and three runs spread by 6.61%.",
            OUTPUT,
        )
        self.assertEqual(
            found,
            [
                "line 1: The mobile slice matched 991 requests.",
                "    output line 5: mobile       991      991",
                "line 2: The candidate falls by 1.54%, and three runs spread by 6.61%.",
                "    output line 9: Spread of 3 runs: 6.61%",
                "    output line 7: candidate  NDCG@10  -1.54%  [-1.56%, +0.02%]  signal",
            ],
        )

    def test_among_lines_with_the_same_numbers_the_one_that_shares_words_wins(self):
        found = claims("The mobile slice drew 991 requests.", "all 991\nmobile 991\n")
        self.assertEqual(found[1], "    output line 2: mobile 991")

    def test_among_lines_that_are_equal_the_first_wins(self):
        found = claims("The slice drew 991 requests.", "mobile 991\nmobile 991 again\n")
        self.assertEqual(found[1], "    output line 1: mobile 991")

    def test_a_number_that_the_output_does_not_have_is_named(self):
        found = claims("The slice matched 992 of 2,426 requests.", OUTPUT)
        self.assertEqual(
            found[1:],
            [
                "    output line 4: all clients  2,426    2,000",
                "    not in the output: 992",
            ],
        )

    def test_the_bio_and_the_blocks_have_no_claims(self):
        text = article(fenced("text", "Spread of 3 runs: 6.61%"))
        self.assertEqual(claims(text, OUTPUT), [])

    def test_a_number_in_the_alt_text_or_the_caption_of_a_figure_is_a_claim(self):
        figure = (
            "![The pipeline as 3 boxes.](figure-1.png)\n\n*Figure 1. It has 14 arrows.*"
        )
        self.assertEqual(
            claims(figure, OUTPUT),
            [
                "line 1: The pipeline as 3 boxes.",
                "    output line 9: Spread of 3 runs: 6.61%",
                "line 3: It has 14 arrows.",
                "    output line 2: Request log: 2,000 requests over 14 days",
            ],
        )

    def test_the_number_of_a_heading_or_of_a_list_item_is_not_a_claim(self):
        text = "## 3. What does the metric reward?\n\n3. Pick the record."
        self.assertEqual(claims(text, OUTPUT), [])

    def test_a_number_in_words_is_a_claim(self):
        self.assertEqual(
            claims("The demo has three runs.", OUTPUT),
            [
                "line 1: The demo has three runs.",
                "    output line 9: Spread of 3 runs: 6.61%",
            ],
        )
        self.assertEqual(
            claims("The demo has twenty nine runs.", OUTPUT),
            ["line 1: The demo has twenty nine runs.", "    not in the output: 29"],
        )

    def test_a_number_that_starts_a_line_in_the_middle_of_a_paragraph_is_a_claim(self):
        found = claims("The spread is\n4242. That is high.", OUTPUT)
        self.assertEqual(found, ["line 2: 4242.", "    not in the output: 4242"])


class BioAndFigureTest(unittest.TestCase):
    def test_an_article_that_ends_with_the_bio_and_has_figure_1_passes(self):
        report = check("A plain sentence.")
        self.assertEqual(report.problems, [])
        self.assertIn("bio: the last paragraph, word for word", report.facts)
        self.assertIn("figure: Figure 1 has alt text and a caption", report.facts)

    def test_the_bio_may_be_in_italics(self):
        report = verify(
            article("A plain sentence.", bio=f"*{BIO}*"), OUTPUT, min_words=0
        )
        self.assertEqual(report.problems, [])

    def test_a_bio_with_one_changed_word_fails(self):
        changed = BIO.replace("search and ML", "search and AI")
        report = verify(article("A plain sentence.", bio=changed), OUTPUT, min_words=0)
        self.assertIn(
            "the last paragraph is not the author's bio, word for word", report.problems
        )

    def test_a_bio_that_is_not_the_last_paragraph_fails(self):
        block = fenced("text", "Spread of 3 runs: 6.61%")
        for tail in ("\nOne more paragraph.\n", f"\n{block}\n"):
            with self.subTest(tail=tail):
                report = verify(
                    article("A plain sentence.") + tail, OUTPUT, min_words=0
                )
                self.assertEqual(
                    report.problems,
                    ["the last paragraph is not the author's bio, word for word"],
                )

    def test_a_figure_without_alt_text_or_without_a_caption_fails(self):
        no_alt = "![](figure-1.png)\n\n*Figure 1. The pipeline.*\n"
        no_caption = "![The pipeline as a row of boxes.](figure-1.png)\n"
        for figure, problem in (
            (no_alt, "no image with alt text, such as ![alt text](figure.png)"),
            (no_caption, 'no caption that starts with "Figure 1."'),
        ):
            with self.subTest(problem=problem):
                report = verify(
                    article("A plain sentence.", figure=figure),
                    OUTPUT,
                    min_words=0,
                )
                self.assertEqual(report.problems, [problem])

    def test_a_caption_that_is_not_right_after_the_image_fails(self):
        image = "![The pipeline as a row of boxes.](figure-1.png)\n"
        report = verify(
            article("A plain sentence.\n\n*Figure 1. The pipeline.*", figure=image),
            OUTPUT,
            min_words=0,
        )
        self.assertEqual(
            report.problems, ["the caption of Figure 1 is not right after its image"]
        )

    def test_the_checks_can_be_skipped_for_a_draft(self):
        report = verify("A draft.", OUTPUT, min_words=0, bio_and_figure=False)
        self.assertEqual(report.problems, [])

    def test_the_bio_is_the_text_that_the_author_asked_for(self):
        self.assertEqual(
            BIO,
            "Anish Walawalkar is a search and ML platform engineer. He led"
            " development of an in-house search engine that cut p99.9 latency by"
            " 50% and hardware costs by 75%, and built a GenAI prompt-generation"
            " and evaluation platform that lets product teams launch AI"
            " initiatives up to 5x faster.",
        )


class CommandTest(unittest.TestCase):
    """Runs the real command on two articles that quote the real walkthrough."""

    @classmethod
    def setUpClass(cls):
        demo = subprocess.run(
            [sys.executable, str(FOLDER / "walkthrough.py"), "intro", "dataset"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = demo.stdout.split("\n")
        quoted = lines[:2]
        catalog = next(line for line in lines if line.startswith("Catalog: "))
        number = next(word for word in catalog.split() if word.isdigit())
        good = article(
            f"The catalog has {number} records.\n\n{fenced('text', *quoted)}"
        )
        cls.directory = tempfile.TemporaryDirectory()
        cls.good = Path(cls.directory.name) / "good.md"
        cls.bad = Path(cls.directory.name) / "bad.md"
        cls.good.write_text(good)
        cls.bad.write_text(good.replace(f"has {number} records", "has 451 records"))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_verifier(self, path, *flags):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(path), *flags],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_an_article_that_quotes_the_real_output_passes(self):
        result = self.run_verifier(self.good, "--min-words", "0")
        self.assertEqual((result.returncode, result.stderr), (0, ""), result.stdout)
        self.assertIn("output blocks: 1 of 1 match", result.stdout)
        self.assertEqual(result.stdout.rstrip().split("\n")[-1], "RESULT: PASS")

    def test_an_article_with_a_number_that_the_demo_did_not_print_fails(self):
        result = self.run_verifier(self.bad, "--min-words", "0")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "PROBLEM: line 7: the number 451 is not a number that walkthrough.py printed",
            result.stdout,
        )
        self.assertEqual(
            result.stdout.rstrip().split("\n")[-1], "RESULT: FAIL (1 problems)"
        )

    def test_the_default_limits_fail_a_short_article(self):
        result = self.run_verifier(self.good)
        self.assertEqual(result.returncode, 1)
        self.assertIn("PROBLEM: the prose has ", result.stdout)
        self.assertIn(" words, fewer than 2,200", result.stdout)

    def test_the_default_limits_fail_a_long_article(self):
        long = Path(self.directory.name) / "long.md"
        long.write_text(
            self.good.read_text().replace(
                "The catalog has", " ".join(["word"] * 2801) + ". The catalog has"
            )
        )
        result = self.run_verifier(long)
        self.assertEqual(result.returncode, 1)
        self.assertIn("PROBLEM: the prose has ", result.stdout)
        self.assertIn(" words, more than 2,800", result.stdout)

    def test_claims_are_printed_on_request_and_do_not_change_the_result(self):
        result = self.run_verifier(self.good, "--min-words", "0", "--claims")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("CLAIMS: each sentence with a number", result.stdout)
        self.assertRegex(
            result.stdout,
            r"line 7: The catalog has \d+ records\.\n    output line \d+: Catalog: ",
        )
        self.assertEqual(result.stdout.rstrip().split("\n")[-1], "RESULT: PASS")

    def test_the_command_runs_without_docstrings(self):
        result = subprocess.run(
            [sys.executable, "-OO", str(SCRIPT), str(self.good), "--min-words", "0"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual((result.returncode, result.stderr), (0, ""), result.stdout)
        self.assertEqual(result.stdout.rstrip().split("\n")[-1], "RESULT: PASS")

    def test_a_walkthrough_that_fails_or_writes_to_stderr_stops_the_command(self):
        for code, stderr in ((0, "a warning\n"), (1, "")):
            broken = subprocess.CompletedProcess([], code, "Catalog: 450\n", stderr)
            printed = io.StringIO()
            with (
                mock.patch.object(
                    verify_article, "run_walkthrough", return_value=broken
                ),
                contextlib.redirect_stdout(printed),
            ):
                result = verify_article.main([str(self.good), "--min-words", "0"])
            self.assertEqual(result, 1)
            self.assertIn(
                f"walkthrough.py failed with exit code {code}", printed.getvalue()
            )
            self.assertNotIn("RESULT", printed.getvalue())

    def test_an_option_that_the_command_does_not_have_exits_with_2(self):
        result = self.run_verifier(self.good, "--min-prose-words", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments", result.stderr)


if __name__ == "__main__":
    unittest.main()
