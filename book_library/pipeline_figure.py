"""Draw Figure 1 of the article: the search pipeline and what its trace records.

    python3 book_library/pipeline_figure.py

Writes pipeline.svg next to this file. The names of the boundaries, the
cutoffs, the ranker, and the business rules come from the code of the demo,
so the figure cannot name a stage that the pipeline does not have. The
figure is one column of boundaries, 760 units wide, so that its text stays
readable in the column of an article.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from catalog import SHARDS
from pipeline import RANKER, RULES, Config
from stage_trace import BOUNDARIES

OUT = Path(__file__).resolve().parent / "pipeline.svg"
DEFAULTS = Config("defaults")
BOOSTS = " and ".join(f"{name} {boost:+.2f}" for name, _, boost in RULES)

# For each boundary: the stage that ends there, what the stage does, and what
# the trace records.
STEPS = (
    (
        "Retrieval",
        (
            f"Each of the {SHARDS} shards collects the records that share a word"
            " with the query. Stopwords and single letters do not count."
        ),
        (
            "each record, with its first-phase rank and score on the shard",
            "shards asked and shards answered",
        ),
    ),
    (
        "First-phase ranking",
        f"Each shard returns its top {DEFAULTS.shard_keep} by first-phase score.",
        ("dropped: shard cutoff, with the rank",),
    ),
    (
        "First-phase ranking",
        f"The search merges the {SHARDS} lists in score order.",
        (
            "the rank in the merged list, and the parts of the score",
            "dropped: duplicate, with the shard of the copy that stays",
        ),
    ),
    (
        "First-phase ranking",
        f"The search keeps the top {DEFAULTS.first_phase_keep}.",
        ("dropped: first-phase cutoff, with the rank",),
    ),
    (
        "Second-phase ranking",
        (
            f"{RANKER} scores those {DEFAULTS.first_phase_keep} and keeps"
            f" {DEFAULTS.second_phase_keep}."
        ),
        (
            "the model, and fallback to default scores: yes or no",
            "dropped: second-phase cutoff, with the rank",
        ),
    ),
    (
        "Business rules",
        f"The rules add boosts, and the list is sorted again: {BOOSTS}.",
        (
            "each rule that fired on a record, and its boost",
            "the boosted record that moved above another",
        ),
    ),
    (
        "Business rules",
        f"The reader sees the top {DEFAULTS.page_size}.",
        ("the ids on the page, in order",),
    ),
)

FOOTERS = (
    (
        "The trace, at every boundary",
        (
            "The count of records that are alive, the count per shard, and the count per"
            " drop reason. A list over the size cap is replaced by a marker that says"
            ' "not captured".'
        ),
    ),
    (
        "The health record, for every request",
        (
            "The time of each stage as a tree, the shards that answered, whether the"
            " ranker fell back to default scores, and whether the request timed out."
        ),
    ),
)

WIDTH, MARGIN, GAP = 760, 16, 10
STAGE_WIDTH, DOES_WIDTH = 128, 292
RECORDS_WIDTH = WIDTH - 2 * MARGIN - STAGE_WIDTH - DOES_WIDTH - 2 * GAP
STAGE_X = MARGIN
DOES_X = STAGE_X + STAGE_WIDTH + GAP
RECORDS_X = DOES_X + DOES_WIDTH + GAP
HEADER_HEIGHT, ROW_GAP, LINE, PAD = 30, 14, 16, 12
DOES_CHARS, RECORDS_CHARS, FOOTER_CHARS = 43, 43, 112
FONT = "DejaVu Sans, Verdana, Arial, sans-serif"
INK, MUTED, STROKE, STAGE_FILL, BOX_FILL, NOTE_FILL = (
    "#1f2933",
    "#52606d",
    "#9aa5b1",
    "#dbeafe",
    "#ffffff",
    "#f5f7fa",
)


def text(
    x: float, y: float, lines: list[str], size: int, color: str, weight: str = "normal"
) -> str:
    spans = "".join(
        f'<tspan x="{x}" dy="{0 if index == 0 else LINE}">{_escape(line)}</tspan>'
        for index, line in enumerate(lines)
    )
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}"'
        f' font-weight="{weight}" fill="{color}">{spans}</text>'
    )


def _escape(line: str) -> str:
    return line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x: float, y: float, width: float, height: float, fill: str) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="6"'
        f' fill="{fill}" stroke="{STROKE}"/>'
    )


def _rows() -> list[tuple[str, str, list[str], list[str], int]]:
    """Return (stage, boundary, what it does, what is recorded, height) rows."""
    rows = []
    for boundary, (stage, does, records) in zip(BOUNDARIES, STEPS):
        left = textwrap.wrap(does, DOES_CHARS)
        right = [
            line
            for record in records
            for line in textwrap.wrap(
                record, RECORDS_CHARS, initial_indent="- ", subsequent_indent="  "
            )
        ]
        height = 2 * PAD + LINE * max(len(left) + 1, len(right)) - 4
        rows.append((stage, boundary, left, right, height))
    return rows


def render() -> str:
    rows = _rows()
    tops, y = [], MARGIN + HEADER_HEIGHT
    for *_, height in rows:
        tops.append(y)
        y += height + ROW_GAP
    footers = [
        (title, textwrap.wrap(body, FOOTER_CHARS), 2 * PAD + LINE * 3 - 4)
        for title, body in FOOTERS
    ]
    total = y + sum(height + ROW_GAP for *_, height in footers) - ROW_GAP + MARGIN

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{total}"'
            f' viewBox="0 0 {WIDTH} {total}" role="img">'
        ),
        (
            "<title>The search pipeline of the library, and what the trace records at"
            " each of its stage boundaries</title>"
        ),
        f'<rect width="{WIDTH}" height="{total}" fill="#ffffff"/>',
    ]
    for x, title in (
        (STAGE_X, "Stage"),
        (DOES_X, "Boundary, and the step that ends there"),
        (RECORDS_X, "The trace records"),
    ):
        parts.append(text(x + 2, MARGIN + 16, [title], 12, MUTED, "bold"))

    spans: list[tuple[str, int, int]] = []
    for index, (stage, *_) in enumerate(rows):
        if spans and spans[-1][0] == stage:
            spans[-1] = (stage, spans[-1][1], index)
        else:
            spans.append((stage, index, index))
    for stage, first, last in spans:
        height = tops[last] + rows[last][4] - tops[first]
        parts.append(box(STAGE_X, tops[first], STAGE_WIDTH, height, STAGE_FILL))
        parts.append(
            text(
                STAGE_X + PAD,
                tops[first] + PAD + 12,
                textwrap.wrap(stage, 14),
                13,
                INK,
                "bold",
            )
        )

    for index, (_, boundary, left, right, height) in enumerate(rows):
        top = tops[index]
        parts.append(box(DOES_X, top, DOES_WIDTH, height, BOX_FILL))
        parts.append(
            text(
                DOES_X + PAD,
                top + PAD + 12,
                [f"{index + 1}. {boundary}"],
                13,
                INK,
                "bold",
            )
        )
        parts.append(text(DOES_X + PAD, top + PAD + 12 + LINE, left, 12, INK))
        parts.append(box(RECORDS_X, top, RECORDS_WIDTH, height, NOTE_FILL))
        parts.append(text(RECORDS_X + PAD, top + PAD + 12, right, 12, MUTED))
        if index:
            middle = DOES_X + DOES_WIDTH / 2
            parts.append(
                f'<path d="M{middle} {top - ROW_GAP + 2} v{ROW_GAP - 5}'
                f' m-4 -4 l4 4 l4 -4" fill="none" stroke="{INK}" stroke-width="1.5"/>'
            )

    for title, body, height in footers:
        parts.append(box(MARGIN, y, WIDTH - 2 * MARGIN, height, NOTE_FILL))
        parts.append(text(MARGIN + PAD, y + PAD + 12, [title], 13, INK, "bold"))
        parts.append(text(MARGIN + PAD, y + PAD + 12 + LINE, body, 12, INK))
        y += height + ROW_GAP
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    OUT.write_text(render())
    print(f"Wrote {OUT.name}")
