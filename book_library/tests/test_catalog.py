"""Tests for book_library/catalog.py: the records, the new collection, the
shards, and the available copies.

    python3 -m unittest discover -s book_library/tests
"""

import hashlib
import math
import os
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "book_library"))

from catalog import (
    AUDIOBOOK,
    BY_ID,
    CATALOG,
    DEMAND,
    EBOOK,
    EDITIONS,
    LARGE_PRINT,
    MOVING,
    NEW_COLLECTION,
    PRINT,
    SHARDS,
    STUDY_GUIDE,
    WORKS,
    copies_yesterday,
    shards_of,
)

NEW_IDS = [f"b{number}" for number in range(439, 451)]


def works_in_catalog_order():
    """Return (work, records of the work) pairs, by the runs of one title."""
    runs = [list(run) for _, run in groupby(CATALOG, key=lambda book: book.title)]
    return list(zip(WORKS + NEW_COLLECTION, runs))


def catalog_digest():
    rows = [(book, shards_of(book), copies_yesterday(book)) for book in CATALOG]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


class RecordsTest(unittest.TestCase):
    def test_the_catalog_has_450_records_of_133_works(self):
        self.assertEqual(len(CATALOG), 450)
        self.assertEqual(len({(book.title, book.author) for book in CATALOG}), 133)
        self.assertEqual(len(WORKS) + len(NEW_COLLECTION), 133)

    def test_the_ids_run_from_b001_to_b450_in_catalog_order(self):
        expected = [f"b{number:03}" for number in range(1, 451)]
        self.assertEqual([book.id for book in CATALOG], expected)

    def test_the_records_of_a_work_are_adjacent_and_the_works_keep_their_order(self):
        pairs = works_in_catalog_order()
        self.assertEqual(len(pairs), 133)
        for (title, author, topics, _, _), records in pairs:
            with self.subTest(work=title):
                self.assertEqual({book.title for book in records}, {title})
                self.assertEqual({book.author for book in records}, {author})
                self.assertEqual(
                    {book.topics for book in records}, {tuple(topics.split("; "))}
                )

    def test_the_editions_of_a_work_follow_its_tier_in_editions(self):
        for (title, _, _, _, tier), records in works_in_catalog_order():
            with self.subTest(work=title):
                self.assertEqual(
                    tuple(book.kind for book in records), tuple(EDITIONS[tier])
                )

    def test_an_edition_gets_its_demand_share_of_the_print_checkouts(self):
        for (title, _, _, checkouts, tier), records in works_in_catalog_order():
            if tier == "NEW":
                continue
            for book in records:
                with self.subTest(record=book.id):
                    self.assertEqual(
                        book.checkouts, round(checkouts * DEMAND[book.kind])
                    )

    def test_pride_and_prejudice_and_emma_have_the_hand_counted_checkouts(self):
        expected = {
            "b001": ("Pride and Prejudice", PRINT, 2400),
            "b002": ("Pride and Prejudice", EBOOK, 1920),
            "b003": ("Pride and Prejudice", LARGE_PRINT, 360),
            "b004": ("Pride and Prejudice", AUDIOBOOK, 1200),
            "b005": ("Pride and Prejudice", STUDY_GUIDE, 840),
            "b006": ("Emma", PRINT, 900),
            "b007": ("Emma", EBOOK, 720),
            "b008": ("Emma", AUDIOBOOK, 450),
        }
        for book_id, record in expected.items():
            book = BY_ID[book_id]
            self.assertEqual((book.title, book.kind, book.checkouts), record)


class NewCollectionTest(unittest.TestCase):
    def wells(self):
        return [book for book in CATALOG if book.author == "H. G. Wells"]

    def test_the_new_collection_is_6_works_by_h_g_wells_in_12_records(self):
        self.assertEqual([book.id for book in self.wells()], NEW_IDS)
        self.assertEqual(len({book.title for book in self.wells()}), 6)

    def test_each_new_work_has_an_ebook_and_an_audiobook(self):
        kinds = {}
        for book in self.wells():
            kinds.setdefault(book.title, []).append(book.kind)
        self.assertEqual(len(kinds), 6)
        for title, found in kinds.items():
            self.assertEqual(found, [EBOOK, AUDIOBOOK], title)

    def test_a_new_record_was_added_7_days_ago_and_is_new(self):
        for book in self.wells():
            self.assertEqual((book.added_days_ago, book.is_new), (7, True), book.id)

    def test_a_new_ebook_has_6_checkouts_and_a_new_audiobook_has_2(self):
        for book in self.wells():
            self.assertEqual(book.checkouts, {EBOOK: 6, AUDIOBOOK: 2}[book.kind])

    def test_no_record_outside_the_new_collection_is_new(self):
        self.assertEqual([book.id for book in CATALOG if book.is_new], NEW_IDS)

    def test_a_record_is_new_up_to_14_days_after_it_was_added(self):
        book = BY_ID["b001"]
        self.assertTrue(replace(book, added_days_ago=14).is_new)
        self.assertFalse(replace(book, added_days_ago=15).is_new)


class ShardsTest(unittest.TestCase):
    def test_every_record_is_on_one_of_4_shards_unless_it_is_a_moving_print(self):
        for book in CATALOG:
            with self.subTest(record=book.id):
                shards = shards_of(book)
                moving = book.kind == PRINT and book.title in MOVING
                self.assertEqual(len(shards), 2 if moving else 1)
                self.assertTrue(set(shards) <= {0, 1, 2, 3})

    def test_a_moving_record_is_on_its_shard_and_the_next_one(self):
        for book in CATALOG:
            shards = shards_of(book)
            if len(shards) == 2:
                self.assertEqual(shards[1], (shards[0] + 1) % SHARDS, book.id)

    def test_each_moving_work_has_exactly_one_record_on_two_shards(self):
        twice = [book for book in CATALOG if len(shards_of(book)) == 2]
        self.assertEqual(len(twice), len(MOVING))
        self.assertEqual({book.title for book in twice}, set(MOVING))
        self.assertEqual({book.kind for book in twice}, {PRINT})

    def test_the_shards_are_about_the_same_size(self):
        sizes = Counter(shard for book in CATALOG for shard in shards_of(book))
        self.assertEqual(set(sizes), set(range(SHARDS)))
        mean = sum(sizes.values()) / SHARDS
        for shard, size in sizes.items():
            self.assertLessEqual(abs(size - mean), 0.1 * mean, f"shard {shard}")


class CopiesTest(unittest.TestCase):
    def test_a_record_has_0_to_3_available_copies(self):
        self.assertEqual({book.copies for book in CATALOG}, {0, 1, 2, 3})

    def test_yesterday_differs_from_today_for_about_one_record_in_16(self):
        differ = sum(copies_yesterday(book) != book.copies for book in CATALOG)
        expected = len(CATALOG) / 16
        spread = 3 * math.sqrt(len(CATALOG) * (1 / 16) * (15 / 16))
        self.assertGreater(differ, 0)
        self.assertLessEqual(abs(differ - expected), spread)

    def test_where_yesterday_differs_it_flips_between_some_free_and_none_free(self):
        for book in CATALOG:
            yesterday = copies_yesterday(book)
            if yesterday != book.copies:
                with self.subTest(record=book.id):
                    self.assertNotEqual(yesterday > 0, book.copies > 0)
                    self.assertIn(yesterday, range(4))


class BookTest(unittest.TestCase):
    def test_the_label_is_the_title_and_the_kind_in_parentheses(self):
        self.assertEqual(BY_ID["b439"].label, "The War of the Worlds (ebook)")
        self.assertEqual(BY_ID["b003"].label, "Pride and Prejudice (large print)")

    def test_by_id_maps_every_id_to_its_record(self):
        self.assertEqual(len(BY_ID), len(CATALOG))
        for book in CATALOG:
            self.assertIs(BY_ID[book.id], book)


class FreshInterpreterTest(unittest.TestCase):
    def test_a_fresh_interpreter_builds_the_same_catalog_whatever_the_hash_seed(self):
        for seed in ("0", "4242"):
            with self.subTest(seed=seed):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import test_catalog; print(test_catalog.catalog_digest())",
                    ],
                    capture_output=True,
                    text=True,
                    cwd=Path(__file__).resolve().parent,
                    env={**os.environ, "PYTHONHASHSEED": seed},
                    check=False,
                    timeout=60,
                )
                self.assertEqual(
                    (result.stdout, result.stderr), (catalog_digest() + "\n", "")
                )


if __name__ == "__main__":
    unittest.main()
