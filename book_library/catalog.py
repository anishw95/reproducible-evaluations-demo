"""The catalog of a fictional online book library, and the shard of each record.

Every edition of a work is one record: a print copy, an ebook, an audiobook,
a large print copy, or a study guide. The works are real classics. The
checkout counts, the copies, and the dates are invented for the demo.

The library bought an H. G. Wells collection of ebooks and audiobooks 7 days
ago. Those records are the only new arrivals, and almost nobody has borrowed
them yet.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

SHARDS = 4
NEW_ARRIVAL_DAYS = 14

PRINT, EBOOK, LARGE_PRINT, AUDIOBOOK, STUDY_GUIDE = (
    "print",
    "ebook",
    "large print",
    "audiobook",
    "study guide",
)
KINDS = (PRINT, EBOOK, LARGE_PRINT, AUDIOBOOK, STUDY_GUIDE)

# The editions that the library holds of a work, by how much the work is read.
EDITIONS = {
    "A": KINDS,
    "B": (PRINT, EBOOK, AUDIOBOOK),
    "C": (PRINT, EBOOK),
    "NEW": (EBOOK, AUDIOBOOK),
}

# The share of the print checkouts of a work that each other edition gets.
DEMAND = {PRINT: 1.0, EBOOK: 0.8, LARGE_PRINT: 0.15, AUDIOBOOK: 0.5, STUDY_GUIDE: 0.35}

# A record of the new collection has this many checkouts after its first week.
NEW_CHECKOUTS = {EBOOK: 6, AUDIOBOOK: 2}
NEW_ADDED_DAYS_AGO = 7

# (title, author, topics, print checkouts in the last 90 days, editions)
WORKS = (
    ("Pride and Prejudice", "Jane Austen", "love stories; social satire", 2400, "A"),
    ("Emma", "Jane Austen", "love stories; social satire", 900, "B"),
    ("Sense and Sensibility", "Jane Austen", "love stories", 800, "B"),
    ("Persuasion", "Jane Austen", "love stories", 600, "B"),
    ("Northanger Abbey", "Jane Austen", "social satire", 300, "C"),
    ("Mansfield Park", "Jane Austen", "love stories", 280, "C"),
    ("Jane Eyre", "Charlotte Bronte", "love stories; coming of age", 1600, "A"),
    ("Wuthering Heights", "Emily Bronte", "love stories; gothic horror", 1400, "A"),
    ("The Tenant of Wildfell Hall", "Anne Bronte", "love stories", 200, "C"),
    ("Great Expectations", "Charles Dickens", "coming of age", 1300, "A"),
    ("A Tale of Two Cities", "Charles Dickens", "historical fiction", 1200, "A"),
    ("A Christmas Carol", "Charles Dickens", "ghost stories", 1500, "A"),
    ("Oliver Twist", "Charles Dickens", "coming of age", 900, "B"),
    ("David Copperfield", "Charles Dickens", "coming of age", 700, "B"),
    ("Bleak House", "Charles Dickens", "social satire", 300, "C"),
    ("Hard Times", "Charles Dickens", "social satire", 200, "C"),
    (
        "War and Peace",
        "Leo Tolstoy",
        "russian literature; historical fiction",
        1800,
        "A",
    ),
    ("Anna Karenina", "Leo Tolstoy", "russian literature; love stories", 1500, "A"),
    ("Crime and Punishment", "Fyodor Dostoevsky", "russian literature", 1700, "A"),
    ("The Brothers Karamazov", "Fyodor Dostoevsky", "russian literature", 900, "B"),
    ("The Idiot", "Fyodor Dostoevsky", "russian literature", 400, "C"),
    ("Fathers and Sons", "Ivan Turgenev", "russian literature", 250, "C"),
    ("First Love", "Ivan Turgenev", "russian literature; love stories", 90, "C"),
    ("Dead Souls", "Nikolai Gogol", "russian literature; social satire", 220, "C"),
    ("The Art of War", "Sun Tzu", "military strategy", 1500, "A"),
    (
        "History of the Peloponnesian War",
        "Thucydides",
        "ancient history; military strategy",
        260,
        "B",
    ),
    ("The Gallic War", "Julius Caesar", "ancient history; military strategy", 180, "C"),
    (
        "The Man in the Iron Mask",
        "Alexandre Dumas",
        "french literature; historical fiction",
        700,
        "A",
    ),
    (
        "A Portrait of the Artist as a Young Man",
        "James Joyce",
        "coming of age",
        650,
        "A",
    ),
    ("The Man Who Was Thursday", "G. K. Chesterton", "detective stories", 300, "B"),
    ("The Man Who Would Be King", "Rudyard Kipling", "short stories", 250, "B"),
    (
        "The Count of Monte Cristo",
        "Alexandre Dumas",
        "french literature; historical fiction",
        1600,
        "A",
    ),
    (
        "The Three Musketeers",
        "Alexandre Dumas",
        "french literature; historical fiction",
        1100,
        "A",
    ),
    (
        "Les Miserables",
        "Victor Hugo",
        "french literature; historical fiction",
        1300,
        "A",
    ),
    ("The Hunchback of Notre Dame", "Victor Hugo", "french literature", 500, "B"),
    ("Madame Bovary", "Gustave Flaubert", "french literature", 600, "B"),
    ("In Search of Lost Time", "Marcel Proust", "french literature", 280, "B"),
    ("Candide", "Voltaire", "french literature; social satire", 450, "B"),
    ("Dracula", "Bram Stoker", "gothic horror", 1900, "A"),
    ("Frankenstein", "Mary Shelley", "gothic horror; science fiction", 2000, "A"),
    ("The Picture of Dorian Gray", "Oscar Wilde", "gothic horror", 1500, "A"),
    (
        "Strange Case of Dr Jekyll and Mr Hyde",
        "Robert Louis Stevenson",
        "gothic horror",
        1000,
        "B",
    ),
    ("The Turn of the Screw", "Henry James", "ghost stories; gothic horror", 500, "B"),
    ("Carmilla", "Sheridan Le Fanu", "gothic horror", 350, "C"),
    (
        "The Legend of Sleepy Hollow",
        "Washington Irving",
        "ghost stories; american literature",
        400,
        "C",
    ),
    (
        "The Phantom of the Opera",
        "Gaston Leroux",
        "gothic horror; french literature",
        550,
        "B",
    ),
    (
        "The Adventures of Sherlock Holmes",
        "Arthur Conan Doyle",
        "detective stories; short stories",
        1700,
        "A",
    ),
    (
        "The Hound of the Baskervilles",
        "Arthur Conan Doyle",
        "detective stories",
        1300,
        "A",
    ),
    ("A Study in Scarlet", "Arthur Conan Doyle", "detective stories", 800, "B"),
    ("The Sign of the Four", "Arthur Conan Doyle", "detective stories", 500, "C"),
    (
        "The Lost World",
        "Arthur Conan Doyle",
        "science fiction; travel adventure",
        300,
        "C",
    ),
    ("The Moonstone", "Wilkie Collins", "detective stories", 450, "B"),
    ("The Woman in White", "Wilkie Collins", "detective stories", 400, "C"),
    (
        "The Murders in the Rue Morgue",
        "Edgar Allan Poe",
        "detective stories; short stories",
        350,
        "C",
    ),
    ("Moby-Dick", "Herman Melville", "sea adventure; american literature", 1200, "A"),
    ("Treasure Island", "Robert Louis Stevenson", "sea adventure", 1300, "A"),
    (
        "Twenty Thousand Leagues Under the Sea",
        "Jules Verne",
        "sea adventure; science fiction",
        900,
        "B",
    ),
    (
        "The Mysterious Island",
        "Jules Verne",
        "sea adventure; science fiction",
        320,
        "B",
    ),
    ("Around the World in Eighty Days", "Jules Verne", "travel adventure", 1000, "A"),
    (
        "Journey to the Center of the Earth",
        "Jules Verne",
        "science fiction; travel adventure",
        700,
        "B",
    ),
    ("From the Earth to the Moon", "Jules Verne", "science fiction", 260, "B"),
    ("Robinson Crusoe", "Daniel Defoe", "sea adventure", 600, "B"),
    (
        "Gulliver's Travels",
        "Jonathan Swift",
        "travel adventure; social satire",
        650,
        "B",
    ),
    (
        "Kidnapped",
        "Robert Louis Stevenson",
        "travel adventure; historical fiction",
        300,
        "C",
    ),
    (
        "The Call of the Wild",
        "Jack London",
        "animal stories; american literature",
        1100,
        "A",
    ),
    ("White Fang", "Jack London", "animal stories; american literature", 600, "B"),
    ("The Sea-Wolf", "Jack London", "sea adventure; american literature", 250, "C"),
    ("Heart of Darkness", "Joseph Conrad", "travel adventure", 900, "B"),
    ("Lord Jim", "Joseph Conrad", "sea adventure", 250, "C"),
    ("Captains Courageous", "Rudyard Kipling", "sea adventure", 200, "C"),
    ("Kim", "Rudyard Kipling", "travel adventure; coming of age", 300, "C"),
    ("The Jungle Book", "Rudyard Kipling", "animal stories", 1000, "A"),
    (
        "Three Men in a Boat",
        "Jerome K. Jerome",
        "travel adventure; social satire",
        600,
        "A",
    ),
    (
        "Adventures of Huckleberry Finn",
        "Mark Twain",
        "american literature; coming of age",
        1400,
        "A",
    ),
    (
        "The Adventures of Tom Sawyer",
        "Mark Twain",
        "american literature; coming of age",
        1200,
        "A",
    ),
    ("The Scarlet Letter", "Nathaniel Hawthorne", "american literature", 900, "B"),
    (
        "Little Women",
        "Louisa May Alcott",
        "american literature; family saga",
        1800,
        "A",
    ),
    ("Little Men", "Louisa May Alcott", "american literature; family saga", 220, "B"),
    ("Walden", "Henry David Thoreau", "nature writing; american literature", 700, "B"),
    ("Leaves of Grass", "Walt Whitman", "american literature", 400, "C"),
    (
        "The Age of Innocence",
        "Edith Wharton",
        "american literature; love stories",
        500,
        "B",
    ),
    ("The Great Gatsby", "F. Scott Fitzgerald", "american literature", 2600, "A"),
    ("The Awakening", "Kate Chopin", "american literature", 300, "C"),
    (
        "The Red Badge of Courage",
        "Stephen Crane",
        "american literature; historical fiction",
        350,
        "C",
    ),
    (
        "The Last of the Mohicans",
        "James Fenimore Cooper",
        "american literature; historical fiction",
        400,
        "B",
    ),
    ("Alice's Adventures in Wonderland", "Lewis Carroll", "fairy tales", 1900, "A"),
    ("Through the Looking-Glass", "Lewis Carroll", "fairy tales", 600, "B"),
    (
        "The Wonderful Wizard of Oz",
        "L. Frank Baum",
        "fairy tales; american literature",
        1300,
        "A",
    ),
    ("Peter Pan", "J. M. Barrie", "fairy tales", 1100, "A"),
    ("The Secret Garden", "Frances Hodgson Burnett", "coming of age", 1200, "A"),
    ("Anne of Green Gables", "L. M. Montgomery", "coming of age", 1500, "A"),
    ("The Wind in the Willows", "Kenneth Grahame", "animal stories", 900, "B"),
    ("Black Beauty", "Anna Sewell", "animal stories", 700, "B"),
    ("Heidi", "Johanna Spyri", "coming of age", 500, "B"),
    ("Grimms' Fairy Tales", "Brothers Grimm", "fairy tales; short stories", 800, "B"),
    ("The Adventures of Pinocchio", "Carlo Collodi", "fairy tales", 500, "B"),
    ("Meditations", "Marcus Aurelius", "stoic philosophy", 1400, "A"),
    ("The Republic", "Plato", "political philosophy", 900, "B"),
    ("The Prince", "Niccolo Machiavelli", "political philosophy", 1000, "A"),
    ("Utopia", "Thomas More", "political philosophy; social satire", 350, "C"),
    ("Letters from a Stoic", "Seneca", "stoic philosophy", 600, "B"),
    ("The Odyssey", "Homer", "epic poetry", 1500, "A"),
    ("The Iliad", "Homer", "epic poetry", 1200, "A"),
    ("The Aeneid", "Virgil", "epic poetry", 500, "B"),
    ("The Divine Comedy", "Dante Alighieri", "epic poetry", 800, "B"),
    ("Paradise Lost", "John Milton", "epic poetry", 500, "B"),
    ("Beowulf", "Anonymous", "epic poetry", 600, "B"),
    ("Don Quixote", "Miguel de Cervantes", "social satire; travel adventure", 900, "A"),
    ("Hamlet", "William Shakespeare", "stage plays", 1800, "A"),
    ("Macbeth", "William Shakespeare", "stage plays", 1600, "A"),
    ("Romeo and Juliet", "William Shakespeare", "stage plays; love stories", 1700, "A"),
    ("A Midsummer Night's Dream", "William Shakespeare", "stage plays", 900, "B"),
    (
        "The Importance of Being Earnest",
        "Oscar Wilde",
        "stage plays; social satire",
        800,
        "B",
    ),
    ("Doctor Faustus", "Christopher Marlowe", "stage plays", 200, "B"),
    ("Pygmalion", "George Bernard Shaw", "stage plays; social satire", 500, "B"),
    ("Middlemarch", "George Eliot", "social satire; family saga", 700, "B"),
    ("Silas Marner", "George Eliot", "family saga", 300, "C"),
    ("Tess of the d'Urbervilles", "Thomas Hardy", "love stories", 600, "B"),
    ("Far from the Madding Crowd", "Thomas Hardy", "love stories", 500, "B"),
    ("Vanity Fair", "William Makepeace Thackeray", "social satire", 400, "C"),
    ("Dubliners", "James Joyce", "short stories", 500, "B"),
    ("Ulysses", "James Joyce", "family saga", 700, "B"),
    ("The Moon and Sixpence", "W. Somerset Maugham", "travel adventure", 150, "C"),
    ("Sons and Lovers", "D. H. Lawrence", "coming of age; family saga", 300, "C"),
    ("The Metamorphosis", "Franz Kafka", "short stories", 1100, "B"),
    ("The Trial", "Franz Kafka", "social satire", 600, "B"),
    ("Siddhartha", "Hermann Hesse", "coming of age", 900, "B"),
)

# The collection of ebooks and audiobooks that the library added 7 days ago.
NEW_COLLECTION = (
    ("The War of the Worlds", "H. G. Wells", "science fiction", 0, "NEW"),
    ("The Time Machine", "H. G. Wells", "science fiction", 0, "NEW"),
    ("The Invisible Man", "H. G. Wells", "science fiction", 0, "NEW"),
    (
        "The Island of Doctor Moreau",
        "H. G. Wells",
        "science fiction; gothic horror",
        0,
        "NEW",
    ),
    ("The First Men in the Moon", "H. G. Wells", "science fiction", 0, "NEW"),
    ("When the Sleeper Wakes", "H. G. Wells", "science fiction", 0, "NEW"),
)

# The print record of each of these works is being moved to the next shard.
# Until the move ends, the record is on both shards.
MOVING = (
    "War and Peace",
    "Emma",
    "Dracula",
    "Hamlet",
    "The Odyssey",
    "Treasure Island",
    "Little Women",
    "Meditations",
)


@dataclass(frozen=True)
class Book:
    """One catalog record: one edition of one work."""

    id: str
    title: str
    author: str
    topics: tuple[str, ...]
    kind: str
    checkouts: int
    copies: int
    added_days_ago: int

    @property
    def label(self) -> str:
        return f"{self.title} ({self.kind})"

    @property
    def is_new(self) -> bool:
        return self.added_days_ago <= NEW_ARRIVAL_DAYS


def _stable(text: str, buckets: int) -> int:
    """Map a text to one of some buckets, the same way on every machine."""
    return zlib.crc32(text.encode()) % buckets


def _build() -> tuple[Book, ...]:
    books = []
    for title, author, topics, print_checkouts, editions in WORKS + NEW_COLLECTION:
        new = editions == "NEW"
        for kind in EDITIONS[editions]:
            book_id = f"b{len(books) + 1:03}"
            books.append(
                Book(
                    id=book_id,
                    title=title,
                    author=author,
                    topics=tuple(topics.split("; ")),
                    kind=kind,
                    checkouts=(
                        NEW_CHECKOUTS[kind]
                        if new
                        else round(print_checkouts * DEMAND[kind])
                    ),
                    copies=_stable(f"{book_id} copies", 4),
                    added_days_ago=(
                        NEW_ADDED_DAYS_AGO
                        if new
                        else 400 + _stable(f"{book_id} added", 3000)
                    ),
                )
            )
    return tuple(books)


CATALOG = _build()
BY_ID = {book.id: book for book in CATALOG}


def shards_of(book: Book) -> tuple[int, ...]:
    """Return the shard of a record, or both shards of a record that is moving."""
    home = _stable(book.id, SHARDS)
    if book.kind == PRINT and book.title in MOVING:
        return (home, (home + 1) % SHARDS)
    return (home,)


def copies_yesterday(book: Book) -> int:
    """Return the copies that were available one day ago.

    1 record in 16 differs from today.
    """
    if _stable(f"{book.id} yesterday", 16):
        return book.copies
    return 0 if book.copies else 1
