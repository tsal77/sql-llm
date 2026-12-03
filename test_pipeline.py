from sqlft.data import clean, split_of
from sqlft.sql import execution_match, extract_sql, is_valid, normalize
from sqlft.stats import bootstrap_ci

SCHEMA = "CREATE TABLE head (name VARCHAR, age INTEGER, city VARCHAR)"
GOLD = 'SELECT name FROM head WHERE age > 56 AND city = "Oslo"'


def test_extract_sql_from_chatty_reply():
    text = "Sure!\n```sql\nSELECT name FROM head;\n```\nHope that helps."
    assert extract_sql(text) == "SELECT name FROM head"


def test_extract_sql_keeps_semicolon_inside_string():
    assert extract_sql("SELECT 'a;b' FROM head; extra") == "SELECT 'a;b' FROM head"


def test_normalize_ignores_style_but_not_values():
    assert normalize("select  Name from head where city='Oslo';") == \
        normalize('SELECT name FROM head WHERE city = "Oslo"')
    assert normalize("SELECT 'Oslo'") != normalize("SELECT 'oslo'")


def test_validity():
    assert is_valid(GOLD, SCHEMA)
    assert not is_valid("SELECT salary FROM head", SCHEMA)
    assert not is_valid("DROP TABLE head", SCHEMA)
    assert not is_valid("SELECT 1; DROP TABLE head", SCHEMA)


def test_execution_match():
    reordered = "SELECT name FROM head WHERE city = 'Oslo' AND age > 56"
    assert execution_match(reordered, GOLD, SCHEMA)
    assert not execution_match("SELECT name FROM head WHERE age > 56", GOLD, SCHEMA)


def test_clean_counts_each_problem():
    good = {"question": "Names?", "context": SCHEMA, "answer": "SELECT name FROM head"}
    rows = [
        good, dict(good),
        {**good, "question": ""},
        {**good, "question": "Ages?", "answer": "SELECT age FROM head"},
        {**good, "question": "Ages?", "answer": "SELECT name FROM head"},
        {**good, "question": "Pay?", "answer": "SELECT pay FROM head"},
    ]
    kept, stats = clean(rows)
    assert len(kept) == 1
    assert stats["dropped_duplicate"] == 1
    assert stats["dropped_empty"] == 1
    assert stats["dropped_contradictory"] == 2
    assert stats["dropped_invalid_sql"] == 1


def test_split_depends_only_on_schema():
    assert split_of(SCHEMA) == split_of("  create table head (name varchar, age integer, city varchar) ")


def test_bootstrap_interval_contains_mean():
    low, high = bootstrap_ci([0, 1] * 100)
    assert low < 0.5 < high
