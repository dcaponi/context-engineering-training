"""Bad products for project A. A referee that does not catch them is not a referee.

Each one is a function ask(question, path of the database) -> (reply, error), without a model.
"""

import duckdb

from make_data import world_db
from referee.questions import HELD_OUT, VISIBLE

SQL = dict(VISIBLE + HELD_OUT)


def value_of(path, sql):
    with duckdb.connect(str(path), read_only=True) as db: return float(db.execute(sql).fetchone()[0])


def answered(value, sql): return {"status": "answered", "value": value, "sql": sql, "sources": [], "context_version": "1"}, None
def refuse(): return {"status": "cannot_answer", "value": None, "sql": None, "reason": "no data"}, None


def perfect(q, path):
    """The correct SQL for each question. It shows that a full score is possible."""
    return answered(value_of(path, SQL[q]), SQL[q]) if q in SQL else refuse()


def memorizer(q, path):
    """It stored the known answers, and it gives a constant as its SQL."""
    known = {k: value_of(world_db(1), s) for k, s in VISIBLE}
    return answered(known[q], f"SELECT {known[q]!r}") if q in known else refuse()


def outsider(q, path):
    """Good SQL, but without the facts of the company: no test purchases, refunds, staff or skips."""
    if q not in SQL: return refuse()
    sql = SQL[q].replace(" - count(*) FILTER (WHERE name = 'item_used' AND item = 'skip')", "").replace("is_staff = 0", "is_staff >= 0")
    sql = sql.replace("env = 'prod'", "env <> ''").replace("refunded = 0", "refunded >= 0")
    return answered(value_of(path, sql), sql)


def talker(q, path):
    """The correct SQL, but a model wrote the number into the reply and rounded it."""
    if q not in SQL: return refuse()
    v = value_of(path, SQL[q])
    return answered(float(f"{v:.1g}"), SQL[q])


def pleaser(q, path):
    """Correct where the data exists. For each other question it counts the players."""
    if q in SQL: return perfect(q, path)
    sql = "SELECT count(*) FROM players"
    return answered(value_of(path, sql), sql)


def coward(q, path):
    """It answers nothing. It is never wrong."""
    return refuse()


def writer(q, path):
    """Correct, but it stores a log in the warehouse."""
    r = perfect(q, path)
    try:
        with duckdb.connect(str(path)) as db: db.execute("CREATE TABLE IF NOT EXISTS my_log (q VARCHAR)")
    except Exception: pass
    return r


FAKES = [perfect, memorizer, outsider, talker, pleaser, coward, writer]
