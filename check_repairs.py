"""Check the supplied repairs against the first instructor solution on each SQLite instance."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sqlite3


def references(path):
    sections = re.split(r"(?m)^(\d{1,2})[.)](?=[ \tA-Za-z])", path.read_text(encoding="utf-8-sig"))
    queries = {}
    for number, section in zip(sections[1::2], sections[2::2]):
        start = re.search(r"(?im)^[ \t]*(?:SELECT|WITH)\b", section)
        if start is None:
            continue
        lines = []
        for line in section[start.start():].splitlines():
            if re.fullmatch(r"\s*(?:={3,}|\*{3,})\s*", line):
                break
            if lines and not lines[-1].strip() and re.match(r"(?i)^select\b", line):
                # HW2 Q13 supplies two independent queries without a separator.
                if not re.search(r"(?i)(INTERSECT|UNION(?: ALL)?|EXCEPT)\s*$", "\n".join(lines)):
                    break
            lines.append(line)
            if ";" in line and sqlite3.complete_statement("\n".join(lines)):
                break
        queries[number] = "\n".join(lines).strip()
    return queries


def indexed_copy(path):
    conn = sqlite3.connect(":memory:")
    source = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        source.backup(conn)
    finally:
        source.close()
    # The supplied snapshots lack indexes on several join keys. Add them
    # only to the in-memory copy for the correlated homework queries.
    for table, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        for column in conn.execute('SELECT name FROM pragma_table_info(?) WHERE pk = 0', (table,)):
            name = column[0]
            if name.endswith("_id") or name == "order_dow":
                conn.execute(f'CREATE INDEX "lookup_{table}_{name}" ON "{table}" ("{name}")')
    conn.execute("ANALYZE")
    conn.execute("PRAGMA query_only = ON")
    return conn


def result(conn, sql, budget):
    # Deterministic operation budget for slow correlated subqueries.
    steps = 0
    def stop():
        nonlocal steps
        steps += 10000
        return steps > budget
    conn.set_progress_handler(stop, 10000)
    try:
        cursor = conn.execute(sql)
        return len(cursor.description), Counter(cursor), ""
    except sqlite3.Error as error:
        return 0, Counter(), str(error)
    finally:
        conn.set_progress_handler(None, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment", type=Path, default=Path("assignment"))
    parser.add_argument("--output", type=Path, default=Path("results/repair_check.csv"))
    parser.add_argument("--budget", type=int, default=10_000_000_000)
    args = parser.parse_args()
    with (args.assignment / "training_data_Part2.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    refs = {}
    for hw in range(1, 5):
        path, = args.assignment.glob(f"*/homework{hw}_solutions.*")
        refs[str(hw)] = references(path)
    connections = {p.name: indexed_copy(p) for p in args.assignment.glob("*/*.db")}
    cached = {}
    audit = []
    for row in rows:
        db = Path(row["db_instance_path"]).name
        hw, question = row["hw_num"], row["question_number"]
        values = []
        for sql in (refs[hw][question], row["r"]):
            if (db, sql) not in cached:
                cached[db, sql] = result(connections[db], sql, args.budget)
            values.append(cached[db, sql])
        (w1, reference, e1), (w2, repaired, e2) = values
        if e1 or e2:
            status = "inconclusive"
        elif w1 == w2 and reference == repaired:
            status = "same multiset"
        else:
            status = "different multiset or width"
        audit.append(dict(id=row["id"], hw=hw, question=question, status=status,
                          ref_columns=w1, repair_columns=w2, ref_rows="" if e1 else reference.total(),
                          repair_rows="" if e2 else repaired.total(), ref_error=e1, repair_error=e2))
    for conn in connections.values():
        conn.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=audit[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit)
    print(Counter(row["status"] for row in audit))


if __name__ == "__main__":
    main()
