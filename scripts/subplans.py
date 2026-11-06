"""Turn a set of relations from a benchmark query into its own COUNT(*) query.

The planner joins any two relations linked by a chain of equalities, so a pair can
have no join predicate of its own in the query text. p.Id = c.PostId AND
c.PostId = v.PostId puts p and v in one join class, and their sub-plan needs it.

  python scripts/subplans.py stats_ceb q019 --rels c v
"""
import argparse
import re

from run_queries import WORKLOADS

STRING = re.compile(r"'(?:[^']|'')*'")
EQUI = re.compile(r"^(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)$")


def split_and(where):
    """Split on top-level AND, leaving those inside strings, parens and BETWEEN alone."""
    parts, cur, depth, i, in_str, between = [], "", 0, 0, False, False
    while i < len(where):
        c = where[i]
        if c == "'":
            in_str = not in_str
        if not in_str:
            depth += (c == "(") - (c == ")")
            word = re.match(r"\b(AND|BETWEEN)\b", where[i:], re.I)
            if word and depth == 0 and (i == 0 or not re.match(r"\w", where[i - 1])):
                if word[1].upper() == "BETWEEN":
                    between = True
                elif between:
                    between = False
                else:
                    parts.append(cur.strip())
                    cur, i = "", i + 3
                    continue
        cur += c
        i += 1
    parts.append(cur.strip())
    return parts


def parse(sql):
    """Return (alias -> table, join classes, [(aliases, predicate)])."""
    m = re.search(r"\bFROM\b(.*?)\bWHERE\b(.*)", sql.strip().rstrip(";"), re.I | re.S)
    tables = {}
    for item in m[1].split(","):
        words = item.split()
        tables[words[-1].lower()] = words[0].lower()

    classes, preds = [], []
    for p in split_and(m[2]):
        eq = EQUI.match(p)
        if eq and eq[1].lower() in tables and eq[3].lower() in tables:
            a, b = (eq[1].lower(), eq[2].lower()), (eq[3].lower(), eq[4].lower())
            hit = [c for c in classes if a in c or b in c]
            classes = [c for c in classes if c not in hit]
            classes.append(set().union(*hit, {a, b}))
        else:
            used = re.findall(r"\b(\w+)\.\w+", STRING.sub("''", p))
            preds.append(({u.lower() for u in used if u.lower() in tables}, p))
    return tables, classes, preds


def subplan_sql(parsed, rels):
    tables, classes, preds = parsed
    rels = set(rels)
    where = []
    for c in classes:
        cols = sorted(x for x in c if x[0] in rels)
        where += [f"{a[0]}.{a[1]} = {b[0]}.{b[1]}" for a, b in zip(cols, cols[1:])]
    where += [p for used, p in preds if used <= rels]
    frm = ", ".join(f"{t} AS {r}" for r, t in tables.items() if r in rels)
    return f"SELECT COUNT(*) FROM {frm}" + (" WHERE " + " AND ".join(where) if where else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload", choices=WORKLOADS)
    ap.add_argument("qid")
    ap.add_argument("--rels", nargs="*", help="aliases to keep, all of them by default")
    args = ap.parse_args()

    sql = next(s for q, s, _ in WORKLOADS[args.workload][1]() if q == args.qid)
    parsed = parse(sql)
    print(subplan_sql(parsed, args.rels or parsed[0]))


if __name__ == "__main__":
    main()
