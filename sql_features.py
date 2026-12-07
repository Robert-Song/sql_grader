"""Shared SQLite lexing and ordered, labeled ASTs. Queries are never executed."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError


def clean(sql):
    sql = sql.strip(" \t\n\r\ufeff\u200b")
    return re.sub(r"^Edited Student SQL:[ \t]*\r?\n", "", sql, flags=re.I).strip()


@dataclass
class Query:
    tokens: tuple
    code: str
    labels: list
    children: list
    issue: str = ""


def node_label(node):
    # The incoming field distinguishes e.g. the two operands of a comparison.
    parts = [node.arg_key or "root", node.key]
    if isinstance(node, exp.Identifier):
        parts.append(node.name.casefold())
    else:
        for key, value in sorted(node.args.items()):
            if value is None or isinstance(value, (exp.Expression, list)):
                continue
            text = str(value)
            parts.extend((key, text if isinstance(node, exp.Literal) else text.casefold()))
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


@lru_cache(maxsize=1024)
def parsed_query(cleaned_sql):
    """Parse cleaned SQL once. Feature extractors treat the cached AST as read-only."""
    try:
        statements = [s for s in sqlglot.parse(cleaned_sql, read="sqlite")
                      if s is not None and not isinstance(s, exp.Semicolon)]
    except SqlglotError as error:
        return None, type(error).__name__
    if len(statements) == 1 and isinstance(statements[0], exp.Query):
        return statements[0], ""
    return None, "expected one query"


@lru_cache(maxsize=4096)
def query(sql):
    sql = clean(sql)
    tokens, code = [], []
    try:
        lexed = sqlglot.tokenize(sql, read="sqlite")
    except SqlglotError:
        return Query((), "", [], [], "tokenizer error")
    for t in lexed:
        kind = t.token_type.name
        if kind == "SEMICOLON":
            tokens.append(";")
            code.append(";")
            continue
        if kind in {"STRING", "NATIONAL_STRING", "HEX_STRING", "BIT_STRING", "BYTE_STRING"}:
            tokens.append(kind + ":" + t.text)
        elif kind in {"IDENTIFIER", "VAR"}:
            tokens.append("name:" + t.text.casefold())
        else:
            tokens.append(kind + ":" + t.text.casefold())
        # SQLGlot attaches comments as metadata. Reconstruct literal spelling,
        # while using the lexer's text for multi-word keywords.
        code.append(sql[t.start:t.end + 1] if kind in {"IDENTIFIER", "VAR", "STRING", "NUMBER", "NATIONAL_STRING", "HEX_STRING", "BIT_STRING", "BYTE_STRING"} else t.text)
    while tokens and tokens[-1] == ";":
        tokens.pop()
        code.pop()
    labels, children = [], []
    def visit(node):
        i = len(labels)
        labels.append(node_label(node))
        children.append([])
        for child in node.iter_expressions():
            children[i].append(visit(child))
        return i

    tree, issue = parsed_query(sql)
    if tree is not None:
        visit(tree)
    return Query(tuple(tokens), " ".join(code), labels, children, issue)


@lru_cache(maxsize=4096)
def wl_document(sql):
    tree = query(sql)
    if not tree.labels:
        return ()
    neighbors = [[] for _ in tree.labels]
    for parent, children in enumerate(tree.children):
        for child in children:
            neighbors[parent].append(("down", child))
            neighbors[child].append(("up", parent))
    labels = tree.labels
    words = list(labels)
    for _ in range(2):
        updated = []
        for i, adjacent in enumerate(neighbors):
            signature = [labels[i], sorted((direction, labels[j]) for direction, j in adjacent)]
            encoded = json.dumps(signature, separators=(",", ":")).encode()
            updated.append(hashlib.sha256(encoded).hexdigest())
        words.extend(updated)
        labels = updated
    return tuple(words)
