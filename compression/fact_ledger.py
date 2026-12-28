"""Byte-bounded JSONL fact ledger with U > T > A trust rings and entity-field supersession (`compression/fact_ledger.py`)."""

import argparse
import io
import json
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

BYTE_LIMIT = 512 * 1024
DEFAULT_STORE = Path(__file__).resolve().with_name("fact_ledger.jsonl")
RANK = {"A": 0, "T": 1, "U": 2}

# Matches single-line `key = value` or `Entity field = value` facts (1..6 words on LHS).
_KV_EQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.\-/ ]{0,62}?)\s*=\s*(.+?)\s*$")


class Fact(NamedTuple):
    trust: str
    text: str
    line: bytes


def encode(trust, text):
    data = json.dumps({"trust": trust, "text": text}, ensure_ascii=False, separators=(",", ":"))
    return data.encode("utf-8") + b"\n"


@contextmanager
def store_lock(path):
    """Serialize cooperating CLI readers and writers across atomic replacements."""
    lock = path.with_name(path.name + ".lock")
    auto_remove = getattr(os, "O_TEMPORARY", 0)  # Windows deletes on last close.
    deadline = time.monotonic() + 5
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_RDWR | auto_remove, 0o600)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"store busy: {lock}") from None
            time.sleep(0.01)
    try:
        yield
    finally:
        os.close(fd)
        if not auto_remove:
            lock.unlink()


def snapshot(path):
    with store_lock(path):
        return read_facts(path)


def validate(trust, text):
    if trust not in ("U", "T", "A") or not isinstance(text, str) or not text.strip():
        raise ValueError("expected trust U, T or A and nonblank text")
    text.encode("utf-8")  # Reject unpaired surrogates, including JSON escapes.


def fields(pairs):
    row = dict(pairs)
    if len(pairs) != 2 or row.keys() != {"trust", "text"}:
        raise ValueError("expected only trust and text")
    validate(row["trust"], row["text"])
    return row


def read_facts(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(BYTE_LIMIT + 1)
    except FileNotFoundError:
        return []
    if len(raw) > BYTE_LIMIT:
        raise ValueError("existing store exceeds byte budget")
    facts = []
    for number, line in enumerate(io.BytesIO(raw), 1):
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=fields)
            if not isinstance(row, dict) or not line.endswith(b"\n"):
                raise ValueError("expected a complete JSONL record")
        except (ValueError, RecursionError):
            raise ValueError(f"invalid store at line {number}; no changes made") from None
        facts.append(Fact(**row, line=line))
    return facts


def stats(facts):
    return {
        "facts": len(facts),
        "bytes_used": sum(len(f.line) for f in facts),
        "byte_limit": BYTE_LIMIT,
        "by_trust": {ring: sum(f.trust == ring for f in facts) for ring in "UTA"},
    }


def commit(path, payload):
    """Replace only after writing the full snapshot in the same directory."""
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp_path = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def add(path, trust, text):
    with store_lock(path):
        return _add_locked(path, trust, text)


def add_batch(path, items):
    """Atomically store multiple (trust, text) facts under a single lock and commit."""
    if not items:
        return {"status": "unchanged", "added": 0, "evicted": 0}
    with store_lock(path):
        facts = read_facts(path)
        added = 0
        total_evicted = 0
        changed = False
        for trust, text in items:
            validate(trust, text)
            line = encode(trust, text)
            if len(line) > BYTE_LIMIT:
                continue
            existing = next((f for f in facts if f.text == text), None)
            if existing is not None and RANK[existing.trust] >= RANK[trust]:
                continue
            keep = [f for f in facts if f.text != text]
            required = sum(len(f.line) for f in keep) + len(line)
            victims = set()
            if required > BYTE_LIMIT:
                cannot_evict = False
                for i, f in sorted(enumerate(keep), key=lambda item: RANK[item[1].trust]):
                    if RANK[f.trust] > RANK[trust]:
                        cannot_evict = True
                        break
                    victims.add(i)
                    required -= len(f.line)
                    if required <= BYTE_LIMIT:
                        break
                if cannot_evict:
                    continue
            facts = [f for i, f in enumerate(keep) if i not in victims] + [Fact(trust, text, line)]
            added += 1
            total_evicted += len(victims)
            changed = True
        if changed:
            payload = b"".join(f.line for f in facts)
            commit(path, payload)
        return {
            "status": "added" if changed else "unchanged",
            "added": added,
            "evicted": total_evicted,
            "bytes_used": sum(len(f.line) for f in facts),
        }


def _add_locked(path, trust, text):
    validate(trust, text)
    line = encode(trust, text)
    if len(line) > BYTE_LIMIT:
        raise ValueError("fact exceeds the entire byte budget")

    facts = read_facts(path)
    # Only a higher-trust source may promote an identical fact.
    for f in facts:
        if f.text == text and RANK[f.trust] >= RANK[trust]:
            used = sum(len(row.line) for row in facts)
            return {"status": "unchanged", "trust": f.trust, "bytes_used": used}
    keep = [f for f in facts if f.text != text]
    required = sum(len(f.line) for f in keep) + len(line)
    victims = set()
    # Stable sort: file order is oldest first, independent of wall-clock changes.
    if required > BYTE_LIMIT:
        for i, f in sorted(enumerate(keep), key=lambda item: RANK[item[1].trust]):
            if RANK[f.trust] > RANK[trust]:
                raise ValueError("insufficient space: higher-trust facts are protected")
            victims.add(i)
            required -= len(f.line)
            if required <= BYTE_LIMIT:
                break

    payload = b"".join(f.line for i, f in enumerate(keep) if i not in victims) + line
    commit(path, payload)
    return {"status": "added", "trust": trust, "evicted": len(victims), "bytes_used": len(payload)}


def _extract_entity_field(text):
    """Return normalized entity+field key for `key=value` / `Entity field = value` facts, else None."""
    if "\n" in text or "\r" in text:
        return None
    m = _KV_EQ_RE.match(text)
    if not m:
        return None
    lhs = " ".join(m.group(1).casefold().split())
    rhs = m.group(2).strip()
    if not lhs or not rhs or len(lhs.split()) > 6:
        return None
    return lhs


def recall(facts, query, limit):
    raw_query = query.strip().casefold()
    if not raw_query or limit < 1:
        raise ValueError("supply a nonempty query and a positive limit")
    norm_query = " ".join(raw_query.split())
    terms = set(re.findall(r"\w+", norm_query))
    n_terms = len(terms)

    # Entity-field supersession deduplication: for `key = value` / `Entity field = value`
    # facts, keep only the highest-trust (U > T > A), newest value per normalized key.
    best_by_key = {}
    fact_keys = []
    for i, fact in enumerate(facts):
        kv_key = _extract_entity_field(fact.text)
        fact_keys.append(kv_key)
        if kv_key is not None:
            rank_key = (RANK[fact.trust], i)
            prev = best_by_key.get(kv_key)
            if prev is None or rank_key > prev:
                best_by_key[kv_key] = rank_key

    hits = []
    for i, fact in enumerate(facts):
        kv_key = fact_keys[i]
        if kv_key is not None and best_by_key[kv_key] != (RANK[fact.trust], i):
            continue  # Superseded by a newer equal-trust or higher-trust value.

        text = fact.text.casefold()
        phrase = norm_query in text or raw_query in text
        fact_terms = set(re.findall(r"\w+", text)) if terms else set()
        overlap = len(terms.intersection(fact_terms)) if terms else 0
        if not (phrase or overlap):
            continue

        full_coverage = n_terms > 0 and overlap == n_terms
        key_in_query = False
        if kv_key is not None:
            if kv_key == norm_query:
                key_in_query = True
            elif len(re.findall(r"\w+", kv_key)) >= 2:
                key_in_query = bool(
                    re.search(r"(?<!\w)" + re.escape(kv_key) + r"(?!\w)", norm_query)
                )

        # Strong relevance (exact multi-term phrase, full term coverage, or multi-word KV key
        # hit) prevents noisy partial-match notes from burying exact authoritative facts,
        # while trust (U > T > A) strictly governs equal-relevance & conflicting values.
        strong_match = n_terms >= 2 and (phrase or full_coverage or key_in_query)
        score = (int(strong_match), int(phrase), overlap, RANK[fact.trust], i)
        hits.append((score, fact))

    hits.sort(key=lambda item: item[0], reverse=True)
    return [fact for _, fact in hits[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE, help="override the JSONL path")
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("add", help="store one fact")
    write.add_argument("--trust", required=True, choices=("U", "T", "A"))
    write.add_argument("--text", required=True)
    find = commands.add_parser("recall", help="return ranked matches as JSON lines")
    find.add_argument("--query", required=True)
    find.add_argument("--limit", type=int, default=14)
    commands.add_parser("stats", help="report physical bytes and counts by trust")
    args = parser.parse_args()
    try:
        if args.command == "add":
            print(json.dumps(add(args.store, args.trust, args.text)))
        elif args.command == "recall":
            for fact in recall(snapshot(args.store), args.query, args.limit):
                sys.stdout.buffer.write(fact.line)
        else:
            print(json.dumps(stats(snapshot(args.store))))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
