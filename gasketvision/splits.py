"""Leakage-free 70/15/15 split.

Paper: split by physical stack (or capture session), never by image, otherwise near-identical
photos of the same stack land in train AND test and inflate every metric.

FROZEN SPLITS: once a stack has a split it keeps it. When you collect more data later, only the NEW
stacks are assigned (to whichever split is furthest below its 70/15/15 target). Re-shuffling would
move stacks you already looked at/tuned on into the test set - that silently breaks the evaluation.
"""
import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from . import config

NAMES = ("train", "val", "test")
_ACTIVE_FILTER = "s.category NOT IN (SELECT category FROM specs WHERE active = 0)"


def _allocate(n: int, ratios=config.SPLIT_RATIOS) -> Tuple[int, int, int]:
    """Counts for (train, val, test) from n groups; keeps >=1 val & test when n >= 3."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = n - n_val - n_test
    while n_train < 1:
        if n_val > 1:
            n_val -= 1
        else:
            n_test -= 1
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


def _neediest(have: Counter, weight: int = 1) -> str:
    """Split furthest below its target share after adding `weight` items (ties -> train, val, test)."""
    total = sum(have.values()) + weight
    deficits = [config.SPLIT_RATIOS[i] * total - have[NAMES[i]] for i in range(3)]
    return NAMES[deficits.index(max(deficits))]


def split_stacks(stacks: List[dict], seed: int = config.SEED, group_by: str = "stack",
                 existing: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], List[str]]:
    """stacks: [{stack_id, session_id, category}, ...]   existing: {stack_id: split} to keep frozen.
    Returns ({stack_id: 'train'|'val'|'test'} for ALL stacks, warnings)."""
    rng = random.Random(seed)
    warnings: List[str] = []
    existing = {k: v for k, v in (existing or {}).items() if v in NAMES}
    assignment: Dict[str, str] = {s["stack_id"]: existing[s["stack_id"]]
                                  for s in stacks if s["stack_id"] in existing}
    new = [s for s in stacks if s["stack_id"] not in existing]

    if group_by == "stack":
        by_cat_new, have = defaultdict(list), defaultdict(Counter)
        for s in stacks:
            if s["stack_id"] in existing:
                have[s["category"]][existing[s["stack_id"]]] += 1
        for s in new:
            by_cat_new[s["category"]].append(s["stack_id"])
        for cat, ids in sorted(by_cat_new.items()):
            ids = sorted(ids)
            rng.shuffle(ids)
            if not have[cat]:                       # first time this category is split
                n_tr, n_va, _ = _allocate(len(ids))
                for i, sid in enumerate(ids):
                    assignment[sid] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
            else:                                   # top up: keep the old ones, fill the biggest gap
                for sid in ids:
                    sp = _neediest(have[cat])
                    assignment[sid] = sp
                    have[cat][sp] += 1
        n_by_cat = Counter(s["category"] for s in stacks)
        for cat, n in sorted(n_by_cat.items()):
            if n < 5:
                warnings.append(f"category '{cat}' has only {n} stacks - "
                                f"test results for it will be unreliable; collect more.")

    elif group_by == "session":
        sess_split: Dict[str, str] = {}
        for s in stacks:
            if s["stack_id"] in existing:
                prev = sess_split.setdefault(s["session_id"], existing[s["stack_id"]])
                if prev != existing[s["stack_id"]]:
                    warnings.append(f"session '{s['session_id']}' already spans several splits "
                                    f"(earlier stack-level split) - use --reshuffle to regroup.")
        have = Counter(existing[s["stack_id"]] for s in stacks if s["stack_id"] in existing)
        by_sess = defaultdict(list)
        for s in new:
            if s["session_id"] in sess_split:       # session already placed -> join it
                assignment[s["stack_id"]] = sess_split[s["session_id"]]
                have[sess_split[s["session_id"]]] += 1
            else:
                by_sess[s["session_id"]].append(s["stack_id"])
        sessions = sorted(by_sess)
        rng.shuffle(sessions)
        for sess in sessions:
            sp = _neediest(have, len(by_sess[sess]))
            for sid in by_sess[sess]:
                assignment[sid] = sp
            have[sp] += len(by_sess[sess])
        n_sess = len({s["session_id"] for s in stacks})
        if n_sess < 6:
            warnings.append(f"only {n_sess} sessions - session-level split is coarse.")
    else:
        raise ValueError("group_by must be 'stack' or 'session'")

    return assignment, warnings


def auto_group_by(conn, source: str = "real") -> str:
    """'session' in single-gasket mode (all true_count <= 1) or when every active gasket type
    has only ONE physical sample; otherwise 'stack'."""
    max_qty = conn.execute(
        f"""SELECT MAX(s.true_count) FROM stacks s
            WHERE s.source=? AND {_ACTIVE_FILTER}""",
        (source,),
    ).fetchone()[0]
    if (max_qty or 0) <= 1:
        return "session"
    r = conn.execute(
        f"""SELECT MAX(n) FROM (
                SELECT COUNT(*) AS n FROM stacks s
                WHERE s.source=? AND {_ACTIVE_FILTER}
                GROUP BY s.category
            )""",
        (source,),
    ).fetchone()[0]
    return "session" if (r or 0) <= 1 else "stack"


def assign_image_splits(conn, source: str = "real", group_by: str = "auto", seed: int = config.SEED,
                        reshuffle: bool = False) -> Tuple[str, List[str], Dict[str, int]]:
    """Write images.split for every active photo of `source`. Held categories (active=0) stay unassigned.
    Returns (group_by used, warnings, {'kept': n, 'new': n})."""
    if group_by == "auto":
        group_by = auto_group_by(conn, source)
    if reshuffle:
        conn.execute(f"""UPDATE images SET split=NULL WHERE stack_id IN
                         (SELECT s.stack_id FROM stacks s WHERE s.source=? AND {_ACTIVE_FILTER})""", (source,))
        conn.execute(f"UPDATE stacks SET split=NULL WHERE source=? AND category NOT IN (SELECT category FROM specs WHERE active = 0)", (source,))
    rows = conn.execute(f"""SELECT i.image_id, i.session_id, i.split, s.stack_id, s.category, s.split AS ssplit
                            FROM images i JOIN stacks s USING(stack_id)
                            WHERE s.source=? AND {_ACTIVE_FILTER}""", (source,)).fetchall()
    kept = sum(1 for r in rows if r["split"])
    warnings: List[str] = []

    if group_by == "stack":
        stacks = [dict(r) for r in conn.execute(
            f"SELECT s.stack_id, s.session_id, s.category, s.split FROM stacks s WHERE s.source=? AND {_ACTIVE_FILTER}",
            (source,))]
        existing = {s["stack_id"]: s["split"] for s in stacks if s["split"]}
        assign, warnings = split_stacks(stacks, seed, "stack", existing=existing)
        for sid, sp in assign.items():
            conn.execute("UPDATE stacks SET split=? WHERE stack_id=?", (sp, sid))
            conn.execute("UPDATE images SET split=? WHERE stack_id=? AND split IS NULL", (sp, sid))
    else:
        sess_split: Dict[str, str] = {}
        have = Counter()
        for r in rows:
            if r["split"]:
                prev = sess_split.setdefault(r["session_id"], r["split"])
                if prev != r["split"]:
                    warnings.append(f"session '{r['session_id']}' already spans several splits.")
                have[r["split"]] += 1
        new_by_sess = defaultdict(list)
        for r in rows:
            if not r["split"]:
                new_by_sess[r["session_id"]].append(r["image_id"])
        rng = random.Random(seed)
        fresh = sorted(s for s in new_by_sess if s not in sess_split)
        rng.shuffle(fresh)
        if not sess_split and fresh:                 # first split: guarantee val+test when >= 3 sessions
            n_tr, n_va, _ = _allocate(len(fresh))
            for k, sess in enumerate(fresh):
                sess_split[sess] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")
        else:                                        # later: each new session to the neediest split
            for sess in fresh:
                sess_split[sess] = _neediest(have, len(new_by_sess[sess]))
                have[sess_split[sess]] += len(new_by_sess[sess])
        for sess, ids in new_by_sess.items():
            conn.executemany("UPDATE images SET split=? WHERE image_id=?", [(sess_split[sess], i) for i in ids])
        conn.execute(f"UPDATE stacks SET split=NULL WHERE source=? AND category NOT IN (SELECT category FROM specs WHERE active = 0)", (source,))
        n_sess = len({r["session_id"] for r in rows})
        if n_sess < 3:
            warnings.append(f"only {n_sess} session(s): need at least 3 (better 4+) so val and test get one each.")
        missing = conn.execute(f"""SELECT sp.name, s.category FROM (SELECT 'train' AS name UNION SELECT 'val'
                                   UNION SELECT 'test') sp CROSS JOIN (SELECT DISTINCT s.category FROM stacks s
                                   WHERE s.source=? AND {_ACTIVE_FILTER}) s
                                   WHERE NOT EXISTS (SELECT 1 FROM images i JOIN stacks t
                                   USING(stack_id) WHERE t.category=s.category AND i.split=sp.name
                                   AND t.source=?)""", (source, source)).fetchall()
        for m in missing:
            warnings.append(f"type {m['category']} has no photos in '{m['name']}' - photograph EVERY active type "
                            f"in EVERY session.")
    return group_by, warnings, {"kept": kept, "new": len(rows) - kept}


def verify_no_leakage(conn, source: str = "real", group_by: str = "stack") -> List[str]:
    """Hard checks used by tests and by `make_split.py`. Returns a list of problems (empty = OK)."""
    problems = []
    n = conn.execute(f"""SELECT COUNT(*) FROM images i JOIN stacks s USING(stack_id)
                         WHERE s.source=? AND {_ACTIVE_FILTER} AND i.split IS NULL""", (source,)).fetchone()[0]
    if n:
        problems.append(f"{n} active photos have no split assigned")
    for r in conn.execute(f"""SELECT i.sha1, COUNT(DISTINCT i.split) AS k FROM images i JOIN stacks s USING(stack_id)
                              WHERE s.source=? AND {_ACTIVE_FILTER} AND i.sha1 IS NOT NULL
                              GROUP BY i.sha1 HAVING k > 1""", (source,)):
        problems.append(f"identical photo (sha1 {r['sha1'][:10]}...) appears in {r['k']} different splits")
    if group_by == "stack":
        for r in conn.execute(f"""SELECT i.stack_id, COUNT(DISTINCT i.split) AS k FROM images i JOIN stacks s
                                  USING(stack_id) WHERE s.source=? AND {_ACTIVE_FILTER}
                                  GROUP BY i.stack_id HAVING k > 1""", (source,)):
            problems.append(f"stack '{r['stack_id']}' has photos in {r['k']} splits")
    else:
        for r in conn.execute(f"""SELECT i.session_id, COUNT(DISTINCT i.split) AS k FROM images i JOIN stacks s
                                  USING(stack_id) WHERE s.source=? AND {_ACTIVE_FILTER}
                                  GROUP BY i.session_id HAVING k > 1""", (source,)):
            problems.append(f"session '{r['session_id']}' spans {r['k']} splits")
    return problems
