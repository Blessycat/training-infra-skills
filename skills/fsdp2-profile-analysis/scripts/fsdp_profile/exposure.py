"""Instance-level overlap, independent of model names or framework ownership."""

from collections import Counter, defaultdict

from .timeline import Track
from .timeline import merge as union


def split_exposure(ops, uncovered, start, end):
    """One bucket per device instance, with shared and unmatched segments separate."""
    edges = []
    for a, b in union(uncovered):
        if a < end and b > start:
            edges.extend(((max(a, start), 1, -1), (min(b, end), -1, -1)))
    for i, op in enumerate(ops):
        if op.start < end and op.end > start:
            edges.extend(((max(op.start, start), 1, i), (min(op.end, end), -1, i)))
    active = set()
    segments = defaultdict(list)
    partners = defaultdict(Counter)
    inside, prev = False, start
    for t, delta, i in sorted(edges):
        if inside and t > prev:
            key = next(iter(active)) if len(active) == 1 else ("shared" if active else "unmatched")
            segments[key].append((prev, t))
            if key == "shared":
                # Each AG sees one complete combination of simultaneous peers.
                # A peer is another instance even if its name and group match.
                for j in active:
                    if ops[j].kind == "AG":
                        names = tuple(
                            sorted(
                                (ops[k].group, ops[k].name.split("__")[0]) for k in active if k != j
                            )
                        )
                        partners[j][names] += t - prev
        if i == -1:
            inside = delta == 1
        elif delta == 1:
            active.add(i)
        else:
            active.discard(i)
        prev = t
    return segments, partners


def peers(counts):
    return [
        dict(shared_ns=n, members=[dict(group=g, op=op) for g, op in key])
        for key, n in counts.most_common()
    ]


def exchange_context(ops, segments, context, cycles):
    """Group verified AllToAllV launch stacks. Crossing a cycle clips time, not IDs."""
    groups = defaultdict(list)
    window = Track((a, b) for _, a, _, b in cycles)
    for i, chain in context.items():
        groups[ops[i].group, chain].append(i)
    out = []
    for (group, chain), indices in groups.items():
        spans = [s for i in indices for s in segments.get(i, ())]
        out.append(
            dict(
                group=group,
                parents=list(chain),
                count=len(indices),
                exclusive_ns=sum(b - a for a, b in spans),
                in_micro_ns=sum(window.length(a, b) for a, b in spans) if cycles else None,
                connections=[ops[i].connection for i in indices],
            )
        )
    return sorted(out, key=lambda row: -row["exclusive_ns"])
