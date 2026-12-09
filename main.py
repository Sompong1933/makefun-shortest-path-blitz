"""Shortest Path Blitz — exact single-source shortest path solver.

Reads one case from /input/<id>.in and writes its answers to
/output/<id>.out (file I/O, never stdin/stdout — see the bounty rules).

Input format: first line N M Q, then M lines "u v w" (directed edge u->v,
weight w, 0 <= w <= 10^12), then Q lines "s t" (query). Nodes 0..N-1.
Output: one line per query, the exact minimum total weight from s to t,
or -1 when t is unreachable; s == t answers 0.

Speed design (CPU time is the score, exactness is the gate):
  * One Dijkstra per *distinct* source, never per query; queries sharing a
    source reuse the same search, and repeated (s, t) pairs are answered
    from a per-source cache.
  * Early stop: a source's search ends as soon as every target asked from
    that source has been settled (popped from the heap with its final
    distance) — no work past the last needed target.
  * Versioned distance array: dist/seen arrays are allocated once and a
    stamp marks which entries belong to the current source, so starting a
    new source costs O(1) instead of an O(N) reset.
  * Fast bulk parse: the whole file is split once in C and mapped to ints.
  * Adjacency as a list of (neighbour, weight) tuples; the Dijkstra loop
    keeps heapq push/pop and the adjacency list in locals.

Python 3.13, standard library only, no network.
"""

import os
import sys
from heapq import heappush, heappop


def solve_case(n, m, q, nums, pos):
    """Parse one case starting at nums[pos]; return (answers, new_pos)."""
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    answers = [-1] * q
    # Group queries by source: source -> {target: [query indices]}.
    by_source = {}
    for qi in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        if s == t:
            answers[qi] = 0
            continue
        targets = by_source.get(s)
        if targets is None:
            by_source[s] = {t: [qi]}
        else:
            lst = targets.get(t)
            if lst is None:
                targets[t] = [qi]
            else:
                lst.append(qi)

    if not by_source:
        return answers, pos

    dist = [0] * n
    seen = [0] * n
    stamp = 0
    push = heappush
    pop = heappop

    for s, targets in by_source.items():
        stamp += 1
        dist[s] = 0
        seen[s] = stamp
        heap = [(0, s)]
        remaining = len(targets)
        targets_get = targets.get
        while heap and remaining:
            d, u = pop(heap)
            if seen[u] != stamp or d != dist[u]:
                continue
            hit = targets_get(u)
            if hit is not None:
                for qi in hit:
                    answers[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != stamp or nd < dist[v]:
                    seen[v] = stamp
                    dist[v] = nd
                    push(heap, (nd, v))
    return answers, pos


def _find_input():
    """Return (input_bytes, output_path_or_None)."""
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as f:
            return f.read(), sys.argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    ins = [nm for nm in names if nm.endswith(".in")]
    if ins:
        path = os.path.join(in_dir, ins[0])
        with open(path, "rb") as f:
            data = f.read()
        os.makedirs(out_dir, exist_ok=True)
        return data, os.path.join(out_dir, ins[0][:-3] + ".out")
    # Last resort (local runs only; the grader always mounts /input).
    return sys.stdin.buffer.read(), None


def main():
    data, out_path = _find_input()
    nums = list(map(int, data.split()))
    if not nums:
        text = ""
    else:
        n = nums[0]
        m = nums[1]
        q = nums[2]
        answers, _ = solve_case(n, m, q, nums, 3)
        text = "\n".join(map(str, answers))
        if text:
            text += "\n"
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
