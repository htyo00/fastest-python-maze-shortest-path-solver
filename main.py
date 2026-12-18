"""Fastest maze shortest-path solver.

Reads every maze from the single file in /input and writes one answer
per maze to the matching file in /output (stdin/stdout when run by hand).

Method, per maze:
  * A shortest path of length L has L = Manhattan(S, E) + 2k, where k is
    the number of moves that step away from E.  For small k we find the
    least k by layered bitmask DP: layer k is the set of cells reachable
    with at most k away moves, closed under moves toward E.  The closure
    is one pass over the rows; each row is a Python int bitmask and the
    rightward flood inside a row uses doubling shifts.  This solves open,
    sparse, lattice and moderately walled mazes in a few row passes
    instead of visiting every cell in Python.
  * When k would be large (perfect mazes, long corridors, dense walls)
    the layered search is abandoned after a bounded budget and a
    bidirectional level BFS over a wall-padded bytearray grid, always
    expanding the smaller frontier, finishes the maze.  That search
    visits each cell at most once and handles no-path mazes by
    exhausting the smaller component first.
"""

import os
import sys

# Byte translation for building row masks: open cells become '1'.
_BITS = bytes(49 if i in (46, 83, 69) else 48 for i in range(256))


def layered(chunk, rows, cols, sr, sc, er, ec, kmax):
    """Least away-move count via layered bitmask DP.

    Returns the shortest length, -1 for no path, or None when the
    away-move budget kmax is exceeded (caller falls back to BFS).
    The grid is transposed when that makes the row loop shorter, and
    flipped so moves toward E are down and right.
    """
    if rows > cols:
        width = cols + 1
        lines = [chunk[c::width] for c in range(cols)]
        rows, cols = cols, rows
        sr, sc = sc, sr
        er, ec = ec, er
    else:
        lines = chunk.split(b"\n")
    if er < sr:
        lines = lines[::-1]
        sr = rows - 1 - sr
        er = rows - 1 - er
    # Open-cell mask per row; bit c (value 1 << c) is column c after the
    # possible left-right flip.  Parsing the translated line as binary
    # puts its first character at the top bit, so the flip is exactly
    # the choice of reversing each line before parsing or not.
    if ec < sc:
        sc = cols - 1 - sc
        ec = cols - 1 - ec
        masks = [int(line.translate(_BITS), 2) for line in lines]
    else:
        masks = [int(line.translate(_BITS)[::-1], 2) for line in lines]
    doubling = [None] * rows
    manhattan = (er - sr) + (ec - sc)
    ebit = 1 << ec
    seed = [0] * rows
    seed[sr] = 1 << sc
    closure = [0] * rows
    k = 0
    while True:
        new = [0] * rows
        prev = 0
        # Away moves climb at most one row per layer, so rows above
        # sr - k cannot be reached yet.
        lo = sr - k
        if lo < 0:
            lo = 0
        for r in range(lo, rows):
            if seed is not None:
                x = seed[r] | prev
            else:
                # One away move (up or left) from the last closure.
                x = prev | (closure[r] >> 1)
                if r + 1 < rows:
                    x |= closure[r + 1]
            if x:
                o = masks[r]
                x &= o
                if x and x != o:
                    y = x | ((x << 1) & o)
                    if y != x:
                        steps = doubling[r]
                        if steps is None:
                            steps = []
                            m = o & (o << 1)
                            step = 2
                            while step < cols:
                                steps.append(m)
                                m &= m << step
                                step *= 2
                            doubling[r] = steps
                        step = 2
                        for m in steps:
                            z = y | ((y << step) & m)
                            if z == y:
                                break
                            y = z
                            step *= 2
                        x = y
                new[r] = x
                prev = x
                if r == er and x & ebit:
                    return manhattan + 2 * k
            else:
                prev = 0
        if new == closure:
            return -1
        if k >= kmax:
            return None
        closure = new
        seed = None
        k += 1


def bidirectional(chunk, cols, s, e, budget=None):
    """Bidirectional level BFS on a wall-padded bytearray grid.

    The smaller frontier expands each level.  A frontier of one cell
    walks its corridor cell by cell without allocating a level list,
    and every 16 walk steps it tries to jump a long straight corridor
    in one slice operation: the jump is taken only when the segment
    ahead is open, unvisited, and has no side opening before its last
    cell, so the walked distance stays exact.
    """
    width = cols + 1
    grid = bytearray(b"#" * width + chunk + b"\n" + b"#" * width)
    s += width
    e += width
    grid[s] = 0
    grid[e] = 1
    front_a = [s]
    front_b = [e]
    dist_a = 0
    dist_b = 0
    mark_a = 0
    mark_b = 1
    cooldown = 0
    expanded = 0
    while front_a and front_b:
        if len(front_b) < len(front_a):
            front_a, front_b = front_b, front_a
            dist_a, dist_b = dist_b, dist_a
            mark_a, mark_b = mark_b, mark_a
        if len(front_a) == 1:
            p = front_a[0]
            while True:
                found = -1
                count = 0
                n = p - 1
                v = grid[n]
                if v == 46:  # '.'
                    found = n
                    count = 1
                elif v == mark_b:
                    return dist_a + dist_b + 1
                n = p + 1
                v = grid[n]
                if v == 46:
                    found = n
                    count += 1
                elif v == mark_b:
                    return dist_a + dist_b + 1
                n = p - width
                v = grid[n]
                if v == 46:
                    found = n
                    count += 1
                elif v == mark_b:
                    return dist_a + dist_b + 1
                n = p + width
                v = grid[n]
                if v == 46:
                    found = n
                    count += 1
                elif v == mark_b:
                    return dist_a + dist_b + 1
                if count != 1:
                    front_a = [p] if count else []
                    break
                step = found - p
                if cooldown:
                    cooldown -= 1
                elif not dist_a & 15 and 0 <= p + 8 * step < len(grid) \
                        and grid[p + 2 * step] == 46 \
                        and grid[p + 4 * step] == 46 \
                        and grid[p + 8 * step] == 46:
                    if step == 1:
                        seg = bytes(grid[p:p + width])
                        side1 = bytes(grid[p - width:p])
                        side2 = bytes(grid[p + width:p + 2 * width])
                    elif step == -1:
                        seg = bytes(grid[p - width + 1:p + 1][::-1])
                        side1 = bytes(grid[p - 2 * width + 1:p - width + 1][::-1])
                        side2 = bytes(grid[p + 1:p + width + 1][::-1])
                    elif step == width:
                        seg = bytes(grid[p::width])
                        side1 = bytes(grid[p - 1::width])
                        side2 = bytes(grid[p + 1::width])
                    else:
                        seg = bytes(grid[p::-width])
                        side1 = bytes(grid[p - 1::-width])
                        side2 = bytes(grid[p + 1::-width])
                    stop = len(seg)
                    for bad in (35, 10, mark_a, mark_b):
                        i = seg.find(bad, 1)
                        if 0 <= i < stop:
                            stop = i
                    ok = True
                    for side in (side1, side2):
                        part = side[:stop - 1]
                        if part.count(35) + part.count(10) != len(part):
                            ok = False
                            break
                    if ok and stop > 2:
                        q = p + (stop - 1) * step
                        mark = bytes([mark_a]) * stop
                        if step == 1:
                            grid[p:q + 1] = mark
                        elif step == -1:
                            grid[q:p + 1] = mark
                        elif step == width:
                            grid[p:q + 1:width] = mark
                        else:
                            grid[q:p + 1:width] = mark
                        dist_a += stop - 1
                        p = q
                        continue
                    cooldown = 32
                grid[found] = mark_a
                p = found
                dist_a += 1
                if budget is not None and not dist_a & 1023 \
                        and dist_a + dist_b > budget:
                    return None
            if not front_a:
                continue
        expanded += len(front_a)
        if budget is not None and expanded > budget:
            return None
        nxt = []
        append = nxt.append
        for p in front_a:
            n = p - 1
            v = grid[n]
            if v == 46:
                grid[n] = mark_a
                append(n)
            elif v == mark_b:
                return dist_a + dist_b + 1
            n = p + 1
            v = grid[n]
            if v == 46:
                grid[n] = mark_a
                append(n)
            elif v == mark_b:
                return dist_a + dist_b + 1
            n = p - width
            v = grid[n]
            if v == 46:
                grid[n] = mark_a
                append(n)
            elif v == mark_b:
                return dist_a + dist_b + 1
            n = p + width
            v = grid[n]
            if v == 46:
                grid[n] = mark_a
                append(n)
            elif v == mark_b:
                return dist_a + dist_b + 1
        front_a = nxt
        dist_a += 1
    return -1


def solve(chunk):
    nl = chunk.find(b"\n")
    cols = nl if nl >= 0 else len(chunk)
    width = cols + 1
    rows = (len(chunk) + 1) // width if nl >= 0 else 1
    s = chunk.find(b"S")
    e = chunk.find(b"E")
    sr, sc = divmod(s, width)
    er, ec = divmod(e, width)
    manhattan = abs(er - sr) + abs(ec - sc)
    if manhattan == 1:
        return 1
    if rows == 1:
        lo, hi = (s, e) if s < e else (e, s)
        return -1 if b"#" in chunk[lo:hi] else manhattan
    if cols == 1:
        lo, hi = (s, e) if s < e else (e, s)
        return -1 if b"#" in chunk[lo:hi:width] else manhattan
    walls = chunk.count(b"#")
    if walls == 0:
        return manhattan
    cells = rows * cols
    if cells >= 3000 and walls * 20 < cells * 9:  # wall share below 45%
        # Budget the layered search so abandoning it stays cheap next to
        # the BFS it would replace.  Sparse mazes (a wall line with one
        # gap, a door in a rectangle) can need many away moves while a
        # cell-by-cell BFS would visit nearly every open cell, so they
        # get a far larger budget.  Denser mazes keep a tight budget.
        if walls * 20 < cells:  # below 5% walls
            kmax = (cells - walls) // min(rows, cols)
        elif walls * 20 < cells * 3:  # below 15% walls
            kmax = (cells - walls) // (4 * min(rows, cols))
        else:
            kmax = (cells - walls) // (10 * min(rows, cols))
        if kmax < 4:
            kmax = 4
        ans = layered(chunk, rows, cols, sr, sc, er, ec, kmax)
        if ans is not None:
            return ans
    return bidirectional(chunk, cols, s, e)


def main():
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        out_path = "/output/" + name.rsplit(".", 1)[0] + ".out"
    else:
        data = sys.stdin.buffer.read()
    answers = []
    if data.strip():
        for chunk in data.split(b"\n\n"):
            if chunk.endswith(b"\n"):
                chunk = chunk[:-1]
            if chunk:
                answers.append(str(solve(chunk)))
    text = "\n".join(answers)
    if text:
        text += "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
