"""The threat input features of an HNN net (the JQT1THR1 trailer, src/hnn/threats.h), for the trainer and hnn_ref.py.

A feature is an attack that is active in the position: an attacker (any piece but a king) on `from` attacks the square
`to` and a victim (any piece but a king, of either colour) stands there. Kings block and act as cannon screens. Each
perspective P sees the attack oriented (P's home rank = rank 0, mirrored left-right with P's king-bucket mirror flag)
and coloured relative to P: code = kind + (0 for P's pieces, 7 for the other side's), kind R N B A C P D = 0..6, where D
is a face-down piece, which moves as the piece of its start point (darkRole) with the face-down restrictions (a
face-down elephant stays on its own half, a face-down advisor in its palace). The movement rules are the engine's:
revealed advisors and elephants move anywhere on the board, soldiers forward and, across the river, sideways, cannons
over exactly one screen, horse legs and elephant eyes block.

The index of (attacker code, from, to, victim code), from and to oriented, enumerates a = 0..13, from = 0..89,
to = 0..89 ascending, v = 0..13 and counts every valid tuple; a tuple is left out (index -1) when it is the "reverse
duplicate" of another one: same movement kind (not a horse), the victim on `to` attacks `from` with the same geometry,
and from < to. DIMS = 91521. The net adds one int8 row of Wt lanes per active feature into the first Wt lanes of the
accumulator (no PSQT).

  tables()                                        # the index table and the candidate attacks (numpy, built once)
  ThreatFeaturizer(dev, scheme)(raw)              # torch, on the device: the active features of records, as the
                                                  # (flat, offsets) of an embedding bag (train.py, hnn_ref.py)
"""
import numpy as np

DIMS = 91521
MAGIC = b"JQT1THR1"
NCODE = 14
KING, ROOK, HORSE, ELEPHANT, ADVISOR, CANNON, SOLDIER, DARK = 1, 2, 3, 4, 5, 6, 7, 8
KIND_TYPE = [ROOK, HORSE, ELEPHANT, ADVISOR, CANNON, SOLDIER, DARK]   # kind index -> piece type (kind = type - 2)
LINE, HORSE_P, ELEPH_P, ADV_P = 0, 1, 2, 3                            # candidate pair kinds


def on_board(f, r):
    return 0 <= f < 9 and 0 <= r < 10


def own_half(c, s):
    return s // 9 <= 4 if c == 0 else s // 9 >= 5


def in_palace(c, s):
    return 3 <= s % 9 <= 5 and (s // 9 <= 2 if c == 0 else s // 9 >= 7)


def dark_roles():
    """darkRole[c][s]: the piece type of colour c's start point s (0 elsewhere), as src/tables.cpp."""
    dr = np.zeros((2, 90), np.int64)
    starts = [(0, 0, ROOK), (8, 0, ROOK), (1, 0, HORSE), (7, 0, HORSE), (2, 0, ELEPHANT), (6, 0, ELEPHANT),
              (3, 0, ADVISOR), (5, 0, ADVISOR), (1, 2, CANNON), (7, 2, CANNON),
              (0, 3, SOLDIER), (2, 3, SOLDIER), (4, 3, SOLDIER), (6, 3, SOLDIER), (8, 3, SOLDIER)]
    for f, r, t in starts:
        dr[0, r * 9 + f] = t
        dr[1, (9 - r) * 9 + f] = t
    return dr


DARK_ROLE = dark_roles()


def geometry(c, k, dark, s):
    """Unblocked attack squares of colour c, movement kind k on s (dark: the face-down restrictions)."""
    f, r = s % 9, s // 9
    out = []
    if k in (ROOK, CANNON):
        for df, dr in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            j = 1 if k == CANNON else 0   # a cannon never takes the first square of a ray
            sq = [(f + df * i, r + dr * i) for i in range(1, 10) if on_board(f + df * i, r + dr * i)]
            out += [y * 9 + x for x, y in sq[j:]]
    elif k == HORSE:
        for hf, hr in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
            if on_board(f + hf, r + hr):
                out.append((r + hr) * 9 + f + hf)
    elif k == ELEPHANT:
        for ef, er in ((2, 2), (2, -2), (-2, 2), (-2, -2)):
            t = (r + er) * 9 + f + ef
            if on_board(f + ef, r + er) and (not dark or own_half(c, t)):
                out.append(t)
    elif k == ADVISOR:
        for ef, er in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            t = (r + er) * 9 + f + ef
            if on_board(f + ef, r + er) and (not dark or in_palace(c, t)):
                out.append(t)
    elif k == SOLDIER:
        t = s + (9 if c == 0 else -9)
        if 0 <= t < 90:
            out.append(t)
        if not own_half(c, s):
            if f > 0:
                out.append(s - 1)
            if f < 8:
                out.append(s + 1)
    return out


def index_table():
    """E[a, from, to, v] (oriented squares, relative codes) -> feature index, -1 for no feature (src/hnn/threats.cpp
    init(): the same enumeration)."""
    def code_on(code, s):
        return KIND_TYPE[code % 7] != DARK or DARK_ROLE[0 if code < 7 else 1, s] != 0

    def code_move(code, s):
        t = KIND_TYPE[code % 7]
        return int(DARK_ROLE[0 if code < 7 else 1, s]) if t == DARK else t

    geom = {}

    def gset(code, s):
        if (code, s) not in geom:
            geom[code, s] = set(geometry(0 if code < 7 else 1, code_move(code, s), KIND_TYPE[code % 7] == DARK, s))
        return geom[code, s]

    E = np.full((NCODE, 90, 90, NCODE), -1, np.int32)
    cnt = 0
    for a in range(NCODE):
        for fr in range(90):
            if not code_on(a, fr):
                continue
            ak = code_move(a, fr)
            for to in sorted(gset(a, fr)):
                for v in range(NCODE):
                    if not code_on(v, to):
                        continue
                    if code_move(v, to) == ak and ak != HORSE and fr < to and fr in gset(v, to):
                        continue
                    E[a, fr, to, v] = cnt
                    cnt += 1
    assert cnt == DIMS, f"threat features: {cnt}, expected {DIMS}"
    return E


class Tables:
    """The index table and the candidate attacks: every (from, to) pair one movement kind can attack, with the
    squares that must be empty (line: those between; horse: the leg; elephant: the eye)."""

    def __init__(self):
        self.E = index_table()
        fr, to, kind, sold = [], [], [], []
        mid = []
        for s in range(90):
            f, r = s % 9, s // 9
            for t in range(90):
                if t == s:
                    continue
                tf, tr = t % 9, t // 9
                if tf == f or tr == r:   # a line: rook, cannon, soldier
                    k = LINE
                    step = (np.sign(tf - f), np.sign(tr - r))
                    n = max(abs(tf - f), abs(tr - r))
                    m = [(r + step[1] * i) * 9 + f + step[0] * i for i in range(1, n)]
                elif (abs(tf - f), abs(tr - r)) in ((1, 2), (2, 1)):
                    k = HORSE_P
                    m = [(r + (tr - r) // 2) * 9 + f] if abs(tr - r) == 2 else [r * 9 + f + (tf - f) // 2]
                elif abs(tf - f) == 2 and abs(tr - r) == 2:
                    k, m = ELEPH_P, [(r + tr) // 2 * 9 + (f + tf) // 2]
                elif abs(tf - f) == 1 and abs(tr - r) == 1:
                    k, m = ADV_P, []
                else:
                    continue
                # soldier of colour c on s attacks t: one step forward, or sideways once across the river
                sc = [t == s + (9 if c == 0 else -9) or (tr == r and abs(tf - f) == 1 and not own_half(c, s))
                      for c in range(2)]
                fr.append(s); to.append(t); kind.append(k); sold.append(sc); mid.append(m)
        P = len(fr)
        self.P = P
        self.fr, self.to, self.kind = np.array(fr), np.array(to), np.array(kind)
        self.sold = np.array(sold, bool).T                     # (2, P)
        self.mid = np.zeros((P, 90), np.float32)
        for i, m in enumerate(mid):
            self.mid[i, m] = 1
        self.half = np.array([[own_half(c, s) for s in range(90)] for c in range(2)])     # (2, 90)
        self.pal = np.array([[in_palace(c, s) for s in range(90)] for c in range(2)])     # (2, 90)
        ot = np.zeros((2, 2, 90), np.int64)   # [perspective][mirror][square] -> oriented square
        for p in range(2):
            for m in range(2):
                for s in range(90):
                    o = s if p == 0 else (9 - s // 9) * 9 + s % 9
                    if m:
                        o = o // 9 * 9 + 8 - o % 9
                    ot[p, m, s] = o
        self.ot = ot


_TABLES = None


def tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = Tables()
    return _TABLES


class ThreatFeaturizer:
    """The active threat features of records, in torch, on the device: (flat, offsets) for an embedding bag.

      ThreatFeaturizer(dev, scheme)(raw)          raw (B,112) uint8 records -> the 2 B bags in the trainer's order
                                                  (record-major; perspective 0 = side to move, 1 = the opponent), with
                                                  the king-bucket mirror of each perspective's king (scheme)
      ThreatFeaturizer(dev).bags(board, persp, mirror)   board (B,90), persp and mirror (B,K): any K perspectives
    """

    def __init__(self, dev, scheme=None, chunk=8192):
        import torch
        self.torch, self.dev, self.chunk = torch, dev, chunk
        T = tables()
        t = lambda a, dt=torch.long: torch.as_tensor(np.ascontiguousarray(a), device=dev, dtype=dt)
        self.E = t(T.E.reshape(-1), torch.int32)
        self.fr, self.to, self.kind = t(T.fr), t(T.to), t(T.kind)
        self.sold, self.half, self.pal = t(T.sold, torch.bool), t(T.half, torch.bool), t(T.pal, torch.bool)
        self.mid = t(T.mid.T, torch.float16 if dev.type == "cuda" else torch.float32)   # exact for these counts
        self.ot, self.dr = t(T.ot), t(DARK_ROLE, torch.uint8)
        self.P = T.P
        self.mirt = None
        if scheme is not None:
            import hnn_ref as HR
            self.mirt = t(HR.king_tables(scheme)[1])

    def __call__(self, raw):
        torch = self.torch
        raw = raw.to(self.dev)
        board = raw[:, :90]
        typ, col = board & 15, board >> 4
        stm = raw[:, 90].long()
        ks = torch.stack([((typ == KING) & (col == c)).long().argmax(1) for c in range(2)], 1)   # king squares
        persp = torch.stack([stm, 1 - stm], 1)
        own = ks.gather(1, persp)
        ko = torch.where(persp == 0, own, (9 - own // 9) * 9 + own % 9)
        return self.bags(board, persp, self.mirt[(ko // 9) * 3 + ko % 9 - 3])

    def bags(self, board, persp, mirror):
        torch = self.torch
        board = torch.as_tensor(board).to(self.dev, torch.uint8)
        persp, mirror = torch.as_tensor(persp).to(self.dev).long(), torch.as_tensor(mirror).to(self.dev).long()
        B, K = persp.shape
        ar = torch.arange(self.P, device=self.dev)
        sq = torch.arange(90, device=self.dev)
        out_b, out_i = [], []
        for s in range(0, B, self.chunk):
            typ, col = board[s:s + self.chunk] & 15, board[s:s + self.chunk] >> 4
            colc = col.clamp(max=1).long()
            mk = torch.where(typ == DARK, self.dr[colc, sq], typ)                    # movement kind
            cnt = (typ > 0).to(self.mid.dtype) @ self.mid                            # (n,P) squares that block
            at, am, acl, vt = typ[:, self.fr], mk[:, self.fr], colc[:, self.fr], typ[:, self.to]
            ok = (at > 0) & (at != KING) & (vt > 0) & (vt != KING)
            k, dark, z = self.kind, at == DARK, cnt == 0
            cond = (k == LINE) & (((am == ROOK) & z) | ((am == CANNON) & (cnt == 1)) |
                                  ((am == SOLDIER) & self.sold[acl, ar]))
            cond |= (k == HORSE_P) & (am == HORSE) & z
            cond |= (k == ELEPH_P) & (am == ELEPHANT) & z & (~dark | self.half[acl, self.to])
            cond |= (k == ADV_P) & (am == ADVISOR) & (~dark | self.pal[acl, self.to])
            n, i = torch.nonzero(ok & cond, as_tuple=True)
            fr, to = self.fr[i], self.to[i]
            a_t, a_c = typ[n, fr].long(), col[n, fr].long()
            v_t, v_c = typ[n, to].long(), col[n, to].long()
            for kk in range(K):
                pn, mn = persp[s + n, kk], mirror[s + n, kk]
                a = a_t - 2 + torch.where(a_c == pn, 0, 7)
                v = v_t - 2 + torch.where(v_c == pn, 0, 7)
                x = self.E[((a * 90 + self.ot[pn, mn, fr]) * 90 + self.ot[pn, mn, to]) * NCODE + v].long()
                keep = x >= 0
                out_b.append((n[keep] + s) * K + kk)
                out_i.append(x[keep])
        bags, idx = torch.cat(out_b), torch.cat(out_i)
        bags, order = torch.sort(bags, stable=True)
        counts = torch.bincount(bags, minlength=K * B)
        return idx[order], torch.cumsum(counts, 0) - counts
