/*
  Maskfish, a UCI jieqi engine
  Copyright (C) 2026 The Maskfish developers (see AUTHORS file)

  Maskfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Maskfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

// Test of the threat input features (src/hnn/threats.*) and of the incremental update of a net that has them, along
// random games with random reveals, from the start position:
//  - the three generators of a move's tuple changes (gen_move_bb, gen_move, gen_move_ref) give the same multiset,
//    within thr::MAX_DIRTY, and the board after the move they leave is the position's;
//  - the active tuples before the move, changed by those of the move, are the active tuples after it (gen_all),
//    within thr::MAX_ACTIVE;
//  - the compact index table gives the full table's index (index_of, index_of_ref), both perspectives and mirrors;
//  - the accumulator updated move by move (make_delta, update; a king that changes bucket refreshes that side) equals
//    a full computation (refresh_nocache) and gives the same evaluation, at every ply.
//
//   maskfish_threattest NET [GAMES] [SEED]      NET: a net with threat features (tests/testnet.py --threats)
#include "hnn/hnnue.h"
#include "hnn/threats.h"
#include "position.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace jq;

namespace {

int failures = 0;
void fail(const std::string& what, const Position& p) {
    if (++failures <= 10) std::printf("FAIL %s\n%s\n", what.c_str(), p.pretty().c_str());
}

std::vector<uint32_t> sorted(const uint32_t* a, int n) {
    std::vector<uint32_t> v(a, a + n);
    std::sort(v.begin(), v.end());
    return v;
}

bool same_acc(const hnn::Acc& a, const hnn::Acc& b) {
    const int W = hnn::width();
    for (int p = 0; p < 2; ++p)
        if (std::memcmp(a.v[p], b.v[p], sizeof(int16_t) * std::size_t(W)) || std::memcmp(a.ps[p], b.ps[p], sizeof a.ps[p]))
            return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: maskfish_threattest NET [GAMES] [SEED]\n");
        return 2;
    }
    const int games = argc > 2 ? std::atoi(argv[2]) : 200;
    const uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1;
    init_tables();
    std::string err;
    if (!hnn::load(argv[1], &err)) {
        std::printf("cannot load %s: %s\n", argv[1], err.c_str());
        return 2;
    }
    if (!hnn::threats_on()) {
        std::printf("%s has no threat features\n", argv[1]);
        return 2;
    }
    std::mt19937_64 rng(seed);
    uint64_t plies = 0, tuples = 0, kingRefreshes = 0, indexChecks = 0;
    int maxDirty = 0, maxActive = 0;
    constexpr int BIG = 4096;  // room beyond the engine's bounds, so that an overflow is seen, not written past
    static uint32_t a1[BIG], a2[BIG], a3[BIG], before[BIG], after[BIG];
    for (int g = 0; g < games && failures < 10; ++g) {
        Position p;
        p.set_fen(START_FEN);
        hnn::Acc acc, next, ref;
        hnn::refresh(p, acc);
        for (int ply = 0; ply < 300 && failures < 10; ++ply) {
            Move ml[MAX_MOVES];
            const int n = p.gen_legal(ml);
            if (n == 0) break;
            Move m = ml[rng() % unsigned(n)];
            if (p.is_dark_move(m)) {  // a reveal drawn from the mover's urn
                const Color c = p.stm;
                int r = int(rng() % unsigned(p.urnTotal[c])), sl = 0;
                while (r >= p.urn[c][sl]) r -= p.urn[c][sl++];
                m = make_move(from_sq(m), to_sq(m), slot_type(sl));
            }
            // the generators
            const thr::BBIn in{p.occBB, p.darkBB, p.byRoleBB, p.byColorBB};
            Piece b1[NUM_SQ], b2[NUM_SQ], b3[NUM_SQ];
            const int n1 = thr::gen_move_bb(p.board, in, m, a1, b1);
            const int n2 = thr::gen_move(p.board, m, a2, b2);
            const int n3 = thr::gen_move_ref(p.board, m, a3, b3);
            maxDirty = std::max({maxDirty, n1, n2, n3});
            tuples += uint64_t(n1);
            if (std::max({n1, n2, n3}) > thr::MAX_DIRTY) fail("more tuple changes than MAX_DIRTY", p);
            const auto s1 = sorted(a1, n1);
            if (s1 != sorted(a2, n2) || s1 != sorted(a3, n3)) fail("the generators differ on " + move_str(m), p);
            if (std::memcmp(b1, b2, NUM_SQ) || std::memcmp(b1, b3, NUM_SQ)) fail("boards after " + move_str(m) + " differ", p);
            const int nb = thr::gen_all(p.board, before);
            // the accumulator, incrementally
            hnn::Delta d;
            hnn::make_delta(p, m, d);
            kingRefreshes += uint64_t(d.refP[0] + d.refP[1]);
            hnn::update(acc, next, d);
            StateInfo st;
            p.do_move(m, st);
            ++plies;
            if (std::memcmp(b1, p.board, NUM_SQ)) fail("board after " + move_str(m) + " is not the position's", p);
            // active before + changes = active after (multisets of tuples without the add bit)
            const int na = thr::gen_all(p.board, after);
            maxActive = std::max({maxActive, nb, na});
            if (std::max(nb, na) > thr::MAX_ACTIVE) fail("more active tuples than MAX_ACTIVE", p);
            std::map<uint32_t, int> cnt;
            for (int i = 0; i < nb; ++i) ++cnt[before[i] & 0x7FFFFFFFu];
            for (int i = 0; i < n1; ++i) cnt[a1[i] & 0x7FFFFFFFu] += (a1[i] >> 31) ? 1 : -1;
            for (int i = 0; i < na; ++i) --cnt[after[i] & 0x7FFFFFFFu];
            if (std::any_of(cnt.begin(), cnt.end(), [](const auto& e) { return e.second != 0; }))
                fail("active tuples before, changed by " + move_str(m) + ", are not those after", p);
            for (int i = 0; i < na; ++i)
                for (int q = 0; q < 2; ++q)
                    for (int mi = 0; mi < 2; ++mi) {
                        ++indexChecks;
                        if (thr::index_of(after[i], q, mi) != thr::index_of_ref(after[i], q, mi))
                            fail("index_of differs from index_of_ref", p);
                    }
            // the accumulator, in full
            hnn::refresh_nocache(p, ref);
            if (!same_acc(next, ref)) fail("incremental accumulator differs from the full one after " + move_str(m), p);
            if (hnn::evaluate(next, p.stm) != hnn::evaluate(ref, p.stm)) fail("evaluations differ", p);
            acc = next;
        }
    }
    std::printf("threat_test: games %d plies %llu tuple changes %llu (max %d of %d) active max %d of %d, king refreshes "
                "%llu, index checks %llu, failures %d\n",
                games, (unsigned long long)plies, (unsigned long long)tuples, maxDirty, thr::MAX_DIRTY, maxActive,
                thr::MAX_ACTIVE, (unsigned long long)kingRefreshes, (unsigned long long)indexChecks, failures);
    return failures ? 1 : 0;
}
