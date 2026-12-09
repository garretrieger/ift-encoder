#include "ift/freq/cnf_decomposition.h"

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/types/span.h"
#include "gtest/gtest.h"
#include "ift/common/int_set.h"
#include "ift/encoder/types.h"

using absl::Span;
using ift::common::SegmentSet;
using ift::encoder::segment_index_t;

namespace ift::freq {
namespace {

bool EvalClauseMask(const SegmentSet& clause, uint32_t mask) {
  for (segment_index_t s : clause) {
    if ((mask & (uint32_t{1} << s)) != 0) {
      return true;
    }
  }
  return false;
}

bool EvalCnfMask(Span<const SegmentSet> clauses, uint32_t mask) {
  for (const SegmentSet& c : clauses) {
    if (!EvalClauseMask(c, mask)) {
      return false;
    }
  }
  return true;
}

TEST(CnfDecompositionTest, SimplifyCnfClauses) {
  std::vector<SegmentSet> clauses = {
      SegmentSet{1, 2, 3}, SegmentSet{2, 3},    SegmentSet{2, 3},
      SegmentSet{0, 4},    SegmentSet{0, 1, 4},
  };
  SimplifyCnfClauses(clauses);
  std::vector<SegmentSet> expected = {
      SegmentSet{0, 4},
      SegmentSet{2, 3},
  };
  EXPECT_EQ(clauses, expected);
}

TEST(CnfDecompositionTest, ExtractCommonDisjunction) {
  EXPECT_TRUE(ExtractCommonDisjunction({}).empty());
  EXPECT_EQ(ExtractCommonDisjunction(
                std::vector<SegmentSet>{{1, 2, 3}, {2, 3, 4}, {2, 3, 5}}),
            (SegmentSet{2, 3}));
  EXPECT_TRUE(
      ExtractCommonDisjunction(std::vector<SegmentSet>{{1, 2}, {2, 3}, {3, 4}})
          .empty());
}

TEST(CnfDecompositionTest, SplitConjunctiveComponents) {
  std::vector<SegmentSet> clauses = {
      SegmentSet{0, 1}, SegmentSet{2, 3}, SegmentSet{1, 4},
      SegmentSet{5},    SegmentSet{3, 6},
  };
  auto comps = SplitConjunctiveComponents(clauses);
  ASSERT_EQ(comps.size(), 3);
  EXPECT_EQ(comps[0], (std::vector<SegmentSet>{{0, 1}, {1, 4}}));
  EXPECT_EQ(comps[1], (std::vector<SegmentSet>{{2, 3}, {3, 6}}));
  EXPECT_EQ(comps[2], (std::vector<SegmentSet>{{5}}));
}

TEST(CnfDecompositionTest, TryFactorCartesianDisjunction_ExactOrOfAnds) {
  // (0 AND 1) OR (2 AND 3) in CNF:
  //   (0 OR 2) AND (0 OR 3) AND (1 OR 2) AND (1 OR 3)
  std::vector<SegmentSet> clauses = {
      SegmentSet{0, 2},
      SegmentSet{0, 3},
      SegmentSet{1, 2},
      SegmentSet{1, 3},
  };
  SimplifyCnfClauses(clauses);
  auto factors = TryFactorCartesianDisjunction(clauses);
  ASSERT_TRUE(factors.has_value());
  ASSERT_EQ(factors->size(), 2);

  // Verify exact Boolean equivalence across all 2^4 assignments.
  for (uint32_t mask = 0; mask < (1u << 4); ++mask) {
    bool lhs = EvalCnfMask(clauses, mask);
    bool rhs = false;
    for (const auto& f : *factors) {
      rhs = rhs || EvalCnfMask(f, mask);
    }
    EXPECT_EQ(lhs, rhs) << "mask=" << mask;
  }
}

TEST(CnfDecompositionTest,
     TryFactorCartesianDisjunction_ThreeWayWithRemainder) {
  // ((0 AND 1) OR (2 AND 3)) OR (4 AND 5) where factor 0 is itself non-atomic
  // on {0, 1, 2, 3} and factor 1 is (4 AND 5) — tests merging non-hitting
  // components into a remainder factor.
  // Specifically:
  //   F0 = (0 OR 2) AND (0 OR 3) AND (1 OR 2) AND (1 OR 3)  (4 clauses)
  //   F1 = 4 AND 5                                          (2 clauses)
  //   F0 OR F1 has 4 * 2 = 8 clauses.
  std::vector<SegmentSet> f0 = {{0, 2}, {0, 3}, {1, 2}, {1, 3}};
  std::vector<SegmentSet> f1 = {{4}, {5}};
  std::vector<SegmentSet> clauses;
  for (const auto& a : f0) {
    for (const auto& b : f1) {
      SegmentSet u = a;
      u.union_set(b);
      clauses.push_back(std::move(u));
    }
  }
  SimplifyCnfClauses(clauses);

  auto factors = TryFactorCartesianDisjunction(clauses);
  ASSERT_TRUE(factors.has_value());
  ASSERT_EQ(factors->size(), 3);

  for (uint32_t mask = 0; mask < (1u << 6); ++mask) {
    bool lhs = EvalCnfMask(clauses, mask);
    bool rhs = false;
    for (const auto& f : *factors) {
      rhs = rhs || EvalCnfMask(f, mask);
    }
    EXPECT_EQ(lhs, rhs) << "mask=" << mask;
  }
}

TEST(CnfDecompositionTest,
     TryFactorCartesianDisjunction_NonCartesianReturnsNullopt) {
  // (0 OR 1) AND (1 OR 2) AND (0 OR 2) (majority of 3 vars) cannot be
  // factored as a Cartesian disjunction on disjoint variable subsets.
  std::vector<SegmentSet> clauses = {
      SegmentSet{0, 1},
      SegmentSet{0, 2},
      SegmentSet{1, 2},
  };
  SimplifyCnfClauses(clauses);
  EXPECT_EQ(TryFactorCartesianDisjunction(clauses), std::nullopt);
}

TEST(CnfDecompositionTest, TryShannonSplit_TwinGroupAndBooleanEquivalence) {
  // Majority-like CNF with a twin group {0, 1} appearing together in 2 of 3
  // clauses:
  //   (0 OR 1 OR 2) AND (0 OR 1 OR 3) AND (2 OR 3)
  std::vector<SegmentSet> clauses = {
      SegmentSet{0, 1, 2},
      SegmentSet{0, 1, 3},
      SegmentSet{2, 3},
  };
  SimplifyCnfClauses(clauses);

  auto split = TryShannonSplit(clauses);
  ASSERT_TRUE(split.has_value());
  // Twin group {0, 1} covers 2 clauses (tied with {2} and {3}, broken by
  // larger twin group size 2 > 1).
  EXPECT_EQ(split->split_group, (SegmentSet{0, 1}));
  EXPECT_EQ(split->when_true, (std::vector<SegmentSet>{{2, 3}}));
  EXPECT_EQ(split->when_false, (std::vector<SegmentSet>{{2}, {3}}));

  // Verify exact monotone Shannon equivalence across all 2^4 assignments:
  //   Phi == (W AND when_true) OR when_false.
  for (uint32_t mask = 0; mask < (1u << 4); ++mask) {
    bool lhs = EvalCnfMask(clauses, mask);
    bool w = EvalClauseMask(split->split_group, mask);
    bool rhs = (w && EvalCnfMask(split->when_true, mask)) ||
               EvalCnfMask(split->when_false, mask);
    EXPECT_EQ(lhs, rhs) << "mask=" << mask;
  }
}

TEST(CnfDecompositionTest, TryShannonSplit_NoSharedSegmentReturnsNullopt) {
  std::vector<SegmentSet> clauses = {
      SegmentSet{0, 1},
      SegmentSet{2, 3},
      SegmentSet{4, 5},
  };
  SimplifyCnfClauses(clauses);
  EXPECT_EQ(TryShannonSplit(clauses), std::nullopt);
}

}  // namespace
}  // namespace ift::freq
