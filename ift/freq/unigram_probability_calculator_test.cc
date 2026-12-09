#include "ift/freq/unigram_probability_calculator.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "gtest/gtest.h"
#include "ift/common/int_set.h"
#include "ift/encoder/segment.h"
#include "ift/encoder/segment_list.h"
#include "ift/encoder/subset_definition.h"
#include "ift/freq/probability_bound.h"
#include "ift/freq/probability_calculator.h"
#include "ift/freq/unicode_frequencies.h"

using ift::common::SegmentSet;
using ift::encoder::Segment;
using ift::encoder::SegmentList;
using ift::encoder::SubsetDefinition;

namespace ift::freq {

TEST(UnigramProbabilityCalculatorTest, ComputeProbability) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);
  builder.Add(2, 2, 20);
  builder.Add(3, 3, 5);

  auto calculator =
      std::make_shared<UnigramProbabilityCalculator>(builder.Build());

  auto segments = SegmentList::Create({Segment{{1, 2}}, Segment{{1, 3}}});
  auto seg_calc = *ProbabilityCalculator::BindToSegments(calculator, segments);

  double p1 = 10.0 / 20.0;
  double p2 = 20.0 / 20.0;
  double expected_prob1 = 1.0 - (1.0 - p1) * (1.0 - p2);

  ProbabilityBound bound1 = seg_calc->ComputeProbability(0);
  EXPECT_DOUBLE_EQ(bound1.Min(), expected_prob1);
  EXPECT_DOUBLE_EQ(bound1.Max(), expected_prob1);
  EXPECT_DOUBLE_EQ(calculator->ComputeProbability(SubsetDefinition{1, 2}).Min(),
                   expected_prob1);

  double p3 = 5.0 / 20.0;
  double expected_prob2 = 1.0 - (1.0 - p1) * (1.0 - p3);

  ProbabilityBound bound2 = seg_calc->ComputeProbability(1);
  EXPECT_DOUBLE_EQ(bound2.Min(), expected_prob2);
  EXPECT_DOUBLE_EQ(bound2.Max(), expected_prob2);
  EXPECT_DOUBLE_EQ(calculator->ComputeProbability(SubsetDefinition{1, 3}).Min(),
                   expected_prob2);
}

TEST(UnigramProbabilityCalculatorTest, ComputeMergedProbability) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);
  builder.Add(2, 2, 20);
  builder.Add(3, 3, 5);

  auto calculator =
      std::make_shared<UnigramProbabilityCalculator>(builder.Build());

  auto segments = SegmentList::Create({Segment{{1}}, Segment{{3}}});
  auto seg_calc = *ProbabilityCalculator::BindToSegments(calculator, segments);

  double p1 = 10.0 / 20.0;
  double p3 = 5.0 / 20.0;
  double expected_prob1 = 1.0 - (1.0 - p1) * (1.0 - p3);

  ProbabilityBound bound = seg_calc->ComputeMergedProbability({0, 1});
  EXPECT_DOUBLE_EQ(bound.Min(), expected_prob1);
  EXPECT_DOUBLE_EQ(bound.Max(), expected_prob1);
}

TEST(UnigramProbabilityCalculatorTest, ComputeConjunctiveProbability) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);

  UnigramProbabilityCalculator calculator(builder.Build());

  std::vector<ProbabilityBound> bounds{ProbabilityBound{0.2, 0.2}};
  ProbabilityBound bound = calculator.ComputeConjunctiveProbability(bounds);
  EXPECT_DOUBLE_EQ(bound.Min(), 0.2);
  EXPECT_DOUBLE_EQ(bound.Max(), 0.2);

  bounds = {ProbabilityBound{0.5, 0.5}, ProbabilityBound{0.7, 0.7}};
  bound = calculator.ComputeConjunctiveProbability(bounds);
  EXPECT_DOUBLE_EQ(bound.Min(), 0.5 * 0.7);
  EXPECT_DOUBLE_EQ(bound.Max(), 0.5 * 0.7);

  bounds = {ProbabilityBound{0.5, 0.5}, ProbabilityBound{0.2, 0.2},
            ProbabilityBound{0.7, 0.7}};
  bound = calculator.ComputeConjunctiveProbability(bounds);
  EXPECT_DOUBLE_EQ(bound.Min(), 0.5 * 0.7 * 0.2);
  EXPECT_DOUBLE_EQ(bound.Max(), 0.5 * 0.7 * 0.2);

  bounds = {};
  bound = calculator.ComputeConjunctiveProbability(bounds);
  EXPECT_DOUBLE_EQ(bound.Min(), 1.0);
  EXPECT_DOUBLE_EQ(bound.Max(), 1.0);
}

TEST(UnigramProbabilityCalculatorTest, SegmentCacheAutoInvalidates) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);
  builder.Add(2, 2, 20);
  builder.Add(3, 3, 5);

  auto calculator =
      std::make_shared<UnigramProbabilityCalculator>(builder.Build());

  auto segments =
      SegmentList::Create({Segment{{1}}, Segment{{2}}, Segment{{3}}});
  auto seg_calc = *ProbabilityCalculator::BindToSegments(calculator, segments);
  double p1 = 10.0 / 20.0;
  double p3 = 5.0 / 20.0;

  // Populate segment 0 with {1}
  EXPECT_DOUBLE_EQ(seg_calc->ComputeProbability(0).Min(), p1);

  // Mutating segment 0 automatically invalidates its cache entry.
  segments->Set(0, Segment{{3}});
  EXPECT_DOUBLE_EQ(seg_calc->ComputeProbability(0).Min(), p3);

  // Resetting the SegmentList automatically invalidates and resizes.
  segments->Reset({Segment{{1}}, Segment{{2}}, Segment{{3}}});
  EXPECT_DOUBLE_EQ(seg_calc->ComputeProbability(0).Min(), p1);

  ProbabilityBound merged =
      seg_calc->ComputeMergedProbability(SegmentSet{0, 2});
  EXPECT_DOUBLE_EQ(merged.Min(), 1.0 - (1.0 - p1) * (1.0 - p3));
}

TEST(UnigramProbabilityCalculatorTest, BindToSegmentsValidationAndLifetime) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);
  builder.Add(2, 2, 20);
  auto calculator =
      std::make_shared<UnigramProbabilityCalculator>(builder.Build());
  auto segments = SegmentList::Create({Segment{{1}}, Segment{{2}}});

  EXPECT_TRUE(absl::IsInvalidArgument(
      ProbabilityCalculator::BindToSegments(nullptr, segments).status()));
  EXPECT_TRUE(absl::IsInvalidArgument(
      ProbabilityCalculator::BindToSegments(calculator, nullptr).status()));

  auto seg_calc = *ProbabilityCalculator::BindToSegments(calculator, segments);
  calculator.reset();
  segments.reset();

  double p1 = 10.0 / 20.0;
  double p2 = 20.0 / 20.0;
  EXPECT_DOUBLE_EQ(seg_calc->ComputeProbability(0).Min(), p1);
  EXPECT_DOUBLE_EQ(seg_calc->ComputeMergedProbability({0, 1}).Min(),
                   1.0 - (1.0 - p1) * (1.0 - p2));
}

TEST(UnigramProbabilityCalculatorTest, ClearCache) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 10);
  builder.Add(2, 2, 20);
  builder.Add(3, 3, 5);

  UnigramProbabilityCalculator calculator(builder.Build());
  EXPECT_EQ(calculator.CacheSize(), 0);

  ProbabilityBound b1 = calculator.ComputeProbability(SubsetDefinition{1, 3});
  EXPECT_GT(calculator.CacheSize(), 0);

  calculator.ClearCache();
  EXPECT_EQ(calculator.CacheSize(), 0);

  ProbabilityBound b2 = calculator.ComputeProbability(SubsetDefinition{1, 3});
  EXPECT_DOUBLE_EQ(b2.Min(), b1.Min());
  EXPECT_DOUBLE_EQ(b2.Max(), b1.Max());
  EXPECT_GT(calculator.CacheSize(), 0);
}

namespace {

double ExactIndependentCnfProbability(absl::Span<const SegmentSet> clauses,
                                      const std::vector<double>& seg_probs) {
  size_t n = seg_probs.size();
  double total = 0.0;
  for (uint32_t mask = 0; mask < (1u << n); ++mask) {
    bool sat = true;
    for (const SegmentSet& clause : clauses) {
      bool clause_sat = false;
      for (uint32_t s : clause) {
        if ((mask & (uint32_t{1} << s)) != 0) {
          clause_sat = true;
          break;
        }
      }
      if (!clause_sat) {
        sat = false;
        break;
      }
    }
    if (!sat) continue;
    double p_mask = 1.0;
    for (size_t i = 0; i < n; ++i) {
      p_mask *= ((mask & (uint32_t{1} << i)) != 0) ? seg_probs[i]
                                                   : (1.0 - seg_probs[i]);
    }
    total += p_mask;
  }
  return total;
}

}  // namespace

TEST(UnigramProbabilityCalculatorTest,
     ComputeConjunctiveClauseProbability_MatchesExactTruthTable) {
  UnicodeFrequenciesBuilder builder;
  builder.Add(1, 1, 100);
  builder.Add(2, 2, 70);
  builder.Add(3, 3, 55);
  builder.Add(4, 4, 40);
  builder.Add(5, 5, 25);
  builder.Add(6, 6, 15);
  builder.Add(7, 7, 10);
  auto calculator =
      std::make_shared<UnigramProbabilityCalculator>(builder.Build());

  auto segments = SegmentList::Create({
      Segment{{2}},  // 0: 0.70
      Segment{{3}},  // 1: 0.55
      Segment{{4}},  // 2: 0.40
      Segment{{5}},  // 3: 0.25
      Segment{{6}},  // 4: 0.15
      Segment{{7}},  // 5: 0.10
  });
  auto seg_calc = *ProbabilityCalculator::BindToSegments(calculator, segments);
  const std::vector<double> probs = {0.70, 0.55, 0.40, 0.25, 0.15, 0.10};

  // 1. Common disjunction: (0 OR 2) AND (2 OR 3) == 2 OR (0 AND 3).
  std::vector<SegmentSet> common_disj = {{0, 2}, {2, 3}};
  auto b1 = seg_calc->ComputeConjunctiveClauseProbability(common_disj);
  ASSERT_TRUE(b1.ok()) << b1.status();
  EXPECT_NEAR(b1->Value(), ExactIndependentCnfProbability(common_disj, probs),
              1e-12);

  // 2. Cartesian disjunction: (0 AND 1) OR (2 AND 3).
  std::vector<SegmentSet> cartesian = {{0, 2}, {0, 3}, {1, 2}, {1, 3}};
  auto b2 = seg_calc->ComputeConjunctiveClauseProbability(cartesian);
  ASSERT_TRUE(b2.ok()) << b2.status();
  EXPECT_NEAR(b2->Value(), ExactIndependentCnfProbability(cartesian, probs),
              1e-12);

  // 3. Common disjunction + Cartesian disjunction + separate component.
  std::vector<SegmentSet> mixed = {
      {0, 2, 4}, {0, 3, 4}, {1, 2, 4}, {1, 3, 4}, {5}};
  auto b3 = seg_calc->ComputeConjunctiveClauseProbability(mixed);
  ASSERT_TRUE(b3.ok()) << b3.status();
  EXPECT_NEAR(b3->Value(), ExactIndependentCnfProbability(mixed, probs), 1e-12);

  // 4. Non-Cartesian majority-like formula solved by Shannon split:
  //    (0 OR 1 OR 2) AND (0 OR 1 OR 3) AND (2 OR 3).
  std::vector<SegmentSet> shannon = {{0, 1, 2}, {0, 1, 3}, {2, 3}};
  auto b4 = seg_calc->ComputeConjunctiveClauseProbability(shannon);
  ASSERT_TRUE(b4.ok()) << b4.status();
  EXPECT_NEAR(b4->Value(), ExactIndependentCnfProbability(shannon, probs),
              1e-12);

  // 5. Redundant/subsumed clause simplification: 0 AND (0 OR 1) == 0.
  std::vector<SegmentSet> subsumed = {{0}, {0, 1}};
  auto b5 = seg_calc->ComputeConjunctiveClauseProbability(subsumed);
  ASSERT_TRUE(b5.ok()) << b5.status();
  EXPECT_NEAR(b5->Value(), 0.70, 1e-12);

  // 6. Empty clause returns InternalError.
  std::vector<SegmentSet> empty_clause = {{}, {0}};
  EXPECT_FALSE(
      seg_calc->ComputeConjunctiveClauseProbability(empty_clause).ok());
}

}  // namespace ift::freq
