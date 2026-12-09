#include "ift/freq/unigram_probability_calculator.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "hb.h"
#include "ift/common/int_set.h"
#include "ift/common/try.h"
#include "ift/encoder/segment.h"
#include "ift/encoder/segment_list.h"
#include "ift/encoder/subset_definition.h"
#include "ift/encoder/types.h"
#include "ift/freq/cnf_decomposition.h"
#include "ift/freq/probability_bound.h"
#include "ift/freq/probability_calculator.h"
#include "ift/freq/segment_probability_cache.h"

using absl::Span;
using absl::StatusOr;
using ift::common::SegmentSet;
using ift::encoder::Segment;
using ift::encoder::segment_index_t;
using ift::encoder::SegmentList;
using ift::encoder::SubsetDefinition;

namespace ift::freq {

namespace {

class UnigramSegmentProbabilityCalculator final
    : public SegmentProbabilityCalculator {
 public:
  UnigramSegmentProbabilityCalculator(
      std::shared_ptr<const UnigramProbabilityCalculator> calculator,
      SegmentProbabilityCache<ProbabilityBound> segment_cache)
      : calculator_(std::move(calculator)),
        segment_cache_(std::move(segment_cache)) {}

  ProbabilityBound ComputeProbability(
      segment_index_t segment_index) const override {
    return segment_cache_.GetOrCompute(
        segment_index, [this](const Segment& segment) {
          return calculator_->ComputeProbability(segment.Definition());
        });
  }

  ProbabilityBound ComputeMergedProbability(
      const SegmentSet& segment_indices) const override {
    // Note: this assumes that all segments are disjoint. Which we enforce for
    // the inputs to cost based merging.
    double probability_of_none = 1.0;
    for (segment_index_t s : segment_indices) {
      probability_of_none *= (1.0 - ComputeProbability(s).Min());
    }
    double p = 1.0 - probability_of_none;
    return {p, p};
  }

  ProbabilityBound ComputeConjunctiveProbability(
      const std::vector<ProbabilityBound>& bounds) const override {
    return calculator_->ComputeConjunctiveProbability(bounds);
  }

  StatusOr<ProbabilityBound> ComputeConjunctiveClauseProbability(
      Span<const SegmentSet> clauses) const override {
    if (clauses.empty()) {
      return ProbabilityBound(1.0, 1.0);
    }
    for (const SegmentSet& c : clauses) {
      if (c.empty()) {
        return absl::InternalError("Unexpected empty disjunctive group.");
      }
    }
    if (clauses.size() == 1) {
      return EvalClause(clauses[0]);
    }
    int budget = kMaxShannonSplits;
    double p = EvalCnfExact(clauses, /*depth=*/0, budget,
                            /*needs_simplify=*/true);
    return ProbabilityBound(p, p);
  }

 private:
  static constexpr int kMaxShannonDepth = 4;
  static constexpr int kMaxShannonSplits = 16;

  ProbabilityBound EvalClause(const SegmentSet& clause) const {
    if (clause.empty()) {
      return ProbabilityBound(1.0, 1.0);
    }
    if (clause.size() == 1) {
      return ComputeProbability(*clause.min());
    }
    return ComputeMergedProbability(clause);
  }

  double EvalCnfExact(Span<const SegmentSet> clauses, int depth, int& budget,
                      bool needs_simplify = false) const {
    if (clauses.empty()) {
      return 1.0;
    }
    if (clauses.size() == 1) {
      return EvalClause(clauses[0]).Value();
    }

    // 1. Factor out common disjunction D: AND_i (D OR E_i) == D OR (AND_i E_i).
    //    Done before simplification because removing superset clauses does not
    //    change the intersection of all clauses, and saturating D avoids
    //    O(m^2) simplification altogether.
    SegmentSet common = ExtractCommonDisjunction(clauses);
    if (!common.empty()) {
      for (const SegmentSet& c : clauses) {
        if (c.size() == common.size()) {
          return EvalClause(common).Value();
        }
      }
      double p_d = EvalClause(common).Value();
      if (p_d >= 1.0) {
        return 1.0;
      }
      std::vector<SegmentSet> rem;
      rem.reserve(clauses.size());
      for (const SegmentSet& c : clauses) {
        SegmentSet diff = c;
        diff.subtract(common);
        rem.push_back(std::move(diff));
      }
      if (needs_simplify) {
        SimplifyCnfClauses(rem);
      }
      double p_f = EvalCnfExact(rem, depth, budget);
      return 1.0 - (1.0 - p_d) * (1.0 - p_f);
    }

    std::vector<SegmentSet> simplified_storage;
    if (needs_simplify) {
      simplified_storage.assign(clauses.begin(), clauses.end());
      SimplifyCnfClauses(simplified_storage);
      clauses = simplified_storage;
      if (clauses.size() == 1) {
        return EvalClause(clauses[0]).Value();
      }
    }

    // 2. Split into independent conjunctive components on disjoint segments.
    std::vector<std::vector<SegmentSet>> comps =
        SplitConjunctiveComponents(clauses);
    if (comps.size() > 1) {
      double prod = 1.0;
      for (const auto& comp : comps) {
        prod *= (comp.size() == 1) ? EvalClause(comp[0]).Value()
                                   : EvalCnfExact(comp, depth, budget);
      }
      return prod;
    }

    // 3. Exact Cartesian disjunctive factoring: F_0 OR ... OR F_{k-1}.
    if (auto factors = TryFactorCartesianDisjunction(clauses);
        factors.has_value()) {
      double prob_none = 1.0;
      for (const auto& factor : *factors) {
        prob_none *= (1.0 - EvalCnfExact(factor, depth, budget));
      }
      return 1.0 - prob_none;
    }

    // 4. Exact monotone Shannon split on a shared twin-group W:
    //    P(Phi) = P(W) * P(Phi|W=1) + (1 - P(W)) * P(Phi|W=0).
    if (depth < kMaxShannonDepth && budget > 0) {
      if (auto split = TryShannonSplit(clauses); split.has_value()) {
        --budget;
        double p_w = EvalClause(split->split_group).Value();
        double p_true = EvalCnfExact(split->when_true, depth + 1, budget);
        double p_false = EvalCnfExact(split->when_false, depth + 1, budget);
        return p_w * p_true + (1.0 - p_w) * p_false;
      }
    }

    // Fallback when split budget is exhausted.
    double prod = 1.0;
    for (const SegmentSet& c : clauses) {
      prod *= EvalClause(c).Value();
    }
    return prod;
  }

  std::shared_ptr<const UnigramProbabilityCalculator> calculator_;
  mutable SegmentProbabilityCache<ProbabilityBound> segment_cache_;
};

}  // namespace

UnigramProbabilityCalculator::UnigramProbabilityCalculator(
    UnicodeFrequencies frequencies, size_t max_cache_size)
    : frequencies_(std::move(frequencies)),
      cache_("unigram probability", max_cache_size) {}

ProbabilityBound UnigramProbabilityCalculator::ComputeProbability(
    const SubsetDefinition& definition) const {
  std::optional<double>& cached_bound = cache_[definition.codepoints];
  if (cached_bound.has_value()) {
    double value = *cached_bound;
    return ProbabilityBound(value, value);
  }

  double probability_of_none = 1.0;
  for (uint32_t cp : definition.codepoints) {
    probability_of_none *= (1.0 - frequencies_.ProbabilityFor(cp));
  }

  for (hb_tag_t tag : definition.feature_tags) {
    probability_of_none *= (1.0 - frequencies_.ProbabilityForLayoutTag(tag));
  }

  double probability = 1.0 - probability_of_none;
  cached_bound = probability;
  return {probability, probability};
}

ProbabilityBound UnigramProbabilityCalculator::ComputeConjunctiveProbability(
    const std::vector<ProbabilityBound>& bounds) const {
  double probability = 1.0;
  for (const auto& bound : bounds) {
    probability *= bound.Value();
  }
  return {probability, probability};
}

StatusOr<std::unique_ptr<SegmentProbabilityCalculator>>
UnigramProbabilityCalculator::BindToSegmentsImpl(
    std::shared_ptr<const ProbabilityCalculator> self,
    std::shared_ptr<const SegmentList> segments) const {
  auto cache = TRY(
      SegmentProbabilityCache<ProbabilityBound>::Create(std::move(segments)));
  return std::make_unique<UnigramSegmentProbabilityCalculator>(
      std::static_pointer_cast<const UnigramProbabilityCalculator>(
          std::move(self)),
      std::move(cache));
}

}  // namespace ift::freq
