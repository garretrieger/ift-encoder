#include "ift/freq/bigram_probability_calculator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/container/inlined_vector.h"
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

using absl::btree_set;
using absl::InlinedVector;
using absl::Span;
using absl::StatusOr;
using ift::common::CodepointSet;
using ift::common::SegmentSet;
using ift::encoder::Segment;
using ift::encoder::segment_index_t;
using ift::encoder::SegmentList;
using ift::encoder::SubsetDefinition;

namespace ift::freq {

class BigramSegmentProbabilityCalculator final
    : public SegmentProbabilityCalculator {
 public:
  BigramSegmentProbabilityCalculator(
      std::shared_ptr<const BigramProbabilityCalculator> calculator,
      SegmentProbabilityCache<
          BigramProbabilityCalculator::BigramSegmentCacheEntry>
          segment_cache)
      : calculator_(std::move(calculator)),
        segment_cache_(std::move(segment_cache)) {}

  ProbabilityBound ComputeProbability(
      segment_index_t segment_index) const override {
    return GetOrComputeSegmentEntry(segment_index).bound;
  }

  double ComputeMinMergedProbability(
      segment_index_t segment_index) const override {
    return GetOrComputeSegmentEntry(segment_index).monotone_min_bound;
  }

  ProbabilityBound ComputeMergedProbability(
      const SegmentSet& segment_indices) const override;

  ProbabilityBound ComputeConjunctiveProbability(
      const std::vector<ProbabilityBound>& bounds) const override {
    return calculator_->ComputeConjunctiveProbability(bounds);
  }

  StatusOr<ProbabilityBound> ComputeConjunctiveClauseProbability(
      Span<const SegmentSet> clauses) const override;

 private:
  static constexpr int kMaxShannonDepth = 4;
  static constexpr int kMaxShannonSplits = 16;
  static constexpr size_t kMaxDirectCrossPairs = 1024;

  using BigramSegmentCacheEntry =
      BigramProbabilityCalculator::BigramSegmentCacheEntry;

  const BigramSegmentCacheEntry& GetOrComputeSegmentEntry(
      segment_index_t segment_index) const {
    return segment_cache_.GetOrCompute(
        segment_index, [this](const Segment& segment) {
          return calculator_->ComputeSegmentEntry(segment.Definition());
        });
  }

  ProbabilityBound EvalClause(const SegmentSet& clause) const {
    if (clause.empty()) {
      return ProbabilityBound(1.0, 1.0);
    }
    if (clause.size() == 1) {
      return ComputeProbability(*clause.min());
    }
    return ComputeMergedProbability(clause);
  }

  // For disjoint segment sets `a` and `b`, computes:
  //   first  = max_{u in a, v in b} P(u AND v)  (valid lower bound on P(a AND b))
  //   second = sum_{u in a, v in b} P(u AND v)  (valid upper bound when neither
  //            set has feature tags; 1.0 if either set has feature tags)
  // Returns std::nullopt if the codepoint product exceeds kMaxDirectCrossPairs
  // or if codepoints overlap across segments.
  std::optional<std::pair<double, double>> DirectCrossPairBound(
      const SegmentSet& a, const SegmentSet& b) const;

  // Returns a sound upper bound on P(a AND b) combining:
  //   - min(upper(a), upper(b))
  //   - direct pairwise bigram union bound on (a \ b) x (b \ a)
  //   - inclusion-exclusion: upper(a) + upper(b) - lower(a OR b)
  // `upper_cutoff` allows skipping the union evaluation when inclusion-exclusion
  // cannot mathematically beat `min(current_upper, upper_cutoff)`.
  double PairUpperBound(
      const SegmentSet& a, const SegmentSet& b,
      std::optional<ProbabilityBound> b_a = std::nullopt,
      std::optional<ProbabilityBound> b_b = std::nullopt,
      std::optional<ProbabilityBound> b_union = std::nullopt,
      double upper_cutoff = 1.0) const;

  ProbabilityBound EvalLeafConjunction(Span<const SegmentSet> clauses) const;

  ProbabilityBound EvalCnfBound(Span<const SegmentSet> clauses, int depth,
                                int& budget,
                                bool needs_simplify = false) const;

  std::shared_ptr<const BigramProbabilityCalculator> calculator_;
  mutable SegmentProbabilityCache<BigramSegmentCacheEntry> segment_cache_;
};

BigramProbabilityCalculator::BigramProbabilityCalculator(
    UnicodeFrequencies frequencies, size_t max_cache_size)
    : frequencies_(std::move(frequencies)),
      cache_("bigram probability", max_cache_size) {}

static double DawsonSankoffBound(double unigram_total, double bigram_total) {
  if (unigram_total <= 0.0) {
    return 0.0;
  }
  // Guard against tiny negative floating-point drift when subtracting a
  // partial_total in leave-one-out subsets (which would make floor(2c/B) = -1
  // and k = 0).
  double c = std::max(0.0, bigram_total);
  double k = std::floor(2.0 * c / unigram_total) + 1.0;
  if (!std::isfinite(k)) {
    return 0.0;
  }
  return 2.0 * (unigram_total - c / k) / (k + 1.0);
}

static ProbabilityBound KouniasBound(
  double unigram_total,
  double max_partial_bigram_total,
  double max_single_bound,
  double max_pair_bound,
  double dawson_sankoff_bound
) {
  // The bounds calculations are based on Kounias (1968):
  // https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-39/issue-6/Bounds-for-the-Probability-of-a-Union-with-Applications/10.1214/aoms/1177698049.full

  // Eq. 3 says we can find a lower bound by computing max(sum(Pi) - sum(Pij))
  // for all possible subsets (J) of the individual events. That's prohibitively
  // expensive in general, so we evaluate |J| = 1, |J| = 2, and Dawson-Sankoff
  // bounds on |J| = n and (for n >= 4) |J| = n - 1.
  //
  // So a lower bound is given by the greater of:
  // - Largest individual codepoint probability (Eq. 3, |J| = 1): max_i P_i
  // - Best pair probability (Eq. 3, |J| = 2): max_{i<j}(P_i + P_j - P_{ij})
  // - Dawson-Sankoff bound (Eq. 8): 2*(B + C)/(2 + rho) - 2*C/(1 + rho),
  //   where B = sum(P_i), C = sum_{i<j}(P_{ij}), and rho = floor(2*C / B).
  //   With k = rho + 1 this simplifies to 2*(B - C/k)/(k + 1), avoiding
  //   cancellation and reducing identically to B - C when k = 1.
  //   Evaluated over the full set (|J| = n) and, for n >= 4, all leave-one-out
  //   subsets (|J| = n - 1 with B_{-k} = B - P_k and
  //   C_{-k} = C - sum_{i!=k} P_{k,i}).
  double lower = std::clamp(
      std::max({dawson_sankoff_bound, max_pair_bound, max_single_bound}),
      0.0, 1.0);

  // An upper bound is given by Eq. (4):
  // min(sum(P_i) - max_{k=1..n} [ sum_{i!=k}(P_{k,i}) ], 1)
  double upper = std::max(
      std::min(unigram_total - max_partial_bigram_total, 1.0),
      lower);
  return ProbabilityBound(lower, upper);
}

ProbabilityBound BigramProbabilityCalculator::ApplyFeatureTags(
    const btree_set<hb_tag_t>& feature_tags,
    ProbabilityBound codepoints_bound) const {
  if (feature_tags.empty()) {
    return codepoints_bound;
  }

  // Since we don't have conjunctive frequencies between codepoints/features
  // and features/features use a simple disjunctive bound for incorporating
  // layout feature probabilities.
  double feature_min = 0.0;
  double feature_sum = 0.0;
  for (hb_tag_t tag : feature_tags) {
    double p = frequencies_.ProbabilityForLayoutTag(tag);
    feature_min = std::max(feature_min, p);
    feature_sum += p;
  }
  double t_max = std::min(1.0, feature_sum);

  return ProbabilityBound(std::max(codepoints_bound.Min(), feature_min),
                          std::min(1.0, codepoints_bound.Max() + t_max));
}

BigramProbabilityCalculator::BigramSegmentCacheEntry
BigramProbabilityCalculator::ComputeSegmentEntry(
    const SubsetDefinition& definition) const {
  BigramSegmentCacheEntry entry;
  if (definition.Empty()) {
    entry.codepoints_bound = ProbabilityBound(1.0, 1.0);
    entry.bound = ProbabilityBound(1.0, 1.0);
    entry.monotone_min_bound = 1.0;
    entry.saturated = true;
    return entry;
  }

  entry.has_feature_tags = !definition.feature_tags.empty();

  unsigned n = definition.codepoints.size();
  entry.cps.reserve(n);
  entry.cp_ids.reserve(n);
  entry.unigram_probs.reserve(n);
  entry.partial_totals.resize(n, 0.0);

  for (unsigned cp : definition.codepoints) {
    UnicodeFrequencies::CodepointId cp_id = frequencies_.LookupCodepointId(cp);
    double P_cp = frequencies_.ProbabilityForId(cp_id);
    entry.cps.push_back(cp);
    entry.cp_ids.push_back(cp_id);
    entry.unigram_probs.push_back(P_cp);
    entry.unigram_total += P_cp;
    entry.max_single_bound = std::max(P_cp, entry.max_single_bound);
  }

  if (entry.max_single_bound >= 1.0) {
    entry.codepoints_bound = ProbabilityBound(1.0, 1.0);
    entry.saturated = true;
  } else if (n <= 1) {
    entry.codepoints_bound =
        ProbabilityBound(entry.max_single_bound, entry.max_single_bound);
  } else {
    for (unsigned i = 0; i < n; i++) {
      UnicodeFrequencies::CodepointId id_i = entry.cp_ids[i];
      double p_i = entry.unigram_probs[i];
      for (unsigned j = i + 1; j < n; j++) {
        double p_j = entry.unigram_probs[j];
        double Pij = frequencies_.ProbabilityForIds(
                                        id_i, entry.cp_ids[j], p_i, p_j);
        entry.bigram_total += Pij;
        entry.partial_totals[i] += Pij;
        entry.partial_totals[j] += Pij;

        entry.max_pair_bound = std::max(p_i + p_j - Pij, entry.max_pair_bound);
        if (entry.max_pair_bound >= 1.0) {
          entry.codepoints_bound = ProbabilityBound(1.0, 1.0);
          entry.saturated = true;
          break;
        }
      }
      if (entry.saturated) {
        break;
      }
    }

    if (!entry.saturated) {
      double max_partial_bigram_total = 0.0;
      double dawson_sankoff_bound =
          DawsonSankoffBound(entry.unigram_total, entry.bigram_total);
      for (unsigned i = 0; i < n; i++) {
        double partial_total = entry.partial_totals[i];
        max_partial_bigram_total =
            std::max(partial_total, max_partial_bigram_total);
        if (n >= 4) {
          dawson_sankoff_bound = std::max(
              dawson_sankoff_bound,
              DawsonSankoffBound(entry.unigram_total - entry.unigram_probs[i],
                                 entry.bigram_total - partial_total));
        }
      }
      entry.codepoints_bound = KouniasBound(
          entry.unigram_total, max_partial_bigram_total,
          entry.max_single_bound, entry.max_pair_bound, dawson_sankoff_bound);
    }
  }

  entry.bound = ApplyFeatureTags(definition.feature_tags, entry.codepoints_bound);
  if (entry.saturated) {
    entry.monotone_min_bound = 1.0;
  } else {
    entry.monotone_min_bound =
        ApplyFeatureTags(
            definition.feature_tags,
            ProbabilityBound(
                std::max(entry.max_single_bound, entry.max_pair_bound), 1.0))
            .Min();
  }
  return entry;
}

ProbabilityBound BigramProbabilityCalculator::ComputeProbability(
    const SubsetDefinition& definition) const {
  return ComputeSegmentEntry(definition).bound;
}

ProbabilityBound BigramSegmentProbabilityCalculator::ComputeMergedProbability(
    const SegmentSet& segment_indices) const {
  if (segment_indices.empty()) {
    return ProbabilityBound(1.0, 1.0);
  }
  if (segment_indices.size() == 1) {
    return ComputeProbability(*segment_indices.min());
  }

  // Note: the incremental cross-pair accumulation below assumes that segments
  // are pairwise disjoint (enforced in ClosureGlyphSegmenter::ValidateInput).
  // If segments do overlap (checked via all_codepoints.size() !=
  // num_partial_totals), we fall back to computing on the deduplicated union so
  // shared codepoints are not double-counted.

  // Like ComputeSegmentEntry() this also utilizes kounias bounds to compute
  // a probability bound. As a starting point we use the various totals
  // collected per segment in the segment_cache_. These are then augmented
  // with any missing inter segment codepoint pairs.

  // Ensure segment_cache_ does not reallocate while collecting entry pointers.
  segment_cache_.SyncSize();

  double unigram_total = 0.0;
  double bigram_total = 0.0;
  double max_single_bound = 0.0;
  double max_pair_bound = 0.0;
  CodepointSet all_codepoints;
  bool has_feature_tags = false;
  size_t num_partial_totals = 0;

  InlinedVector<const BigramSegmentCacheEntry*, 8> entries;
  entries.reserve(segment_indices.size());

  for (segment_index_t s : segment_indices) {
    const BigramSegmentCacheEntry& entry = GetOrComputeSegmentEntry(s);

    // Note: entry pointer is stable for this call because SyncSize() was called
    // upfront and SegmentList does not change during ComputeMergedProbability.
    entries.push_back(&entry);
    if (entry.saturated) {
      // Since this is a union the bound must be [1, 1]
      return ProbabilityBound(1.0, 1.0);
    }

    if (entry.has_feature_tags) {
      has_feature_tags = true;
    }

    for (uint32_t u : entry.cps) {
      all_codepoints.insert(u);
    }

    unigram_total += entry.unigram_total;
    bigram_total += entry.bigram_total;
    max_single_bound = std::max(max_single_bound, entry.max_single_bound);
    max_pair_bound = std::max(max_pair_bound, entry.max_pair_bound);
    num_partial_totals += entry.partial_totals.size();
  }

  btree_set<hb_tag_t> feature_tags;
  if (has_feature_tags) {
    for (segment_index_t s : segment_indices) {
      const auto& seg_tags =
          segment_cache_.Segments().at(s).Definition().feature_tags;
      feature_tags.insert(seg_tags.begin(), seg_tags.end());
    }
  }

  auto& cache_entry = calculator_->cache_[all_codepoints];
  if (cache_entry.has_value()) {
    return calculator_->ApplyFeatureTags(feature_tags, *cache_entry);
  }

  if (all_codepoints.size() != num_partial_totals) {
    // Segments share at least one codepoint; fall back to computing on the
    // deduplicated union so shared codepoints are not double-counted and
    // cache_[all_codepoints] is not poisoned.
    SubsetDefinition union_def;
    union_def.codepoints = all_codepoints;
    cache_entry = calculator_->ComputeSegmentEntry(union_def).codepoints_bound;
    return calculator_->ApplyFeatureTags(feature_tags, *cache_entry);
  }

  InlinedVector<double, 256> partial_totals;
  partial_totals.reserve(num_partial_totals);
  InlinedVector<size_t, 8> offsets;
  offsets.reserve(entries.size());

  for (const auto* entry : entries) {
    offsets.push_back(partial_totals.size());
    partial_totals.insert(partial_totals.end(), entry->partial_totals.begin(),
                          entry->partial_totals.end());
  }

  // All of the bigram sums within each segment are already captured in the
  // cached segment entries; we only need to accumulate the cross-segment pairs for:
  // - partial totals
  // - max pair bound
  // - bigram totals
  size_t num_segments = entries.size();
  for (size_t a = 0; a < num_segments; a++) {
    size_t n_a = entries[a]->cps.size();
    if (n_a == 0) {
      continue;
    }
    for (size_t b = a + 1; b < num_segments; b++) {
      size_t n_b = entries[b]->cps.size();
      if (n_b == 0) {
        continue;
      }

      // Iterate the smaller segment on the outer loop so the inner loop has a
      // larger trip count and accumulates outer partial totals in a register.
      size_t outer_idx = (n_a <= n_b) ? a : b;
      size_t inner_idx = (n_a <= n_b) ? b : a;
      const BigramSegmentCacheEntry& outer = *entries[outer_idx];
      const BigramSegmentCacheEntry& inner = *entries[inner_idx];
      double* partials_outer = partial_totals.data() + offsets[outer_idx];
      double* partials_inner = partial_totals.data() + offsets[inner_idx];
      size_t n_outer = outer.cps.size();
      size_t n_inner = inner.cps.size();

      for (size_t i = 0; i < n_outer; i++) {
        UnicodeFrequencies::CodepointId id_i = outer.cp_ids[i];
        double p_i = outer.unigram_probs[i];
        double partial_i_delta = 0.0;
        for (size_t j = 0; j < n_inner; j++) {
          double p_j = inner.unigram_probs[j];
          double Pij = calculator_->frequencies_.ProbabilityForIds(
              id_i, inner.cp_ids[j], p_i, p_j);
          bigram_total += Pij;
          partial_i_delta += Pij;
          partials_inner[j] += Pij;

          max_pair_bound = std::max(p_i + p_j - Pij, max_pair_bound);
          if (max_pair_bound >= 1.0) {
            cache_entry = ProbabilityBound(1.0, 1.0);
            return *cache_entry;
          }
        }
        partials_outer[i] += partial_i_delta;
      }
    }
  }

  double max_partial_bigram_total = 0.0;
  double dawson_sankoff_bound =
      DawsonSankoffBound(unigram_total, bigram_total);
  if (num_partial_totals >= 4) {
    size_t idx = 0;
    for (const auto* entry : entries) {
      for (double p_k : entry->unigram_probs) {
        double partial_total = partial_totals[idx++];
        max_partial_bigram_total =
            std::max(partial_total, max_partial_bigram_total);
        dawson_sankoff_bound = std::max(
            dawson_sankoff_bound,
            DawsonSankoffBound(unigram_total - p_k,
                               bigram_total - partial_total));
      }
    }
  } else {
    for (double partial_total : partial_totals) {
      max_partial_bigram_total =
          std::max(partial_total, max_partial_bigram_total);
    }
  }

  cache_entry = KouniasBound(unigram_total, max_partial_bigram_total,
                             max_single_bound, max_pair_bound,
                             dawson_sankoff_bound);

  return calculator_->ApplyFeatureTags(feature_tags, *cache_entry);
}

std::optional<std::pair<double, double>>
BigramSegmentProbabilityCalculator::DirectCrossPairBound(
    const SegmentSet& a, const SegmentSet& b) const {
  if (a.empty() || b.empty()) {
    return std::nullopt;
  }

  segment_cache_.SyncSize();
  InlinedVector<const BigramSegmentCacheEntry*, 8> entries_a;
  InlinedVector<const BigramSegmentCacheEntry*, 8> entries_b;
  entries_a.reserve(a.size());
  entries_b.reserve(b.size());

  size_t n_a = 0;
  size_t n_b = 0;
  bool has_feature_tags = false;
  CodepointSet cps_a;
  CodepointSet cps_b;

  for (segment_index_t s : a) {
    const BigramSegmentCacheEntry& entry = GetOrComputeSegmentEntry(s);
    if (entry.saturated) {
      return std::nullopt;
    }
    entries_a.push_back(&entry);
    n_a += entry.cps.size();
    if (entry.has_feature_tags) {
      has_feature_tags = true;
    }
    if (n_a > kMaxDirectCrossPairs) {
      return std::nullopt;
    }
  }
  for (segment_index_t s : b) {
    const BigramSegmentCacheEntry& entry = GetOrComputeSegmentEntry(s);
    if (entry.saturated) {
      return std::nullopt;
    }
    entries_b.push_back(&entry);
    n_b += entry.cps.size();
    if (entry.has_feature_tags) {
      has_feature_tags = true;
    }
    if (n_a > 0 && n_b > kMaxDirectCrossPairs / n_a) {
      return std::nullopt;
    }
  }

  if (n_a == 0 || n_b == 0) {
    if (has_feature_tags) {
      return std::nullopt;
    }
    return std::make_pair(0.0, 0.0);
  }

  for (const auto* entry : entries_a) {
    for (uint32_t cp : entry->cps) {
      cps_a.insert(cp);
    }
  }
  if (cps_a.size() != n_a) {
    return std::nullopt;
  }
  for (const auto* entry : entries_b) {
    for (uint32_t cp : entry->cps) {
      cps_b.insert(cp);
    }
  }
  if (cps_b.size() != n_b || cps_a.intersects(cps_b)) {
    return std::nullopt;
  }

  double max_pair_prob = 0.0;
  double sum_pair_prob = 0.0;
  const UnicodeFrequencies& freqs = calculator_->frequencies_;
  for (const auto* ea : entries_a) {
    for (size_t i = 0; i < ea->cp_ids.size(); ++i) {
      auto id_a = ea->cp_ids[i];
      double p_a = ea->unigram_probs[i];
      for (const auto* eb : entries_b) {
        for (size_t j = 0; j < eb->cp_ids.size(); ++j) {
          double p_ij =
              freqs.ProbabilityForIds(id_a, eb->cp_ids[j], p_a, eb->unigram_probs[j]);
          sum_pair_prob += p_ij;
          if (p_ij > max_pair_prob) {
            max_pair_prob = p_ij;
          }
        }
      }
    }
  }

  return std::make_pair(max_pair_prob,
                        has_feature_tags ? 1.0 : sum_pair_prob);
}

double BigramSegmentProbabilityCalculator::PairUpperBound(
    const SegmentSet& a, const SegmentSet& b,
    std::optional<ProbabilityBound> b_a, std::optional<ProbabilityBound> b_b,
    std::optional<ProbabilityBound> b_union, double upper_cutoff) const {
  ProbabilityBound ba = b_a.has_value() ? *b_a : EvalClause(a);
  ProbabilityBound bb = b_b.has_value() ? *b_b : EvalClause(b);
  double upper = std::min(ba.Max(), bb.Max());
  if (upper <= 0.0) {
    return 0.0;
  }

  // Direct cross-pair bigram union bound:
  //   a AND b = (a n b) OR ((a \ b) AND (b \ a))
  //   P(a AND b) <= upper(a n b) + sum_{u in a\b, v in b\a} P(u AND v).
  if (!a.intersects(b)) {
    if (auto cross = DirectCrossPairBound(a, b); cross.has_value()) {
      upper = std::min(upper, cross->second);
    }
  } else {
    SegmentSet common = a;
    common.intersect(b);
    SegmentSet a_rem = a;
    a_rem.subtract(common);
    SegmentSet b_rem = b;
    b_rem.subtract(common);
    if (!a_rem.empty() && !b_rem.empty()) {
      if (auto cross = DirectCrossPairBound(a_rem, b_rem); cross.has_value()) {
        double common_max = EvalClause(common).Max();
        upper = std::min(upper, common_max + cross->second);
      }
    }
  }

  // Inclusion-exclusion: P(a AND b) = P(a) + P(b) - P(a OR b).
  // Since lower(a OR b) <= 1.0, this can only beat target = min(upper,
  // upper_cutoff) when ba.Max() + bb.Max() - 1.0 < target (in particular, it
  // can never improve when either ba.Max() >= 1.0 or bb.Max() >= 1.0).
  double target = std::min(upper, upper_cutoff);
  if (ba.Max() + bb.Max() - 1.0 < target) {
    ProbabilityBound bu;
    if (b_union.has_value()) {
      bu = *b_union;
    } else {
      SegmentSet u = a;
      u.union_set(b);
      bu = EvalClause(u);
    }
    upper = std::min(upper, ba.Max() + bb.Max() - bu.Min());
  }
  return std::clamp(upper, 0.0, 1.0);
}

ProbabilityBound BigramSegmentProbabilityCalculator::EvalLeafConjunction(
    Span<const SegmentSet> clauses) const {
  size_t m = clauses.size();
  if (m == 0) {
    return ProbabilityBound(1.0, 1.0);
  }
  if (m == 1) {
    return EvalClause(clauses[0]);
  }

  InlinedVector<ProbabilityBound, 16> bounds;
  bounds.reserve(m);
  double sum_min = 0.0;
  double upper = 1.0;
  for (const SegmentSet& c : clauses) {
    ProbabilityBound b = EvalClause(c);
    bounds.push_back(b);
    sum_min += b.Min();
    if (b.Max() < upper) {
      upper = b.Max();
    }
  }
  if (upper <= 0.0) {
    return ProbabilityBound(0.0, 0.0);
  }

  double lower = sum_min - static_cast<double>(m - 1);

  // Union-complement Frechet lower bound:
  //   P(AND_i C_i) >= sum_i P(C_i) - (m - 1) * P(OR_i C_i).
  SegmentSet all_union = clauses[0];
  for (size_t i = 1; i < m; ++i) {
    all_union.union_set(clauses[i]);
  }
  ProbabilityBound b_union = EvalClause(all_union);
  lower = std::max(lower, sum_min - static_cast<double>(m - 1) * b_union.Max());

  if (m == 2) {
    upper = std::min(upper, PairUpperBound(clauses[0], clauses[1], bounds[0],
                                           bounds[1], b_union));
    SegmentSet common = clauses[0];
    common.intersect(clauses[1]);
    SegmentSet a_rem = clauses[0];
    a_rem.subtract(common);
    SegmentSet b_rem = clauses[1];
    b_rem.subtract(common);
    if (!common.empty()) {
      lower = std::max(lower, EvalClause(common).Min());
    }
    if (!a_rem.empty() && !b_rem.empty()) {
      if (auto cross = DirectCrossPairBound(a_rem, b_rem); cross.has_value()) {
        lower = std::max(lower, cross->first);
      }
    }
  } else {
    // Tighten upper bound via pairwise P(C_i AND C_j) bounds. For large m,
    // check pairs among the 6 clauses with smallest upper bounds.
    InlinedVector<size_t, 16> pair_indices(m);
    for (size_t i = 0; i < m; ++i) {
      pair_indices[i] = i;
    }
    if (m > 12) {
      std::partial_sort(pair_indices.begin(), pair_indices.begin() + 6,
                        pair_indices.end(), [&](size_t a, size_t b) {
                          return bounds[a].Max() < bounds[b].Max();
                        });
      pair_indices.resize(6);
    }
    for (size_t a = 0; a < pair_indices.size() && upper > 0.0; ++a) {
      size_t i = pair_indices[a];
      for (size_t b = a + 1; b < pair_indices.size() && upper > 0.0; ++b) {
        size_t j = pair_indices[b];
        upper = std::min(
            upper, PairUpperBound(clauses[i], clauses[j], bounds[i], bounds[j],
                                  std::nullopt, upper));
      }
    }
  }

  upper = std::clamp(upper, 0.0, 1.0);
  lower = std::clamp(lower, 0.0, upper);
  return ProbabilityBound(lower, upper);
}

ProbabilityBound BigramSegmentProbabilityCalculator::EvalCnfBound(
    Span<const SegmentSet> clauses, int depth, int& budget,
    bool needs_simplify) const {
  if (clauses.empty()) {
    return ProbabilityBound(1.0, 1.0);
  }
  if (clauses.size() == 1) {
    return EvalClause(clauses[0]);
  }

  // 1. Factor out common disjunction D: AND_i (D OR E_i) == D OR (AND_i E_i).
  //    Done before simplification because removing superset clauses does not
  //    change the intersection of all clauses, and saturating D avoids O(m^2)
  //    simplification altogether.
  SegmentSet common = ExtractCommonDisjunction(clauses);
  if (!common.empty()) {
    for (const SegmentSet& c : clauses) {
      if (c.size() == common.size()) {
        return EvalClause(common);
      }
    }

    ProbabilityBound b_d = EvalClause(common);
    if (b_d.Min() >= 1.0) {
      return ProbabilityBound(1.0, 1.0);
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
    ProbabilityBound b_f = EvalCnfBound(rem, depth, budget);

    double lower = std::max(b_d.Min(), b_f.Min());
    double upper = std::min(1.0, b_d.Max() + b_f.Max());

    // Since D AND F <= D AND E_i for every i:
    //   P(D OR F) = P(D) + P(F) - P(D AND F) >= P(D) + P(F) - upper(D AND E_i).
    if (b_d.Min() > 0.0 && b_f.Min() > 0.0 && lower < upper) {
      InlinedVector<size_t, 8> order(rem.size());
      for (size_t i = 0; i < rem.size(); ++i) {
        order[i] = i;
      }
      size_t limit = std::min<size_t>(rem.size(), 4);
      if (rem.size() > limit) {
        std::partial_sort(order.begin(), order.begin() + limit, order.end(),
                          [&](size_t a, size_t b) {
                            return rem[a].size() < rem[b].size();
                          });
      }
      for (size_t k = 0; k < limit && lower < upper; ++k) {
        double cutoff = b_d.Min() + b_f.Min() - lower;
        if (cutoff <= 0.0) {
          break;
        }
        double p_de_upper = PairUpperBound(common, rem[order[k]], b_d,
                                           std::nullopt, std::nullopt, cutoff);
        lower = std::max(lower, b_d.Min() + b_f.Min() - p_de_upper);
      }
    }

    // Also clamp upper against original clauses C_i = D OR E_i when D is not
    // already saturated (captures positive correlation between D and E_i).
    if (b_d.Max() < 1.0 && upper > lower) {
      if (clauses.size() <= 4) {
        for (const SegmentSet& c : clauses) {
          upper = std::min(upper, EvalClause(c).Max());
        }
      } else {
        size_t min_idx = 0;
        for (size_t i = 1; i < clauses.size(); ++i) {
          if (clauses[i].size() < clauses[min_idx].size()) {
            min_idx = i;
          }
        }
        upper = std::min(upper, EvalClause(clauses[min_idx]).Max());
      }
    }

    upper = std::clamp(upper, 0.0, 1.0);
    lower = std::clamp(lower, 0.0, upper);
    return ProbabilityBound(lower, upper);
  }

  std::vector<SegmentSet> simplified_storage;
  if (needs_simplify) {
    simplified_storage.assign(clauses.begin(), clauses.end());
    SimplifyCnfClauses(simplified_storage);
    clauses = simplified_storage;
    if (clauses.size() == 1) {
      return EvalClause(clauses[0]);
    }
  }

  // 2. Split into conjunctive connected components on disjoint segment sets.
  std::vector<std::vector<SegmentSet>> comps =
      SplitConjunctiveComponents(clauses);
  if (comps.size() > 1) {
    bool all_singletons = true;
    for (const auto& comp : comps) {
      if (comp.size() > 1) {
        all_singletons = false;
        break;
      }
    }
    if (all_singletons) {
      return EvalLeafConjunction(clauses);
    }

    size_t k = comps.size();
    InlinedVector<ProbabilityBound, 8> comp_bounds;
    InlinedVector<const SegmentSet*, 8> comp_superset_clauses;
    comp_bounds.reserve(k);
    comp_superset_clauses.reserve(k);
    double sum_min = 0.0;
    double upper = 1.0;
    for (const auto& comp : comps) {
      ProbabilityBound b = (comp.size() == 1)
                               ? EvalClause(comp[0])
                               : EvalCnfBound(comp, depth, budget);
      comp_bounds.push_back(b);
      sum_min += b.Min();
      upper = std::min(upper, b.Max());
      // Any individual clause C in `comp` is a superset event of `comp`
      // (since `comp` is a conjunction of its clauses). Pick the smallest one.
      const SegmentSet* smallest = &comp[0];
      for (size_t i = 1; i < comp.size(); ++i) {
        if (comp[i].size() < smallest->size()) {
          smallest = &comp[i];
        }
      }
      comp_superset_clauses.push_back(smallest);
    }
    if (upper <= 0.0) {
      return ProbabilityBound(0.0, 0.0);
    }

    double lower = sum_min - static_cast<double>(k - 1);
    // Union-complement Frechet bound:
    //   P(AND_r Phi_r) >= sum_r P(Phi_r) - (k - 1) * P(OR_r Phi_r)
    //   and OR_r Phi_r <= OR_r C_r.
    SegmentSet superset_union = *comp_superset_clauses[0];
    for (size_t r = 1; r < k; ++r) {
      superset_union.union_set(*comp_superset_clauses[r]);
    }
    ProbabilityBound b_union = EvalClause(superset_union);
    lower = std::max(lower, sum_min - static_cast<double>(k - 1) * b_union.Max());

    if (k <= 8) {
      for (size_t r = 0; r < k && upper > 0.0; ++r) {
        for (size_t s = r + 1; s < k && upper > 0.0; ++s) {
          // Since Phi_r <= C_r and Phi_s <= C_s, Phi_r AND Phi_s <= C_r AND C_s.
          std::optional<ProbabilityBound> br =
              (comps[r].size() == 1) ? std::make_optional(comp_bounds[r])
                                     : std::nullopt;
          std::optional<ProbabilityBound> bs =
              (comps[s].size() == 1) ? std::make_optional(comp_bounds[s])
                                     : std::nullopt;
          std::optional<ProbabilityBound> bu =
              (k == 2) ? std::make_optional(b_union) : std::nullopt;
          upper = std::min(
              upper, PairUpperBound(*comp_superset_clauses[r],
                                    *comp_superset_clauses[s], br, bs, bu,
                                    upper));
        }
      }
    }
    upper = std::clamp(upper, 0.0, 1.0);
    lower = std::clamp(lower, 0.0, upper);
    return ProbabilityBound(lower, upper);
  }

  // 3. Exact Cartesian disjunctive factoring: Phi == F_0 OR ... OR F_{r-1}.
  if (auto factors = TryFactorCartesianDisjunction(clauses);
      factors.has_value()) {
    size_t num_factors = factors->size();
    InlinedVector<ProbabilityBound, 8> f_bounds;
    InlinedVector<const SegmentSet*, 8> f_superset_clauses;
    f_bounds.reserve(num_factors);
    f_superset_clauses.reserve(num_factors);
    double lower = 0.0;
    double sum_max = 0.0;
    for (const auto& factor : *factors) {
      ProbabilityBound b = EvalCnfBound(factor, depth, budget);
      f_bounds.push_back(b);
      lower = std::max(lower, b.Min());
      sum_max += b.Max();
      const SegmentSet* smallest = &factor[0];
      for (size_t i = 1; i < factor.size(); ++i) {
        if (factor[i].size() < smallest->size()) {
          smallest = &factor[i];
        }
      }
      f_superset_clauses.push_back(smallest);
    }
    double upper = std::min(1.0, sum_max);

    // Since F_r <= C_r and F_s <= C_s:
    //   P(F_r OR F_s) >= P(F_r) + P(F_s) - upper(C_r AND C_s).
    if (num_factors <= 6 && lower < upper) {
      for (size_t r = 0; r < num_factors && lower < upper; ++r) {
        if (f_bounds[r].Min() <= 0.0) continue;
        for (size_t s = r + 1; s < num_factors && lower < upper; ++s) {
          if (f_bounds[s].Min() <= 0.0) continue;
          std::optional<ProbabilityBound> br =
              ((*factors)[r].size() == 1) ? std::make_optional(f_bounds[r])
                                          : std::nullopt;
          std::optional<ProbabilityBound> bs =
              ((*factors)[s].size() == 1) ? std::make_optional(f_bounds[s])
                                          : std::nullopt;
          double cutoff = f_bounds[r].Min() + f_bounds[s].Min() - lower;
          if (cutoff <= 0.0) continue;
          double p_rs_upper = PairUpperBound(*f_superset_clauses[r],
                                             *f_superset_clauses[s], br, bs,
                                             std::nullopt, cutoff);
          lower = std::max(lower,
                           f_bounds[r].Min() + f_bounds[s].Min() - p_rs_upper);
        }
      }
    }

    // Clamp upper against original clauses C_i (captures positive correlation
    // across factors).
    if (upper > lower) {
      if (clauses.size() <= 4) {
        for (const SegmentSet& c : clauses) {
          upper = std::min(upper, EvalClause(c).Max());
        }
      } else {
        size_t min_idx = 0;
        for (size_t i = 1; i < clauses.size(); ++i) {
          if (clauses[i].size() < clauses[min_idx].size()) {
            min_idx = i;
          }
        }
        upper = std::min(upper, EvalClause(clauses[min_idx]).Max());
      }
    }
    upper = std::clamp(upper, 0.0, 1.0);
    lower = std::clamp(lower, 0.0, upper);
    return ProbabilityBound(lower, upper);
  }

  // 4. Exact monotone Shannon split on a shared twin-group W:
  //    Phi == (W AND when_true) OR when_false.
  if (depth < kMaxShannonDepth && budget > 0) {
    if (auto split = TryShannonSplit(clauses); split.has_value()) {
      --budget;
      std::vector<SegmentSet> branch1;
      branch1.reserve(1 + split->when_true.size());
      branch1.push_back(split->split_group);
      branch1.insert(branch1.end(), split->when_true.begin(),
                     split->when_true.end());

      ProbabilityBound b1 = EvalCnfBound(branch1, depth + 1, budget);
      ProbabilityBound b0 = EvalCnfBound(split->when_false, depth + 1, budget);
      double lower = std::max(b1.Min(), b0.Min());
      double upper = std::min(1.0, b1.Max() + b0.Max());

      // Since (W AND when_true) <= W and when_false <= C_false:
      //   P(Phi) >= P(branch1) + P(when_false) - upper(W AND C_false).
      if (b1.Min() > 0.0 && b0.Min() > 0.0 && lower < upper &&
          !split->when_false.empty()) {
        const SegmentSet* smallest_false = &split->when_false[0];
        for (size_t i = 1; i < split->when_false.size(); ++i) {
          if (split->when_false[i].size() < smallest_false->size()) {
            smallest_false = &split->when_false[i];
          }
        }
        double cutoff = b1.Min() + b0.Min() - lower;
        if (cutoff > 0.0) {
          double overlap_upper = PairUpperBound(
              split->split_group, *smallest_false, std::nullopt, std::nullopt,
              std::nullopt, cutoff);
          lower = std::max(lower, b1.Min() + b0.Min() - overlap_upper);
        }
      }

      if (upper > lower) {
        if (clauses.size() <= 4) {
          for (const SegmentSet& c : clauses) {
            upper = std::min(upper, EvalClause(c).Max());
          }
        } else {
          size_t min_idx = 0;
          for (size_t i = 1; i < clauses.size(); ++i) {
            if (clauses[i].size() < clauses[min_idx].size()) {
              min_idx = i;
            }
          }
          upper = std::min(upper, EvalClause(clauses[min_idx]).Max());
        }
      }
      upper = std::clamp(upper, 0.0, 1.0);
      lower = std::clamp(lower, 0.0, upper);
      return ProbabilityBound(lower, upper);
    }
  }

  return EvalLeafConjunction(clauses);
}

StatusOr<ProbabilityBound>
BigramSegmentProbabilityCalculator::ComputeConjunctiveClauseProbability(
    Span<const SegmentSet> clauses) const {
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
  return EvalCnfBound(clauses, /*depth=*/0, budget, /*needs_simplify=*/true);
}

ProbabilityBound BigramProbabilityCalculator::ComputeConjunctiveProbability(
    const std::vector<ProbabilityBound>& bounds) const {
  // Here we don't have access to pair probabilities between the segments so we
  // use a bound that relies only on the individual probabilities:
  //
  // sum(P(Si)) - (n - 1) <= P(intersection) <= min(P(Si))
  //
  // For the segments we actually have probability bounds, so use the segment
  // min for the lower bound calc and the segment max for the upper bound calc.
  double sum = 0.0;
  double min_of_maxes = 1.0;
  for (const auto& bound : bounds) {
    sum += bound.Min();
    if (bound.Max() < min_of_maxes) {
      min_of_maxes = bound.Max();
    }
  }
  double min_prob =
      std::clamp(sum - (double)bounds.size() + 1.0, 0.0, min_of_maxes);
  return ProbabilityBound(min_prob, min_of_maxes);
}

StatusOr<std::unique_ptr<SegmentProbabilityCalculator>>
BigramProbabilityCalculator::BindToSegmentsImpl(
    std::shared_ptr<const ProbabilityCalculator> self,
    std::shared_ptr<const SegmentList> segments) const {
  auto cache = TRY(SegmentProbabilityCache<BigramSegmentCacheEntry>::Create(
      std::move(segments)));
  return std::make_unique<BigramSegmentProbabilityCalculator>(
      std::static_pointer_cast<const BigramProbabilityCalculator>(
          std::move(self)),
      std::move(cache));
}

}  // namespace ift::freq
