#ifndef IFT_FREQ_CNF_DECOMPOSITION_H_
#define IFT_FREQ_CNF_DECOMPOSITION_H_

#include <optional>
#include <vector>

#include "absl/types/span.h"
#include "ift/common/int_set.h"

namespace ift::freq {

// Removes duplicate and superset clauses so the resulting CNF is minimal and
// deterministically sorted.
void SimplifyCnfClauses(std::vector<ift::common::SegmentSet>& clauses);

// Returns the intersection of all clauses (segments present in every clause),
// or an empty set if `clauses` is empty.
ift::common::SegmentSet ExtractCommonDisjunction(
    absl::Span<const ift::common::SegmentSet> clauses);

// Partitions `clauses` into connected components where two clauses belong to
// the same component iff they share (directly or transitively) at least one
// segment.
std::vector<std::vector<ift::common::SegmentSet>> SplitConjunctiveComponents(
    absl::Span<const ift::common::SegmentSet> clauses);

// Attempts an exact Cartesian disjunctive factorization of a minimal CNF
// `clauses` with empty common intersection:
//   clauses == F_0 OR F_1 OR ... OR F_{k-1}  (k >= 2)
// where each factor F_r is a non-empty minimal CNF on a disjoint subset of
// segments. Returns std::nullopt if no exact Cartesian factorization exists.
std::optional<std::vector<std::vector<ift::common::SegmentSet>>>
TryFactorCartesianDisjunction(
    absl::Span<const ift::common::SegmentSet> clauses);

struct ShannonSplitResult {
  ift::common::SegmentSet split_group;
  // Simplified clauses not satisfied by split_group.
  std::vector<ift::common::SegmentSet> when_true;
  // Simplified clauses after removing split_group.
  std::vector<ift::common::SegmentSet> when_false;
};

// Picks a non-empty twin-group W of segments with identical clause-incidence
// masks covering the maximum number of clauses in [2, clauses.size() - 1], and
// returns exact monotone Shannon cofactors:
//   clauses == (W AND when_true) OR when_false
//           == (W AND when_true) OR (~W AND when_false)
// Returns std::nullopt if no segment appears in [2, clauses.size() - 1]
// clauses.
std::optional<ShannonSplitResult> TryShannonSplit(
    absl::Span<const ift::common::SegmentSet> clauses);

}  // namespace ift::freq

#endif  // IFT_FREQ_CNF_DECOMPOSITION_H_
