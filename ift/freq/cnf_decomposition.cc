#include "ift/freq/cnf_decomposition.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/types/span.h"
#include "ift/common/int_set.h"
#include "ift/encoder/types.h"

namespace ift::freq {

using absl::flat_hash_map;
using absl::InlinedVector;
using absl::Span;
using ift::common::SegmentSet;
using ift::encoder::segment_index_t;

namespace {

constexpr size_t kMaxCartesianFactorSegments = 256;
constexpr size_t kMaxShannonTwinSegments = 512;

size_t FindRoot(std::vector<size_t>& parent, size_t x) {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

void Unite(std::vector<size_t>& parent, size_t a, size_t b) {
  size_t ra = FindRoot(parent, a);
  size_t rb = FindRoot(parent, b);
  if (ra != rb) {
    if (ra < rb) {
      parent[rb] = ra;
    } else {
      parent[ra] = rb;
    }
  }
}

}  // namespace

void SimplifyCnfClauses(std::vector<SegmentSet>& clauses) {
  size_t n = clauses.size();
  if (n <= 1) {
    return;
  }

  InlinedVector<uint32_t, 32> order(n);
  for (uint32_t i = 0; i < n; ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return clauses[a].size() < clauses[b].size();
  });

  InlinedVector<uint8_t, 32> redundant(n, 0);
  for (size_t i = 0; i < n; ++i) {
    if (redundant[i]) continue;
    const SegmentSet& ci = clauses[order[i]];
    for (size_t j = i + 1; j < n; ++j) {
      if (redundant[j]) continue;
      if (ci.is_subset_of(clauses[order[j]])) {
        redundant[j] = 1;
      }
    }
  }

  std::vector<SegmentSet> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    if (!redundant[i]) {
      out.push_back(std::move(clauses[order[i]]));
    }
  }
  std::sort(out.begin(), out.end());
  clauses = std::move(out);
}

SegmentSet ExtractCommonDisjunction(Span<const SegmentSet> clauses) {
  if (clauses.empty()) {
    return SegmentSet();
  }
  size_t min_idx = 0;
  for (size_t i = 1; i < clauses.size(); ++i) {
    if (clauses[i].size() < clauses[min_idx].size()) {
      min_idx = i;
    }
  }
  SegmentSet common = clauses[min_idx];
  for (size_t i = 0; i < clauses.size() && !common.empty(); ++i) {
    if (i != min_idx) {
      common.intersect(clauses[i]);
    }
  }
  return common;
}

std::vector<std::vector<SegmentSet>> SplitConjunctiveComponents(
    Span<const SegmentSet> clauses) {
  size_t n = clauses.size();
  if (n == 0) {
    return {};
  }
  if (n == 1) {
    return {{clauses[0]}};
  }

  std::vector<size_t> parent(n);
  for (size_t i = 0; i < n; ++i) {
    parent[i] = i;
  }

  flat_hash_map<segment_index_t, size_t> first_clause_for_seg;
  for (size_t i = 0; i < n; ++i) {
    for (segment_index_t s : clauses[i]) {
      auto [it, inserted] = first_clause_for_seg.emplace(s, i);
      if (!inserted) {
        Unite(parent, i, it->second);
      }
    }
  }

  std::vector<std::vector<SegmentSet>> components;
  flat_hash_map<size_t, size_t> root_to_comp;
  for (size_t i = 0; i < n; ++i) {
    size_t root = FindRoot(parent, i);
    auto [it, inserted] = root_to_comp.emplace(root, components.size());
    if (inserted) {
      components.emplace_back();
    }
    components[it->second].push_back(clauses[i]);
  }
  return components;
}

std::optional<std::vector<std::vector<SegmentSet>>>
TryFactorCartesianDisjunction(Span<const SegmentSet> clauses) {
  size_t m = clauses.size();
  if (m < 2) {
    return std::nullopt;
  }

  SegmentSet all_segs;
  for (const SegmentSet& c : clauses) {
    all_segs.union_set(c);
  }
  size_t num_segs = all_segs.size();
  if (num_segs < 2 || num_segs > kMaxCartesianFactorSegments) {
    return std::nullopt;
  }

  std::vector<segment_index_t> segs;
  segs.reserve(num_segs);
  flat_hash_map<segment_index_t, uint32_t> seg_to_idx;
  seg_to_idx.reserve(num_segs);
  for (segment_index_t s : all_segs) {
    seg_to_idx.emplace(s, static_cast<uint32_t>(segs.size()));
    segs.push_back(s);
  }

  const size_t words = (m + 63) / 64;
  std::vector<uint64_t> masks(num_segs * words, 0);
  for (size_t i = 0; i < m; ++i) {
    size_t word = i / 64;
    uint64_t bit = uint64_t{1} << (i % 64);
    for (segment_index_t s : clauses[i]) {
      uint32_t idx = seg_to_idx.at(s);
      masks[idx * words + word] |= bit;
    }
  }

  std::vector<size_t> parent(num_segs);
  for (size_t i = 0; i < num_segs; ++i) {
    parent[i] = i;
  }

  // Two segments that never co-occur in any clause must belong to the same
  // disjunctive factor in any exact Cartesian product F_0 OR ... OR F_{k-1}.
  for (size_t a = 0; a < num_segs; ++a) {
    const uint64_t* ma = masks.data() + a * words;
    for (size_t b = a + 1; b < num_segs; ++b) {
      if (FindRoot(parent, a) == FindRoot(parent, b)) {
        continue;
      }
      const uint64_t* mb = masks.data() + b * words;
      bool disjoint = true;
      for (size_t w = 0; w < words; ++w) {
        if ((ma[w] & mb[w]) != 0) {
          disjoint = false;
          break;
        }
      }
      if (disjoint) {
        Unite(parent, a, b);
      }
    }
  }

  std::vector<SegmentSet> raw_comps;
  flat_hash_map<size_t, size_t> root_to_comp;
  for (size_t i = 0; i < num_segs; ++i) {
    size_t root = FindRoot(parent, i);
    auto [it, inserted] = root_to_comp.emplace(root, raw_comps.size());
    if (inserted) {
      raw_comps.emplace_back();
    }
    raw_comps[it->second].insert(segs[i]);
  }
  if (raw_comps.size() < 2) {
    return std::nullopt;
  }

  // Every factor in a Cartesian disjunction must intersect every clause.
  // Any raw component that misses a clause cannot stand alone as a factor;
  // merge all such components into a single remainder factor candidate.
  std::vector<SegmentSet> factor_segs;
  SegmentSet remainder_segs;
  for (const SegmentSet& comp : raw_comps) {
    bool hits_all = true;
    for (const SegmentSet& c : clauses) {
      if (!c.intersects(comp)) {
        hits_all = false;
        break;
      }
    }
    if (hits_all) {
      factor_segs.push_back(comp);
    } else {
      remainder_segs.union_set(comp);
    }
  }
  if (!remainder_segs.empty()) {
    for (const SegmentSet& c : clauses) {
      if (!c.intersects(remainder_segs)) {
        return std::nullopt;
      }
    }
    factor_segs.push_back(std::move(remainder_segs));
  }
  if (factor_segs.size() < 2) {
    return std::nullopt;
  }

  // Project clauses onto each factor. Because factor_segs partitions all_segs
  // and `clauses` consists of m distinct clauses, the projection map is
  // injective into proj[0] x ... x proj[k-1], so exact Cartesian equivalence
  // holds iff prod_r |proj[r]| == m.
  std::vector<std::vector<SegmentSet>> factors;
  factors.reserve(factor_segs.size());
  size_t product = 1;
  for (const SegmentSet& f_segs : factor_segs) {
    std::vector<SegmentSet> proj;
    proj.reserve(m);
    for (const SegmentSet& c : clauses) {
      SegmentSet p = c;
      p.intersect(f_segs);
      if (p.empty()) {
        return std::nullopt;
      }
      proj.push_back(std::move(p));
    }
    std::sort(proj.begin(), proj.end());
    proj.erase(std::unique(proj.begin(), proj.end()), proj.end());
    if (proj.size() > m / product) {
      return std::nullopt;
    }
    product *= proj.size();
    factors.push_back(std::move(proj));
  }

  if (product != m) {
    return std::nullopt;
  }
  return factors;
}

std::optional<ShannonSplitResult> TryShannonSplit(
    Span<const SegmentSet> clauses) {
  size_t m = clauses.size();
  if (m < 3) {
    return std::nullopt;
  }

  SegmentSet all_segs;
  for (const SegmentSet& c : clauses) {
    all_segs.union_set(c);
  }
  size_t num_segs = all_segs.size();
  if (num_segs == 0) {
    return std::nullopt;
  }

  SegmentSet split_group;
  std::vector<uint8_t> covered(m, 0);

  if (num_segs <= kMaxShannonTwinSegments) {
    std::vector<segment_index_t> segs;
    segs.reserve(num_segs);
    flat_hash_map<segment_index_t, uint32_t> seg_to_idx;
    seg_to_idx.reserve(num_segs);
    for (segment_index_t s : all_segs) {
      seg_to_idx.emplace(s, static_cast<uint32_t>(segs.size()));
      segs.push_back(s);
    }

    const size_t words = (m + 63) / 64;
    std::vector<uint64_t> masks(num_segs * words, 0);
    std::vector<uint32_t> counts(num_segs, 0);
    for (size_t i = 0; i < m; ++i) {
      size_t word = i / 64;
      uint64_t bit = uint64_t{1} << (i % 64);
      for (segment_index_t s : clauses[i]) {
        uint32_t idx = seg_to_idx.at(s);
        masks[idx * words + word] |= bit;
        ++counts[idx];
      }
    }

    std::vector<uint32_t> candidates;
    candidates.reserve(num_segs);
    for (uint32_t i = 0; i < num_segs; ++i) {
      if (counts[i] >= 2 && counts[i] < m) {
        candidates.push_back(i);
      }
    }
    if (candidates.empty()) {
      return std::nullopt;
    }

    auto mask_less = [&](uint32_t a, uint32_t b) {
      const uint64_t* ma = masks.data() + a * words;
      const uint64_t* mb = masks.data() + b * words;
      for (size_t w = 0; w < words; ++w) {
        if (ma[w] != mb[w]) return ma[w] < mb[w];
      }
      return false;
    };
    auto mask_eq = [&](uint32_t a, uint32_t b) {
      const uint64_t* ma = masks.data() + a * words;
      const uint64_t* mb = masks.data() + b * words;
      for (size_t w = 0; w < words; ++w) {
        if (ma[w] != mb[w]) return false;
      }
      return true;
    };

    std::sort(candidates.begin(), candidates.end(),
              [&](uint32_t a, uint32_t b) {
                if (counts[a] != counts[b]) return counts[a] > counts[b];
                if (!mask_eq(a, b)) return mask_less(a, b);
                return segs[a] < segs[b];
              });

    size_t best_start = 0;
    size_t best_len = 0;
    uint32_t best_count = 0;
    for (size_t i = 0; i < candidates.size();) {
      size_t j = i + 1;
      while (j < candidates.size() &&
             counts[candidates[j]] == counts[candidates[i]] &&
             mask_eq(candidates[i], candidates[j])) {
        ++j;
      }
      uint32_t c = counts[candidates[i]];
      size_t len = j - i;
      if (c > best_count || (c == best_count && len > best_len)) {
        best_count = c;
        best_start = i;
        best_len = len;
      }
      i = j;
    }

    uint32_t rep = candidates[best_start];
    for (size_t k = best_start; k < best_start + best_len; ++k) {
      split_group.insert(segs[candidates[k]]);
    }
    const uint64_t* best_mask = masks.data() + rep * words;
    for (size_t i = 0; i < m; ++i) {
      if ((best_mask[i / 64] & (uint64_t{1} << (i % 64))) != 0) {
        covered[i] = 1;
      }
    }
  } else {
    flat_hash_map<segment_index_t, uint32_t> counts;
    for (const SegmentSet& c : clauses) {
      for (segment_index_t s : c) {
        ++counts[s];
      }
    }
    segment_index_t best_seg = 0;
    uint32_t best_count = 0;
    for (const auto& [s, cnt] : counts) {
      if (cnt >= 2 && cnt < m &&
          (cnt > best_count || (cnt == best_count && s < best_seg))) {
        best_count = cnt;
        best_seg = s;
      }
    }
    if (best_count == 0) {
      return std::nullopt;
    }
    split_group.insert(best_seg);
    for (size_t i = 0; i < m; ++i) {
      if (clauses[i].contains(best_seg)) {
        covered[i] = 1;
      }
    }
  }

  ShannonSplitResult result;
  result.split_group = split_group;
  result.when_true.reserve(m);
  result.when_false.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    if (!covered[i]) {
      result.when_true.push_back(clauses[i]);
    }
    SegmentSet rem = clauses[i];
    rem.subtract(split_group);
    if (rem.empty()) {
      return std::nullopt;
    }
    result.when_false.push_back(std::move(rem));
  }
  SimplifyCnfClauses(result.when_true);
  SimplifyCnfClauses(result.when_false);
  return result;
}

}  // namespace ift::freq
