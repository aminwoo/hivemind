#pragma once

#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <numeric>
#include <optional>
#include "Fairy-Stockfish/src/types.h"
#include "common/globals.h"
#include "search/search_params.h"

inline bool is_double_sit_legal(bool teamHasTimeAdvantage,
                                bool boardAOnTurn,
                                bool boardBOnTurn) {
    return teamHasTimeAdvantage && (boardAOnTurn != boardBOnTurn);
}

/**
 * @brief Legality of passing on one board while the partner board moves.
 *
 * Without a time advantage and with both boards on turn, sitting on one board
 * is only allowed when the partner board captures.
 */
inline bool is_single_pass_legal(bool teamHasTimeAdvantage,
                                 bool boardAOnTurn,
                                 bool boardBOnTurn,
                                 bool partnerMoveIsCapture) {
    return teamHasTimeAdvantage
        || !(boardAOnTurn && boardBOnTurn)
        || partnerMoveIsCapture;
}

/**
 * @brief Turn/time context needed to judge whether a joint action is legal.
 *
 * `boardXCanMove` is true only when that board is on turn and has at least one
 * legal move, so a pass there is a choice rather than a forced wait.
 */
struct JointActionRules {
    bool boardAOnTurn = false;
    bool boardBOnTurn = false;
    bool teamHasTimeAdvantage = false;
    bool boardACanMove = false;
    bool boardBCanMove = false;
    /// Boards this team may not choose to pass on; see RequiredMoveBoard.
    RequiredMoveBoard required = REQUIRE_MOVE_NONE;
};

inline bool is_joint_action_legal(const JointActionRules& rules,
                                  Stockfish::Move moveA,
                                  Stockfish::Move moveB,
                                  bool moveAIsCapture,
                                  bool moveBIsCapture) {
    const bool sitsOnA = moveA == Stockfish::MOVE_NONE;
    const bool sitsOnB = moveB == Stockfish::MOVE_NONE;

    // A client driving a single seat needs a move for that seat, so drop the
    // actions that pass there while a move is available. A forced pass (not on
    // turn, or on turn with no legal move) still has to stay legal, or the team
    // would be left with no action at all.
    if (sitsOnA && rules.boardACanMove
        && (rules.required & REQUIRE_MOVE_BOARD_A)) {
        return false;
    }
    if (sitsOnB && rules.boardBCanMove
        && (rules.required & REQUIRE_MOVE_BOARD_B)) {
        return false;
    }
    if (sitsOnA && sitsOnB) {
        return is_double_sit_legal(
            rules.teamHasTimeAdvantage, rules.boardAOnTurn, rules.boardBOnTurn);
    }
    if (sitsOnA && rules.boardACanMove) {
        return is_single_pass_legal(
            rules.teamHasTimeAdvantage, rules.boardAOnTurn, rules.boardBOnTurn,
            moveBIsCapture);
    }
    if (sitsOnB && rules.boardBCanMove) {
        return is_single_pass_legal(
            rules.teamHasTimeAdvantage, rules.boardAOnTurn, rules.boardBOnTurn,
            moveAIsCapture);
    }
    return true;
}

/**
 * @brief Compact set of (idxA, idxB) index pairs.
 *
 * Three of these live in every node, so the representation matters more than
 * the asymptotics. A node-based hash set spends ~48 bytes and one allocation
 * per element to store what is really two small indices into the sorted action
 * lists; packing them into one sorted vector of 32-bit keys spends 4 bytes and
 * no allocation at all. The sets hold tens of entries, so a binary search and a
 * memmove beat hashing outright, and the keys share one cache line instead of
 * being scattered across the heap.
 *
 * The packing gives each index 16 bits. A board cannot generate anywhere near
 * 65536 moves, and callers bound both indices by the action list sizes before
 * they ever get here.
 */
class IndexPairSet {
public:
    bool contains(size_t idxA, size_t idxB) const {
        return std::binary_search(keys_.begin(), keys_.end(), pack(idxA, idxB));
    }

    /// @return true when the pair was not already present.
    bool insert(size_t idxA, size_t idxB) {
        const uint32_t key = pack(idxA, idxB);
        const auto at = std::lower_bound(keys_.begin(), keys_.end(), key);
        if (at != keys_.end() && *at == key) {
            return false;
        }
        keys_.insert(at, key);
        return true;
    }

    void clear() { keys_.clear(); }
    /// Like clear(), but hands the storage back rather than keeping capacity.
    void release() { std::vector<uint32_t>().swap(keys_); }
    size_t size() const { return keys_.size(); }

private:
    static uint32_t pack(size_t idxA, size_t idxB) {
        return (static_cast<uint32_t>(idxA) << 16)
             | (static_cast<uint32_t>(idxB) & 0xFFFFu);
    }

    std::vector<uint32_t> keys_;
};

/**
 * @brief Mix Dirichlet root noise into one board's move priors, in place.
 *
 * epsilon of the mass comes from a Dirichlet(alpha) draw seeded by `seed`, the
 * rest from the priors, so priors summing to one still do.
 */
inline void mix_dirichlet_noise(std::vector<float>& priors, float alpha,
                                float epsilon, uint64_t seed) {
    if (priors.size() <= 1) {
        return;
    }
    std::mt19937_64 randomEngine(seed);
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    std::vector<float> noise(priors.size());
    float total = 0.0f;
    for (float& sample : noise) {
        sample = gamma(randomEngine);
        total += sample;
    }
    if (total <= 0.0f) {
        return;
    }
    const float mix = std::clamp(epsilon, 0.0f, 1.0f);
    for (size_t index = 0; index < priors.size(); ++index) {
        priors[index] = (1.0f - mix) * priors[index]
            + mix * noise[index] / total;
    }
}

// Hash function for pair<size_t, size_t>, still used by the transient
// generated-index map that rebuildCandidateFrontier builds and discards.
struct PairHash {
    size_t operator()(const std::pair<size_t, size_t>& p) const {
        // Combine hashes using bit mixing for better distribution
        return std::hash<size_t>()(p.first) ^ (std::hash<size_t>()(p.second) << 16);
    }
};

/**
 * @brief Represents a joint action candidate for Bughouse MCTS.
 * 
 * In Bughouse, the action space is the Cartesian product of moves on Board 0 and Board 1.
 * moveA is always on board 0, moveB is always on board 1.
 * This structure stores a pair of moves along with their joint prior probability.
 */
struct JointActionCandidate {
    Stockfish::Move moveA;         // Move on board 0
    Stockfish::Move moveB;         // Move on board 1
    float priorA;                  // Prior probability for move A
    float priorB;                  // Prior probability for move B
    float jointPrior;              // P(a|s) = P_A(a_A|s) * P_B(a_B|s)
    float expansionPriority;       // Candidate ordering (same as jointPrior)
    float gumbelScore;              // Root-only log-prior plus independent Gumbel noise
    size_t idxA;                   // Index in sorted actionsA
    size_t idxB;                   // Index in sorted actionsB

    JointActionCandidate() 
        : moveA(Stockfish::MOVE_NONE), moveB(Stockfish::MOVE_NONE),
          priorA(0.0f), priorB(0.0f), jointPrior(0.0f), expansionPriority(0.0f),
          gumbelScore(-std::numeric_limits<float>::infinity()),
          idxA(0), idxB(0) {}

    JointActionCandidate(Stockfish::Move mA, float pA, size_t iA,
                         Stockfish::Move mB, float pB, size_t iB,
                         const JointActionRules& rules = JointActionRules(),
                         bool moveAIsCapture = false,
                         bool moveBIsCapture = false)
        : moveA(mA), moveB(mB),
          priorA(pA), priorB(pB),
          idxA(iA), idxB(iB) {

        jointPrior = is_joint_action_legal(
            rules, mA, mB, moveAIsCapture, moveBIsCapture)
            ? pA * pB
            : -1.0f;
        expansionPriority = jointPrior;
        gumbelScore = std::log(std::max(jointPrior, 1.0e-30f));
    }

    // For max-heap comparison (forcing expansion priority first)
    bool operator<(const JointActionCandidate& other) const {
        return expansionPriority < other.expansionPriority;
    }
};

/**
 * @brief Lazy priority queue generator for joint action candidates.
 * 
 * Instead of generating all N*M pairs upfront, this class uses a max-heap
 * to lazily generate pairs in order of decreasing joint prior P_A * P_B.
 * 
 * Algorithm:
 * 1. Sort moves by prior (descending) on each board
 * 2. Start with (0,0) - the best pair from both boards
 * 3. When popping (i,j), push (i+1,j) and (i,j+1) if not already visited
 * 4. This lazily generates joint moves by descending joint prior
 */
class JointCandidateGenerator {
private:
    // Sorted actions and priors for each board
    std::vector<Stockfish::Move> sortedActionsA;
    std::vector<Stockfish::Move> sortedActionsB;
    std::vector<float> sortedPriorsA;
    std::vector<float> sortedPriorsB;
    std::vector<uint8_t> sortedCapturesA;
    std::vector<uint8_t> sortedCapturesB;
    std::vector<float> sortedJointFactorsA;
    std::vector<float> sortedJointFactorsB;
    // Max-heap for lazy generation
    std::priority_queue<JointActionCandidate> heap;
    
    // Track visited (i,j) pairs to avoid duplicates
    IndexPairSet visited;
    IndexPairSet jointPoolKeys;
    IndexPairSet generatedCandidateKeys;
    
    // Cache of already-generated candidates (for random access)
    std::vector<JointActionCandidate> generatedCandidates;
    std::vector<JointActionCandidate> jointPolicyCandidates;
    size_t nextJointPolicyCandidate = 0;

    // Root-only perturbed candidate pool. These are removed from the ordinary
    // factorized frontier, sorted by log-prior plus Gumbel noise, and emitted
    // before the lazy fallback resumes.
    std::vector<JointActionCandidate> gumbelCandidates;
    size_t nextGumbelCandidate = 0;
    std::optional<JointActionCandidate> promotedCandidate;
    size_t jointFactorRank = 0;
    
    // Turn, time and pass context used to reject illegal joint actions
    JointActionRules rules;
    float legalPriorMass = 0.0f;

    void pushCandidate(size_t idxA, size_t idxB) {
        if (idxA >= sortedActionsA.size() || idxB >= sortedActionsB.size()) {
            return;
        }
        
        if (!visited.insert(idxA, idxB)) {
            return;
        }

        if (jointPoolKeys.contains(idxA, idxB)
            || generatedCandidateKeys.contains(idxA, idxB)) {
            pushCandidate(idxA + 1, idxB);
            pushCandidate(idxA, idxB + 1);
            return;
        }
        
        // Create candidate to check if it's valid
        JointActionCandidate candidate(
            sortedActionsA[idxA], sortedPriorsA[idxA], idxA,
            sortedActionsB[idxB], sortedPriorsB[idxB], idxB,
            rules,
            sortedCapturesA[idxA] != 0,
            sortedCapturesB[idxB] != 0
        );
        
        // Only push valid candidates (jointPrior >= 0)
        if (candidate.jointPrior >= 0.0f) {
            heap.push(candidate);
        } else {
            // Invalid candidate (e.g., double pass without time advantage)
            // We still need to explore its successors to avoid missing valid moves
            // Recursively try the adjacent candidates
            pushCandidate(idxA + 1, idxB);
            pushCandidate(idxA, idxB + 1);
        }
    }

    JointActionCandidate popFactorizedCandidate() {
        JointActionCandidate best = heap.top();
        heap.pop();
        pushCandidate(best.idxA + 1, best.idxB);
        pushCandidate(best.idxA, best.idxB + 1);
        return best;
    }

    JointActionCandidate popBestUnperturbedCandidate() {
        const bool hasPolicyCandidate =
            nextJointPolicyCandidate < jointPolicyCandidates.size();
        if (hasPolicyCandidate &&
            (heap.empty() ||
             jointPolicyCandidates[nextJointPolicyCandidate].expansionPriority
                 >= heap.top().expansionPriority)) {
            return jointPolicyCandidates[nextJointPolicyCandidate++];
        }
        return popFactorizedCandidate();
    }

    /**
     * Prior mass of the legal joint actions. Legality depends only on
     * sit/quiet/capture categories, so this sums nine category products
     * instead of enumerating every move pair.
     */
    float legal_prior_mass(const std::vector<Stockfish::Move>& actionsA,
                           const std::vector<float>& priorsA,
                           const std::vector<uint8_t>& capturesA,
                           const std::vector<Stockfish::Move>& actionsB,
                           const std::vector<float>& priorsB,
                           const std::vector<uint8_t>& capturesB) const {
        auto categoryMass = [](const auto& actions, const auto& priors, const auto& captures) {
            std::array<double, 3> mass{};
            for (size_t i = 0; i < actions.size(); ++i) {
                const int category = actions[i] == Stockfish::MOVE_NONE ? 0
                    : i < captures.size() && captures[i] ? 2 : 1;
                mass[category] += priors[i];
            }
            return mass;
        };
        const auto massA = categoryMass(actionsA, priorsA, capturesA);
        const auto massB = categoryMass(actionsB, priorsB, capturesB);
        double legalMass = 0.0;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                if (is_joint_action_legal(rules,
                        a ? Stockfish::Move(1) : Stockfish::MOVE_NONE,
                        b ? Stockfish::Move(1) : Stockfish::MOVE_NONE, a == 2, b == 2)) {
                    legalMass += massA[a] * massB[b];
                }
            }
        }
        return static_cast<float>(legalMass);
    }

    /**
     * Re-sort one board's lists by its (re-noised) priors. Expanded candidates
     * keep their moves and follow them to their new indices.
     */
    void resortBoard(std::vector<Stockfish::Move>& actions,
                     std::vector<float>& priors,
                     std::vector<uint8_t>& captures,
                     std::vector<float>& jointFactors,
                     bool boardA) {
        std::vector<size_t> order(actions.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&priors](size_t i, size_t j) { return priors[i] > priors[j]; });
        std::vector<size_t> position(order.size());
        for (size_t rank = 0; rank < order.size(); ++rank) {
            position[order[rank]] = rank;
        }
        const auto permute = [&order](auto& values, size_t width) {
            if (width == 0 || values.size() != order.size() * width) {
                return;
            }
            std::remove_reference_t<decltype(values)> sorted;
            sorted.reserve(values.size());
            for (size_t index : order) {
                sorted.insert(sorted.end(), values.begin() + index * width,
                              values.begin() + (index + 1) * width);
            }
            values = std::move(sorted);
        };
        permute(actions, 1);
        permute(priors, 1);
        permute(captures, 1);
        permute(jointFactors, jointFactorRank);
        for (JointActionCandidate& candidate : generatedCandidates) {
            size_t& index = boardA ? candidate.idxA : candidate.idxB;
            index = position[index];
            (boardA ? candidate.priorA : candidate.priorB) = priors[index];
        }
    }

    void rebuildCandidateFrontier(size_t topK, float residualScale) {
        while (!heap.empty()) heap.pop();
        visited.clear();
        jointPoolKeys.clear();
        generatedCandidateKeys.clear();
        jointPolicyCandidates.clear();
        nextJointPolicyCandidate = 0;
        gumbelCandidates.clear();
        nextGumbelCandidate = 0;
        promotedCandidate.reset();

        std::unordered_map<std::pair<size_t, size_t>, size_t, PairHash>
            generatedIndices;
        generatedIndices.reserve(generatedCandidates.size());
        for (size_t index = 0; index < generatedCandidates.size(); ++index) {
            JointActionCandidate& candidate = generatedCandidates[index];
            const auto key = std::make_pair(candidate.idxA, candidate.idxB);
            generatedCandidateKeys.insert(candidate.idxA, candidate.idxB);
            generatedIndices.emplace(key, index);

            // Promotion may enlarge or shrink the learned pool. Restore every
            // expanded edge's factorized prior before applying the new pool so
            // old root scores cannot leak across configurations.
            candidate.jointPrior =
                sortedPriorsA[candidate.idxA] * sortedPriorsB[candidate.idxB];
            candidate.expansionPriority = candidate.jointPrior;
            candidate.gumbelScore = std::log(
                std::max(candidate.jointPrior, 1.0e-30f));
        }

        const bool hasJointFactors = jointFactorRank > 0 && topK > 0
            && sortedJointFactorsA.size()
                == sortedActionsA.size() * jointFactorRank
            && sortedJointFactorsB.size()
                == sortedActionsB.size() * jointFactorRank;
        if (!hasJointFactors) {
            pushCandidate(0, 0);
            return;
        }

        const size_t countA = std::min(topK, sortedActionsA.size());
        const size_t countB = std::min(topK, sortedActionsB.size());
        std::vector<JointActionCandidate> scoredCandidates;
        std::vector<float> logits;
        scoredCandidates.reserve(countA * countB);
        logits.reserve(countA * countB);
        float originalMass = 0.0f;
        for (size_t indexA = 0; indexA < countA; ++indexA) {
            for (size_t indexB = 0; indexB < countB; ++indexB) {
                JointActionCandidate candidate(
                    sortedActionsA[indexA], sortedPriorsA[indexA], indexA,
                    sortedActionsB[indexB], sortedPriorsB[indexB], indexB,
                    rules, sortedCapturesA[indexA] != 0,
                    sortedCapturesB[indexB] != 0);
                if (candidate.jointPrior < 0.0f) {
                    continue;
                }
                float compatibility = 0.0f;
                for (size_t factor = 0; factor < jointFactorRank; ++factor) {
                    compatibility +=
                        sortedJointFactorsA[indexA * jointFactorRank + factor]
                        * sortedJointFactorsB[indexB * jointFactorRank + factor];
                }
                compatibility /= std::sqrt(static_cast<float>(jointFactorRank));
                if (!std::isfinite(compatibility)) {
                    compatibility = 0.0f;
                }
                compatibility = std::clamp(compatibility, -8.0f, 8.0f);
                logits.push_back(
                    std::log(std::max(candidate.jointPrior, 1.0e-30f))
                    + residualScale * compatibility);
                originalMass += candidate.jointPrior;
                jointPoolKeys.insert(indexA, indexB);
                scoredCandidates.push_back(candidate);
            }
        }
        if (scoredCandidates.empty()) {
            pushCandidate(0, 0);
            return;
        }

        const float maximum = *std::max_element(logits.begin(), logits.end());
        float normalizer = 0.0f;
        for (float& logit : logits) {
            logit = std::exp(logit - maximum);
            normalizer += logit;
        }
        for (size_t index = 0; index < scoredCandidates.size(); ++index) {
            JointActionCandidate& candidate = scoredCandidates[index];
            candidate.jointPrior = originalMass * logits[index] / normalizer;
            candidate.expansionPriority = candidate.jointPrior;
            candidate.gumbelScore = std::log(
                std::max(candidate.jointPrior, 1.0e-30f));
            const auto generated = generatedIndices.find(
                std::make_pair(candidate.idxA, candidate.idxB));
            if (generated != generatedIndices.end()) {
                generatedCandidates[generated->second] = candidate;
            } else {
                jointPolicyCandidates.push_back(candidate);
            }
        }
        std::sort(
            jointPolicyCandidates.begin(), jointPolicyCandidates.end(),
            [](const JointActionCandidate& left,
               const JointActionCandidate& right) {
                return left.expansionPriority > right.expansionPriority;
            });

        pushCandidate(0, 0);
    }

public:
    JointCandidateGenerator() = default;

    // Learned residuals redistribute mass within their legal prefix, so the
    // factorized legal total also applies after rescoring that prefix.
    float legal_prior_mass() const { return legalPriorMass; }

    bool promote(Stockfish::Move moveA, Stockfish::Move moveB) {
        if (promotedCandidate) {
            return false;
        }
        const auto foundA = std::find(
            sortedActionsA.begin(), sortedActionsA.end(), moveA);
        const auto foundB = std::find(
            sortedActionsB.begin(), sortedActionsB.end(), moveB);
        if (foundA == sortedActionsA.end() || foundB == sortedActionsB.end()) {
            return false;
        }
        const size_t idxA = static_cast<size_t>(
            std::distance(sortedActionsA.begin(), foundA));
        const size_t idxB = static_cast<size_t>(
            std::distance(sortedActionsB.begin(), foundB));
        if (generatedCandidateKeys.contains(idxA, idxB)
            || std::any_of(
                generatedCandidates.begin(), generatedCandidates.end(),
                [&](const JointActionCandidate& generated) {
                    return generated.idxA == idxA && generated.idxB == idxB;
                })) {
            return false;
        }

        JointActionCandidate candidate(
            moveA, sortedPriorsA[idxA], idxA,
            moveB, sortedPriorsB[idxB], idxB,
            rules, sortedCapturesA[idxA] != 0,
            sortedCapturesB[idxB] != 0);
        if (candidate.jointPrior < 0.0f) {
            return false;
        }

        bool removedFromOrderedPool = false;
        for (size_t index = nextJointPolicyCandidate;
             index < jointPolicyCandidates.size(); ++index) {
            if (jointPolicyCandidates[index].idxA == idxA
                && jointPolicyCandidates[index].idxB == idxB) {
                jointPolicyCandidates.erase(
                    jointPolicyCandidates.begin()
                    + static_cast<std::ptrdiff_t>(index));
                removedFromOrderedPool = true;
                break;
            }
        }
        if (!removedFromOrderedPool) {
            for (size_t index = nextGumbelCandidate;
                 index < gumbelCandidates.size(); ++index) {
                if (gumbelCandidates[index].idxA == idxA
                    && gumbelCandidates[index].idxB == idxB) {
                    gumbelCandidates.erase(
                        gumbelCandidates.begin()
                        + static_cast<std::ptrdiff_t>(index));
                    removedFromOrderedPool = true;
                    break;
                }
            }
        }

        bool removedFromHeap = false;
        if (!removedFromOrderedPool) {
            std::priority_queue<JointActionCandidate> retained;
            while (!heap.empty()) {
                JointActionCandidate queued = heap.top();
                heap.pop();
                if (queued.idxA == idxA && queued.idxB == idxB) {
                    removedFromHeap = true;
                } else {
                    retained.push(queued);
                }
            }
            heap = std::move(retained);
        }
        if (removedFromHeap) {
            pushCandidate(idxA + 1, idxB);
            pushCandidate(idxA, idxB + 1);
        }

        promotedCandidate = candidate;
        return true;
    }

    bool hasPromoted() const { return promotedCandidate.has_value(); }

    void restoreFactorizedOrder() {
        for (size_t index = nextGumbelCandidate;
             index < gumbelCandidates.size(); ++index) {
            gumbelCandidates[index].expansionPriority =
                gumbelCandidates[index].jointPrior;
            gumbelCandidates[index].gumbelScore = std::log(
                std::max(gumbelCandidates[index].jointPrior, 1.0e-30f));
            heap.push(gumbelCandidates[index]);
        }
        gumbelCandidates.clear();
        nextGumbelCandidate = 0;
    }

    /**
     * @brief Initialize the generator with actions and priors from both boards.
     * @param actionsA Moves for board 0
     * @param actionsB Moves for board 1
     * @param priorsA Prior probabilities for board 0 moves
     * @param priorsB Prior probabilities for board 1 moves
     * @param hasTimeAdvantage If true, team is up on time and can sit when on turn
     * @param isAOnTurn True if it's this team's turn on board A
     * @param isBOnTurn True if it's this team's turn on board B
     * @param capturesA Per-move capture flags for board 0 (missing entries count as non-captures)
     * @param capturesB Per-move capture flags for board 1 (missing entries count as non-captures)
     */
    void initialize(const std::vector<Stockfish::Move>& actionsA,
                    const std::vector<Stockfish::Move>& actionsB,
                    const std::vector<float>& priorsA,
                    const std::vector<float>& priorsB,
                    bool hasTimeAdvantage,
                    bool isAOnTurn,
                    bool isBOnTurn,
                    const std::vector<uint8_t>& capturesA = {},
                    const std::vector<uint8_t>& capturesB = {},
                    const std::vector<float>& jointFactorsA = {},
                    const std::vector<float>& jointFactorsB = {},
                    size_t jointFactorRank = 0,
                    size_t jointPolicyTopK = 8,
                    float jointResidualScale = 1.0f,
                    RequiredMoveBoard required = REQUIRE_MOVE_NONE) {
        // Clear previous state
        sortedActionsA.clear();
        sortedActionsB.clear();
        sortedPriorsA.clear();
        sortedPriorsB.clear();
        sortedCapturesA.clear();
        sortedCapturesB.clear();
        sortedJointFactorsA.clear();
        sortedJointFactorsB.clear();
        while (!heap.empty()) heap.pop();
        visited.clear();
        generatedCandidates.clear();
        jointPoolKeys.clear();
        generatedCandidateKeys.clear();
        jointPolicyCandidates.clear();
        nextJointPolicyCandidate = 0;
        gumbelCandidates.clear();
        nextGumbelCandidate = 0;
        promotedCandidate.reset();
        this->jointFactorRank = 0;
        
        // Use explicit on-turn status (not inferred from action count,
        // since a board can be on-turn but stalemated with no legal moves)
        rules = JointActionRules();
        rules.boardAOnTurn = isAOnTurn;
        rules.boardBOnTurn = isBOnTurn;
        rules.teamHasTimeAdvantage = hasTimeAdvantage;
        rules.required = required;
        auto hasRealMove = [](const std::vector<Stockfish::Move>& actions) {
            return std::any_of(actions.begin(), actions.end(),
                               [](Stockfish::Move move) { return move != Stockfish::MOVE_NONE; });
        };
        rules.boardACanMove = isAOnTurn && hasRealMove(actionsA);
        rules.boardBCanMove = isBOnTurn && hasRealMove(actionsB);
        legalPriorMass = legal_prior_mass(
            actionsA, priorsA, capturesA, actionsB, priorsB, capturesB);

        if (actionsA.empty() || actionsB.empty()) {
            return;
        }
        
        // Get indices sorted by prior (descending) for board A
        std::vector<size_t> indicesA(actionsA.size());
        std::iota(indicesA.begin(), indicesA.end(), 0);
        std::sort(indicesA.begin(), indicesA.end(),
                  [&priorsA](size_t i, size_t j) { return priorsA[i] > priorsA[j]; });
        
        // Get indices sorted by prior (descending) for board B
        std::vector<size_t> indicesB(actionsB.size());
        std::iota(indicesB.begin(), indicesB.end(), 0);
        std::sort(indicesB.begin(), indicesB.end(),
                  [&priorsB](size_t i, size_t j) { return priorsB[i] > priorsB[j]; });
        
        auto captureAt = [](const std::vector<uint8_t>& captures, size_t index) -> uint8_t {
            return index < captures.size() ? captures[index] : uint8_t{0};
        };

        // Build sorted arrays
        sortedActionsA.reserve(actionsA.size());
        sortedPriorsA.reserve(priorsA.size());
        sortedCapturesA.reserve(actionsA.size());
        for (size_t idx : indicesA) {
            sortedActionsA.push_back(actionsA[idx]);
            sortedPriorsA.push_back(priorsA[idx]);
            sortedCapturesA.push_back(captureAt(capturesA, idx));
            if (jointFactorRank > 0 &&
                jointFactorsA.size() == actionsA.size() * jointFactorRank) {
                sortedJointFactorsA.insert(
                    sortedJointFactorsA.end(),
                    jointFactorsA.begin() + idx * jointFactorRank,
                    jointFactorsA.begin() + (idx + 1) * jointFactorRank);
            }
        }
        
        sortedActionsB.reserve(actionsB.size());
        sortedPriorsB.reserve(priorsB.size());
        sortedCapturesB.reserve(actionsB.size());
        for (size_t idx : indicesB) {
            sortedActionsB.push_back(actionsB[idx]);
            sortedPriorsB.push_back(priorsB[idx]);
            sortedCapturesB.push_back(captureAt(capturesB, idx));
            if (jointFactorRank > 0 &&
                jointFactorsB.size() == actionsB.size() * jointFactorRank) {
                sortedJointFactorsB.insert(
                    sortedJointFactorsB.end(),
                    jointFactorsB.begin() + idx * jointFactorRank,
                    jointFactorsB.begin() + (idx + 1) * jointFactorRank);
            }
        }
        
        this->jointFactorRank = jointFactorRank;
        rebuildCandidateFrontier(jointPolicyTopK, jointResidualScale);
    }

    /**
     * Rebuild the unexpanded policy ordering when a retained node becomes the
     * root. Expanded action indices remain stable; their priors are rescored in
     * place and returned for the owning Node's edge arrays.
     */
    std::vector<float> reprepareJointPolicyPool(
        size_t topK, float residualScale) {
        rebuildCandidateFrontier(topK, residualScale);
        std::vector<float> generatedPriors;
        generatedPriors.reserve(generatedCandidates.size());
        for (const JointActionCandidate& candidate : generatedCandidates) {
            generatedPriors.push_back(candidate.jointPrior);
        }
        return generatedPriors;
    }

    /**
     * Mix Dirichlet noise into both boards' priors and re-sort the lists by
     * the result, as a root expanded fresh gets it. Only the order and priors
     * change here; reprepareJointPolicyPool then rescores the expanded
     * candidates and rebuilds the frontier from them.
     */
    void applyRootNoise(float alpha, float epsilon,
                        uint64_t seedA, uint64_t seedB) {
        mix_dirichlet_noise(sortedPriorsA, alpha, epsilon, seedA);
        mix_dirichlet_noise(sortedPriorsB, alpha, epsilon, seedB);
        resortBoard(sortedActionsA, sortedPriorsA, sortedCapturesA,
                    sortedJointFactorsA, true);
        resortBoard(sortedActionsB, sortedPriorsB, sortedCapturesB,
                    sortedJointFactorsB, false);
        legalPriorMass = legal_prior_mass(
            sortedActionsA, sortedPriorsA, sortedCapturesA,
            sortedActionsB, sortedPriorsB, sortedCapturesB);
    }

    /**
     * @brief Perturb a large policy-ordered root pool with independent Gumbels.
     *
     * Previously prepared but unexpanded candidates are included when a reused
     * node becomes the root of a new search, so no legal action is discarded.
     */
    void prepareGumbelPool(size_t poolSize, uint64_t seed) {
        if (poolSize == 0) {
            return;
        }

        std::vector<JointActionCandidate> pool;
        pool.reserve(poolSize);
        for (size_t index = nextGumbelCandidate;
             index < gumbelCandidates.size() && pool.size() < poolSize;
             ++index) {
            pool.push_back(gumbelCandidates[index]);
        }
        const size_t firstOverflow = nextGumbelCandidate + pool.size();
        nextGumbelCandidate = firstOverflow;
        restoreFactorizedOrder();
        gumbelCandidates.clear();
        nextGumbelCandidate = 0;

        while (pool.size() < poolSize &&
               (nextJointPolicyCandidate < jointPolicyCandidates.size() ||
                !heap.empty())) {
            pool.push_back(popBestUnperturbedCandidate());
        }

        std::mt19937_64 randomEngine(seed);
        std::uniform_real_distribution<double> uniform(
            std::nextafter(0.0, 1.0), std::nextafter(1.0, 0.0));
        for (JointActionCandidate& candidate : pool) {
            const double sample = uniform(randomEngine);
            const float gumbel = static_cast<float>(
                -std::log(-std::log(sample)));
            candidate.gumbelScore = std::log(
                std::max(candidate.jointPrior, 1.0e-30f)) + gumbel;
        }
        std::sort(pool.begin(), pool.end(),
                  [](const JointActionCandidate& lhs,
                     const JointActionCandidate& rhs) {
                      return lhs.gumbelScore > rhs.gumbelScore;
                  });
        gumbelCandidates = std::move(pool);
    }

    /**
     * @brief Hand back the lazy-generation scaffolding once it is spent.
     *
     * A node that has expanded every joint action still carries the machinery
     * that produced them: the factorized frontier heap, the three visited-pair
     * sets, and the consumed learned and Gumbel pools. None of it is read
     * again - every accessor is already gated on the emptiness this checks -
     * yet it outlives the node in a tree that may be searched for a minute.
     *
     * It is not lost either. rebuildCandidateFrontier() clears and rebuilds
     * all six from the sorted move lists and the generated candidates, which
     * this deliberately keeps, so a node released here still reprepares
     * correctly if tree reuse later makes it a root.
     *
     * No-op while any candidate remains, so callers need not check first.
     */
    void releaseExhaustedFrontier() {
        if (hasNext()) {
            return;
        }
        std::priority_queue<JointActionCandidate>().swap(heap);
        visited.release();
        jointPoolKeys.release();
        generatedCandidateKeys.release();
        std::vector<JointActionCandidate>().swap(jointPolicyCandidates);
        nextJointPolicyCandidate = 0;
        std::vector<JointActionCandidate>().swap(gumbelCandidates);
        nextGumbelCandidate = 0;
    }

    /**
     * @brief Check if there are more candidates to generate.
     */
    bool hasNext() const {
        return promotedCandidate.has_value()
            || nextGumbelCandidate < gumbelCandidates.size()
            || nextJointPolicyCandidate < jointPolicyCandidates.size()
            || !heap.empty();
    }

    size_t pendingGumbelCount() const {
        return gumbelCandidates.size() - nextGumbelCandidate;
    }

    /**
     * @brief Peek at the next best candidate without consuming it.
     * 
     * Returns the next candidate that would be returned by getNext(),
     * but doesn't modify any state. Gumbel candidates retain root precedence;
     * otherwise the learned and factorized frontiers compete by priority.
     */
    JointActionCandidate peekNext() const {
        if (promotedCandidate) {
            return *promotedCandidate;
        }
        if (nextGumbelCandidate < gumbelCandidates.size()) {
            return gumbelCandidates[nextGumbelCandidate];
        }
        const bool hasPolicyCandidate =
            nextJointPolicyCandidate < jointPolicyCandidates.size();
        if (!hasPolicyCandidate && heap.empty()) {
            return JointActionCandidate();
        }

        if (hasPolicyCandidate &&
            (heap.empty() ||
             jointPolicyCandidates[nextJointPolicyCandidate].expansionPriority
                 >= heap.top().expansionPriority)) {
            return jointPolicyCandidates[nextJointPolicyCandidate];
        }
        
        // Invalid factorized candidates never enter the heap.
        return heap.top();
    }

    /**
     * @brief Get the next best joint action candidate.
     * 
     * Pops the current best from the heap and pushes the next candidates.
     * Invalid candidates are never pushed to the heap, so no filtering needed here.
     */
    JointActionCandidate getNext() {
        if (!hasNext()) {
            return JointActionCandidate();
        }

        JointActionCandidate best;
        if (promotedCandidate) {
            best = *promotedCandidate;
            promotedCandidate.reset();
        } else if (nextGumbelCandidate < gumbelCandidates.size()) {
            best = gumbelCandidates[nextGumbelCandidate++];
        } else {
            best = popBestUnperturbedCandidate();
        }
        
        // Cache for random access
        generatedCandidates.push_back(best);
        generatedCandidateKeys.insert(best.idxA, best.idxB);
        
        return best;
    }

    /**
     * @brief Get an already-generated candidate by index.
     * Returns empty candidate if index is out of bounds.
     */
    const JointActionCandidate& getGenerated(size_t idx) const {
        static const JointActionCandidate empty;
        if (idx >= generatedCandidates.size()) {
            return empty;
        }
        return generatedCandidates[idx];
    }

    /**
     * @brief Get the number of candidates generated so far.
     */
    /**
     * @brief The network's prior for one move on one board, as this
     *        generator was initialized with it; zero for a move it has not
     *        got, such as one it was never given or a pass where none was
     *        allowed.
     */
    float boardPrior(int boardNum, Stockfish::Move move) const {
        const std::vector<Stockfish::Move>& actions = boardNum == 0
            ? sortedActionsA : sortedActionsB;
        const std::vector<float>& priors = boardNum == 0
            ? sortedPriorsA : sortedPriorsB;
        for (size_t index = 0; index < actions.size() && index < priors.size();
             ++index) {
            if (actions[index] == move) {
                return priors[index];
            }
        }
        return 0.0f;
    }

    size_t generatedCount() const {
        return generatedCandidates.size();
    }

    /**
     * @brief Get total possible candidates (N * M).
     */
    size_t totalPossible() const {
        return sortedActionsA.size() * sortedActionsB.size();
    }

    /**
     * @brief Check if generator is empty (no moves on one or both boards).
     */
    bool isEmpty() const {
        return sortedActionsA.empty() || sortedActionsB.empty();
    }
};
