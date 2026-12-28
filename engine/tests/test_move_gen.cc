#include <gtest/gtest.h>
#include "tools/selfplay.h"
#include "tools/selfplay_policy.h"
#include "tools/distill_data.h"
#include <chrono>
#include <cmath>
#include <map>
#include <random>
#include <mutex>
#include <set>
#include <thread>
#include "environment/board.h"
#include "environment/constants.h"
#include "environment/joint_action.h"
#include "Fairy-Stockfish/src/uci.h"
#include "search/node.h"
#include "environment/planes.h"
#include "search/search_params.h"
#include "search/searchthread.h"
#include "search/agent.h"
#include "search/transposition_table.h"
#include "common/utils.h"
#include "common/globals.h"
#include "Fairy-Stockfish/src/position.h"
#include "Fairy-Stockfish/src/types.h"
#include "Fairy-Stockfish/src/bitboard.h"
#include "Fairy-Stockfish/src/piece.h"
#include "Fairy-Stockfish/src/thread.h"

class AgentTreeReuseTestPeer {
public:
    static void retain_mate(
        Agent& agent, Board& board, Stockfish::Color teamSide,
        const JointActionCandidate& action, int plyToMate) {
        agent.mateContinuations_.push_back({
            board.search_hash_key(teamSide, true), Agent::board_signature(board),
            teamSide, true, action, plyToMate});
    }

    static void set_root(Agent& agent, const std::shared_ptr<Node>& root) {
        agent.rootNode = root;
    }

    static size_t retained_candidate_count(const Agent& agent) {
        return agent.nextRootCandidates_.size();
    }

    static void reindex_reused_subtree(
        Agent& agent, const std::shared_ptr<Node>& root) {
        agent.transpositionTable->clear();
        agent.reindex_reused_subtree(root, false);
    }

    static std::shared_ptr<Node> lookup(Agent& agent, uint64_t hash) {
        return agent.transpositionTable->lookup(hash);
    }

    static bool find_root_mate_and_retain(
        Agent& agent, Board& board, Stockfish::Color teamSide,
        bool teamHasTimeAdvantage, JointActionCandidate& action,
        int& plyToMate) {
        return Agent::find_root_mate_impl(
            board, teamSide, TimeState::legacy(teamSide, teamHasTimeAdvantage),
            action, plyToMate, SearchParams::MATE_SEARCH_NODE_BUDGET,
            &agent.mateContinuations_);
    }

    static bool reuse_mate_continuation(
        const Agent& agent, Board& board, Stockfish::Color teamSide,
        bool teamHasTimeAdvantage, JointActionCandidate& action,
        int& plyToMate) {
        return agent.try_reuse_mate_continuation(
            board, teamSide, teamHasTimeAdvantage, action, plyToMate);
    }

    static bool reuse_mate_continuation(
        const Agent& agent, Board& board, Stockfish::Color teamSide,
        const TimeState& time, JointActionCandidate& action,
        int& plyToMate) {
        return agent.try_reuse_mate_continuation(
            board, teamSide, time, action, plyToMate);
    }

    /** The reverse scan's form: the attacker wins any mate race. */
    static bool find_root_mate_winning_races(
        Board& board, Stockfish::Color teamSide, const TimeState& time,
        JointActionCandidate& action, int& plyToMate) {
        return Agent::find_root_mate_impl(
            board, teamSide, time, action, plyToMate,
            SearchParams::MATE_SEARCH_NODE_BUDGET, nullptr, nullptr, true,
            Agent::MateSearchBudget::Clock::time_point{}, true, true);
    }

    static bool find_root_mate_with_pv(
        Board& board, Stockfish::Color teamSide, const TimeState& time,
        JointActionCandidate& action, int& plyToMate,
        std::vector<MateProofPly>& principalVariation) {
        return Agent::find_root_mate_impl(
            board, teamSide, time, action, plyToMate,
            SearchParams::MATE_SEARCH_NODE_BUDGET, nullptr, nullptr, true,
            Agent::MateSearchBudget::Clock::time_point{}, true, false,
            &principalVariation);
    }

    static bool find_root_mate_with_pv(
        Board& board, Stockfish::Color teamSide,
        bool teamHasTimeAdvantage, JointActionCandidate& action,
        int& plyToMate,
        std::vector<MateProofPly>& principalVariation,
        uint64_t nodeBudget = SearchParams::MATE_SEARCH_NODE_BUDGET) {
        return Agent::find_root_mate_impl(
            board, teamSide, TimeState::legacy(teamSide, teamHasTimeAdvantage),
            action, plyToMate,
            nodeBudget, nullptr, nullptr, true,
            Agent::MateSearchBudget::Clock::time_point{}, true, false,
            &principalVariation);
    }

    static std::string format_root_aware_uci_score(
        const std::shared_ptr<Node>& root,
        const std::shared_ptr<Node>& pvChild,
        float childQ,
        int childVisits) {
        return Agent::format_root_aware_uci_score(
            root, pvChild, childQ, childVisits);
    }
};

// Fairy-Stockfish takes its word size and popcount implementation from macros
// that upstream passes from its own Makefile. This build derives them in
// types.h instead, and losing them is silent: move generation keeps working,
// on the 32-bit magic bitboard path with a table-driven popcount.
TEST(BuildConfig, MoveGenerationIsBuiltForTheHostWordSize) {
#if defined(__x86_64__) || defined(__aarch64__)
    EXPECT_TRUE(Stockfish::Is64Bit);
#endif
#if defined(__POPCNT__)
    EXPECT_TRUE(Stockfish::HasPopCnt);
#endif
}

// Fixture for engine initialization
class EngineTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }
};

namespace {

Stockfish::Move find_move(Board& board, int boardNum, const std::string& uci) {
    for (Stockfish::Move move : board.legal_moves(boardNum)) {
        if (board.uci_move(boardNum, move) == uci) {
            return move;
        }
    }
    return Stockfish::MOVE_NONE;
}

float plane_value(const std::vector<float>& planes, int channel, int square = 0) {
    return planes[channel * BOARD_HEIGHT * BOARD_WIDTH + square];
}

uint64_t recomputed_position_key(Board& board, int boardNum) {
    Board reconstructed;
    reconstructed.set_fen(boardNum, board.fen(boardNum));
    return reconstructed.pos[boardNum]->key();
}

}

TEST_F(EngineTest, NewInputRepresentationStartsWithEmptyHistoryPlanes) {
    EXPECT_EQ(NB_INPUT_CHANNELS, 78);
    EXPECT_EQ(NB_INPUT_CHANNELS_PER_BOARD, 39);
    EXPECT_EQ(NB_LEGACY_INPUT_CHANNELS, 74);

    Board board;
    std::vector<float> planes(NB_INPUT_VALUES());
    board_to_planes(board, planes.data(), Stockfish::WHITE, false);

    for (int boardOffset : {0, NB_INPUT_CHANNELS_PER_BOARD}) {
        for (int channel = 32; channel <= 36; ++channel) {
            for (int square = 0; square < 64; ++square) {
                EXPECT_FLOAT_EQ(plane_value(planes, boardOffset + channel, square), 0.0f);
            }
        }
        // A flag without the right to sit is a permanent deficit, and
        // carries no speeds.
        for (int square = 0; square < 64; ++square) {
            EXPECT_FLOAT_EQ(plane_value(planes, boardOffset + 37, square), -1.0f);
            EXPECT_FLOAT_EQ(plane_value(planes, boardOffset + 38, square), 0.0f);
        }
    }
}

TEST(NodeTest, ProvenRootDrawOverridesUnvisitedPvChildScore) {
    auto root = std::make_shared<Node>(Stockfish::BLACK);
    auto child = std::make_shared<Node>(Stockfish::WHITE);
    root->mark_as_draw(1);

    EXPECT_EQ(
        AgentTreeReuseTestPeer::format_root_aware_uci_score(
            root, child, SearchParams::Q_INIT, 0),
        "score cp 0");
}

TEST(NodeTest, ProvenPvChildDrawOverridesItsProvisionalQ) {
    auto root = std::make_shared<Node>(Stockfish::BLACK);
    auto child = std::make_shared<Node>(Stockfish::WHITE);
    child->mark_as_draw(1);

    EXPECT_EQ(
        AgentTreeReuseTestPeer::format_root_aware_uci_score(
            root, child, SearchParams::Q_INIT, 0),
        "score cp 0");
}

TEST(NodeTest, UnvisitedPvChildReportsTheRootValue) {
    // A search that ends before visiting its PV move must not report the
    // edge's Q_INIT=-1 as a lost position.
    auto root = std::make_shared<Node>(Stockfish::BLACK);
    auto child = std::make_shared<Node>(Stockfish::WHITE);
    root->set_value(0.25f);
    const std::string rootScore =
        "score cp " + std::to_string(static_cast<int>(
            180.0f * std::tan(1.56f * 0.25f)));

    EXPECT_EQ(
        AgentTreeReuseTestPeer::format_root_aware_uci_score(
            root, child, SearchParams::Q_INIT, 0),
        rootScore);
    EXPECT_EQ(
        AgentTreeReuseTestPeer::format_root_aware_uci_score(
            root, nullptr, SearchParams::Q_INIT, 0),
        rootScore);
}

TEST(NodeTest, VisitedPvChildReportsItsOwnQ) {
    auto root = std::make_shared<Node>(Stockfish::BLACK);
    auto child = std::make_shared<Node>(Stockfish::WHITE);
    root->set_value(0.25f);

    EXPECT_EQ(
        AgentTreeReuseTestPeer::format_root_aware_uci_score(
            root, child, -0.5f, 3),
        "score cp " + std::to_string(static_cast<int>(
            180.0f * std::tan(1.56f * -0.5f))));
}

// The solver counts the mated position as one ply, the root scans as zero.
// Either way a mate is reported in the root team's moves: its mating move, or
// each move it makes before it is mated.
TEST(NodeTest, MateScoresCountTheTeamsMovesUnderEitherPlyCount) {
    for (int moves : {1, 2, 5}) {
        for (int scanOffset : {0, 1}) {
            auto rootWin = std::make_shared<Node>(Stockfish::WHITE);
            rootWin->mark_as_win(2 * moves - scanOffset);
            EXPECT_EQ(AgentTreeReuseTestPeer::format_root_aware_uci_score(
                          rootWin, nullptr, 0.0f, 0),
                      "score mate " + std::to_string(moves));

            auto rootLoss = std::make_shared<Node>(Stockfish::WHITE);
            rootLoss->mark_as_loss(2 * moves + 1 - scanOffset);
            EXPECT_EQ(AgentTreeReuseTestPeer::format_root_aware_uci_score(
                          rootLoss, nullptr, 0.0f, 0),
                      "score mate -" + std::to_string(moves));

            auto root = std::make_shared<Node>(Stockfish::WHITE);
            auto matedChild = std::make_shared<Node>(Stockfish::BLACK);
            matedChild->mark_as_loss(2 * moves - 1 - scanOffset);
            EXPECT_EQ(AgentTreeReuseTestPeer::format_root_aware_uci_score(
                          root, matedChild, 1.0f, 1),
                      "score mate " + std::to_string(moves));

            auto matingChild = std::make_shared<Node>(Stockfish::BLACK);
            matingChild->mark_as_win(2 * moves - scanOffset);
            EXPECT_EQ(AgentTreeReuseTestPeer::format_root_aware_uci_score(
                          root, matingChild, -1.0f, 1),
                      "score mate -" + std::to_string(moves));
        }
    }
}

TEST_F(EngineTest, HalfInputRepresentationMatchesFloatConversion) {
    Board board;
    for (const char* uci : {"g1f3", "g8f6", "f3g1"}) {
        Stockfish::Move move = find_move(board, BOARD_A, uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
        board.push_move(BOARD_A, move);
    }

    std::vector<float> floatPlanes(NB_INPUT_VALUES());
    std::vector<__half> halfPlanes(NB_INPUT_VALUES());
    board_to_planes(board, floatPlanes.data(), Stockfish::BLACK, true);
    board_to_planes(board, halfPlanes.data(), Stockfish::BLACK, true);

    for (size_t index = 0; index < floatPlanes.size(); ++index) {
        EXPECT_FLOAT_EQ(
            __half2float(halfPlanes[index]),
            __half2float(__float2half_rn(floatPlanes[index]))) << index;
    }
}

TEST_F(EngineTest, NewInputRepresentationEncodesOrientedMoveAndHalfmoveClock) {
    Board board;
    Stockfish::Move move = find_move(board, BOARD_A, "g1f3");
    ASSERT_NE(move, Stockfish::MOVE_NONE);
    board.push_move(BOARD_A, move);

    std::vector<float> planes(NB_INPUT_VALUES());
    board_to_planes(board, planes.data(), Stockfish::WHITE, false);
    EXPECT_FLOAT_EQ(plane_value(planes, 32, Stockfish::SQ_G1), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 33, Stockfish::SQ_F3), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 34), 1.0f / 50.0f);

    Board copiedBoard(board);
    board_to_planes(copiedBoard, planes.data(), Stockfish::WHITE, false);
    EXPECT_FLOAT_EQ(plane_value(planes, 32, Stockfish::SQ_G1), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 33, Stockfish::SQ_F3), 1.0f);

    board_to_planes(board, planes.data(), Stockfish::BLACK, false);
    EXPECT_FLOAT_EQ(plane_value(planes, 32, Stockfish::SQ_G8), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 33, Stockfish::SQ_F6), 1.0f);
}

TEST_F(EngineTest, SettingCurrentFenClearsSearchHistory) {
    Board board;
    Stockfish::Move move = find_move(board, BOARD_A, "g1f3");
    ASSERT_NE(move, Stockfish::MOVE_NONE);
    board.push_move(BOARD_A, move);

    const std::string fenA = board.fen(BOARD_A);
    const std::string fenB = board.fen(BOARD_B);
    ASSERT_NE(board.last_move(BOARD_A), Stockfish::MOVE_NONE);
    ASSERT_GT(board.positionHistory[BOARD_A].size(), 1U);

    board.set(fenA + "|" + fenB);

    EXPECT_EQ(board.last_move(BOARD_A), Stockfish::MOVE_NONE);
    EXPECT_EQ(board.positionHistory[BOARD_A].size(), 1U);
    EXPECT_EQ(board.positionHistory[BOARD_B].size(), 1U);
}

TEST_F(EngineTest, NewInputRepresentationEncodesRepetitionContext) {
    Board board;
    for (const char* uci : {"g1f3", "g8f6", "f3g1", "f6g8"}) {
        Stockfish::Move move = find_move(board, BOARD_A, uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
        board.push_move(BOARD_A, move);
    }

    std::vector<float> planes(NB_INPUT_VALUES());
    board_to_planes(board, planes.data(), Stockfish::WHITE, false);
    EXPECT_FLOAT_EQ(plane_value(planes, 35), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 36), 0.0f);
}

TEST(JointActionTest, DoubleSitRequiresTimeAdvantageAndAnIdleBoard) {
    EXPECT_TRUE(is_double_sit_legal(true, true, false));
    EXPECT_TRUE(is_double_sit_legal(true, false, true));
    EXPECT_FALSE(is_double_sit_legal(false, true, false));
    EXPECT_FALSE(is_double_sit_legal(true, true, true));
    EXPECT_FALSE(is_double_sit_legal(true, false, false));

    JointActionCandidate disadvantaged(
        Stockfish::MOVE_NONE, 0.5f, 0,
        Stockfish::MOVE_NONE, 0.5f, 0,
        JointActionRules{true, false, false});
    JointActionCandidate advantaged(
        Stockfish::MOVE_NONE, 0.5f, 0,
        Stockfish::MOVE_NONE, 0.5f, 0,
        JointActionRules{true, false, true});
    JointActionCandidate bothBoardsOnTurn(
        Stockfish::MOVE_NONE, 0.5f, 0,
        Stockfish::MOVE_NONE, 0.5f, 0,
        JointActionRules{true, true, true});

    EXPECT_LT(disadvantaged.jointPrior, 0.0f);
    EXPECT_FLOAT_EQ(advantaged.jointPrior, 0.25f);
    EXPECT_LT(bothBoardsOnTurn.jointPrior, 0.0f);
}

TEST(JointActionTest, SinglePassWithoutTimeAdvantageRequiresAPartnerCapture) {
    EXPECT_FALSE(is_single_pass_legal(false, true, true, false));
    EXPECT_TRUE(is_single_pass_legal(false, true, true, true));
    EXPECT_TRUE(is_single_pass_legal(true, true, true, false));
    EXPECT_TRUE(is_single_pass_legal(false, true, false, false));

    const Stockfish::Move moveB = static_cast<Stockfish::Move>(7);
    const JointActionRules bothOnTurn{true, true, false, true, true};

    JointActionCandidate passWithQuietPartner(
        Stockfish::MOVE_NONE, 0.5f, 0,
        moveB, 0.5f, 0,
        bothOnTurn, false, false);
    JointActionCandidate passWithCapturingPartner(
        Stockfish::MOVE_NONE, 0.5f, 0,
        moveB, 0.5f, 0,
        bothOnTurn, false, true);
    // A board that is on turn without legal moves must wait; that is not a choice.
    JointActionCandidate forcedPass(
        Stockfish::MOVE_NONE, 0.5f, 0,
        moveB, 0.5f, 0,
        JointActionRules{true, true, false, false, true}, false, false);

    EXPECT_LT(passWithQuietPartner.jointPrior, 0.0f);
    EXPECT_FLOAT_EQ(passWithCapturingPartner.jointPrior, 0.25f);
    EXPECT_FLOAT_EQ(forcedPass.jointPrior, 0.25f);
}

TEST(JointActionTest, GeneratorSkipsQuietPassPairsWhenBothBoardsAreOnTurn) {
    const Stockfish::Move quietA = static_cast<Stockfish::Move>(1);
    const Stockfish::Move captureB = static_cast<Stockfish::Move>(2);
    const Stockfish::Move quietB = static_cast<Stockfish::Move>(3);
    JointCandidateGenerator generator;
    generator.initialize(
        {quietA, Stockfish::MOVE_NONE}, {quietB, captureB, Stockfish::MOVE_NONE},
        {0.6f, 0.4f}, {0.5f, 0.3f, 0.2f},
        false, true, true,
        {0, 0}, {0, 1, 0});

    std::vector<std::pair<Stockfish::Move, Stockfish::Move>> generated;
    while (generator.hasNext()) {
        JointActionCandidate candidate = generator.getNext();
        generated.emplace_back(candidate.moveA, candidate.moveB);
    }

    EXPECT_NE(std::find(generated.begin(), generated.end(),
                        std::make_pair(Stockfish::MOVE_NONE, captureB)),
              generated.end());
    EXPECT_EQ(std::find(generated.begin(), generated.end(),
                        std::make_pair(Stockfish::MOVE_NONE, quietB)),
              generated.end());
    EXPECT_EQ(std::find(generated.begin(), generated.end(),
                        std::make_pair(quietA, Stockfish::MOVE_NONE)),
              generated.end());
    EXPECT_EQ(std::find(generated.begin(), generated.end(),
                        std::make_pair(Stockfish::MOVE_NONE, Stockfish::MOVE_NONE)),
              generated.end());
}

TEST(JointActionTest, JointCandidatesFollowPriorOrdering) {
    Stockfish::Move quietA = static_cast<Stockfish::Move>(1);
    Stockfish::Move checkingA = static_cast<Stockfish::Move>(2);
    Stockfish::Move bestB = static_cast<Stockfish::Move>(3);
    Stockfish::Move secondB = static_cast<Stockfish::Move>(4);
    JointCandidateGenerator generator;
    generator.initialize(
        {quietA, checkingA}, {bestB, secondB},
        {0.9f, 0.01f}, {0.8f, 0.2f},
        false, true, true);

    JointActionCandidate first = generator.getNext();
    EXPECT_EQ(first.moveA, quietA);
    EXPECT_EQ(first.moveB, bestB);
    EXPECT_FLOAT_EQ(first.jointPrior, 0.72f);

    JointActionCandidate second = generator.getNext();
    EXPECT_EQ(second.moveA, quietA);
    EXPECT_EQ(second.moveB, secondB);
    EXPECT_FLOAT_EQ(second.jointPrior, 0.18f);
}

TEST(JointActionTest, PromotedCandidateExpandsFirstWithoutDuplication) {
    const Stockfish::Move bestA = static_cast<Stockfish::Move>(1);
    const Stockfish::Move hintedA = static_cast<Stockfish::Move>(2);
    const Stockfish::Move moveB = static_cast<Stockfish::Move>(3);
    JointCandidateGenerator generator;
    generator.initialize(
        {bestA, hintedA}, {moveB}, {0.9f, 0.1f}, {1.0f},
        false, true, true);

    ASSERT_TRUE(generator.promote(hintedA, moveB));
    EXPECT_EQ(generator.getNext().moveA, hintedA);
    EXPECT_EQ(generator.getNext().moveA, bestA);
    EXPECT_FALSE(generator.hasNext());
}

TEST(JointActionTest, LatePromotionDoesNotDuplicateExhaustedCandidate) {
    const Stockfish::Move moveA = static_cast<Stockfish::Move>(1);
    const Stockfish::Move moveB = static_cast<Stockfish::Move>(2);
    JointCandidateGenerator generator;
    generator.initialize(
        {moveA}, {moveB}, {1.0f}, {1.0f}, false, true, true);

    ASSERT_TRUE(generator.hasNext());
    const JointActionCandidate generated = generator.getNext();
    generator.releaseExhaustedFrontier();

    EXPECT_FALSE(generator.promote(generated.moveA, generated.moveB));
    EXPECT_FALSE(generator.hasNext());
    EXPECT_EQ(generator.generatedCount(), 1U);
}

TEST(NodeTest, MateCandidateBonusPrefersHintWithoutChangingPrior) {
    const Stockfish::Move bestA = static_cast<Stockfish::Move>(1);
    const Stockfish::Move hintedA = static_cast<Stockfish::Move>(2);
    const Stockfish::Move moveB = static_cast<Stockfish::Move>(3);
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    ASSERT_TRUE(node.try_init_and_expand(
        {bestA, hintedA}, {moveB}, {0.9f, 0.1f}, {1.0f},
        false, true, true, config));
    JointActionCandidate expanded;
    ASSERT_NE(node.expand_next_joint_child(
        nullptr, 0, expanded, config), nullptr);
    const JointActionCandidate hint = node.get_joint_action(1);

    const Node::ChildSelection selected =
        node.select_child_and_apply_virtual_loss(config, nullptr, &hint);

    EXPECT_EQ(selected.childIdx, 1);
    EXPECT_FLOAT_EQ(node.get_joint_action(0).jointPrior, 0.9f);
    EXPECT_FLOAT_EQ(node.get_joint_action(1).jointPrior, 0.1f);
}

TEST_F(EngineTest, PublishedMateHintReachesSearchThreadSelection) {
    Board board;
    const std::vector<Stockfish::Move> legalMoves = board.legal_moves(BOARD_A);
    ASSERT_GE(legalMoves.size(), 2U);

    SearchParams::RuntimeConfig config;
    config.internalMateProbeMode = SearchParams::InternalMateProbeMode::BIAS;
    const uint64_t rootHash = board.search_hash_key(Stockfish::WHITE, false);
    auto root = std::make_shared<Node>(Stockfish::WHITE, rootHash);
    ASSERT_TRUE(root->try_init_and_expand(
        {legalMoves[0], legalMoves[1]}, {Stockfish::MOVE_NONE},
        {0.9f, 0.1f}, {1.0f}, false, true, false, config));
    JointActionCandidate expanded;
    ASSERT_NE(root->expand_next_joint_child(
        nullptr, 0, expanded, config), nullptr);
    ASSERT_EQ(root->get_num_generated(), 2U);
    const JointActionCandidate hint = root->get_joint_action(1);
    const std::shared_ptr<Node> hintedChild = root->get_child(1);

    MateCandidateTable hints;
    hints.publish(rootHash, hint, 3);
    SearchThread searchThread;
    searchThread.set_root_node(root);
    searchThread.set_runtime_config(config);
    searchThread.set_mate_candidate_table(&hints);

    const LeafSelection selection = searchThread.select_and_expand(board, false);

    EXPECT_EQ(selection.leaf, hintedChild);
    EXPECT_TRUE(selection.hasEvaluationReservation);
    EXPECT_EQ(board.uci_move(BOARD_A, hint.moveA),
              board.uci_move(BOARD_A, legalMoves[1]));
    root->remove_virtual_loss(1);
    hintedChild->release_evaluation_reservation();
    board.unmake_moves(hint.moveA, hint.moveB);
}

TEST(InternalMateProbeTest, ActionabilityUsesSignedRootQByDepth) {
    EXPECT_TRUE(SearchParams::internal_mate_probe_hit_is_actionable(
        true, 0.95f));
    EXPECT_FALSE(SearchParams::internal_mate_probe_hit_is_actionable(
        true, -0.95f));
    EXPECT_TRUE(SearchParams::internal_mate_probe_hit_is_actionable(
        false, -0.95f));
    EXPECT_FALSE(SearchParams::internal_mate_probe_hit_is_actionable(
        false, 0.95f));
}

TEST(InternalMateProbeTest, CertifyOnlyModeProvesWithoutBiasOrQGate) {
    using SearchParams::InternalMateProbeMode;
    EXPECT_FALSE(SearchParams::internal_mate_probe_bias_enabled(
        InternalMateProbeMode::CERTIFY_ONLY));
    EXPECT_TRUE(SearchParams::internal_mate_probe_certification_enabled(
        InternalMateProbeMode::CERTIFY_ONLY));
    EXPECT_TRUE(SearchParams::internal_mate_probe_affects_play(
        InternalMateProbeMode::CERTIFY_ONLY));
    EXPECT_FALSE(SearchParams::internal_mate_probe_affects_play(
        InternalMateProbeMode::TELEMETRY));

    // A root Q of -0.83 is what a -6.4 pawn score converts to. The bias
    // modes drop an opponent-mate hit there as already decided; a proof is
    // still wanted.
    EXPECT_FALSE(SearchParams::internal_mate_probe_hit_is_actionable(
        InternalMateProbeMode::CERTIFY, true, -0.83f));
    EXPECT_TRUE(SearchParams::internal_mate_probe_hit_is_actionable(
        InternalMateProbeMode::CERTIFY_ONLY, true, -0.83f));
    EXPECT_TRUE(SearchParams::internal_mate_probe_hit_is_actionable(
        InternalMateProbeMode::CERTIFY_ONLY, false, 0.95f));
    EXPECT_TRUE(SearchParams::internal_mate_probe_hit_is_actionable(
        InternalMateProbeMode::BIAS, true, 0.5f));
}

TEST(SelectedMoveCertParamsTest, ReserveIsAShareOfTheMoveTimeCapped) {
    EXPECT_EQ(SearchParams::selected_move_cert_reserve_ms(0), 0);
    EXPECT_EQ(SearchParams::selected_move_cert_reserve_ms(1000), 30);
    EXPECT_EQ(SearchParams::selected_move_cert_reserve_ms(2000), 60);
    EXPECT_EQ(SearchParams::selected_move_cert_reserve_ms(10000),
              SearchParams::SELECTED_MOVE_CERT_MAX_MS);
}

TEST(InternalMateProbeTest, StrengthModesReceiveHintsEarly) {
    EXPECT_EQ(SearchParams::internal_mate_probe_root_time_percent(
                  SearchParams::InternalMateProbeMode::TELEMETRY),
              90);
    EXPECT_EQ(SearchParams::internal_mate_probe_root_time_percent(
                  SearchParams::InternalMateProbeMode::BIAS),
              10);
    EXPECT_EQ(SearchParams::internal_mate_probe_root_time_percent(
                  SearchParams::InternalMateProbeMode::CERTIFY),
              10);
    EXPECT_EQ(SearchParams::internal_mate_probe_root_time_percent(
                  SearchParams::InternalMateProbeMode::CERTIFY_ONLY),
              10);
}

TEST(JointActionTest, LowerPolicyChecksDoNotLeapfrogQuietMoves) {
    Stockfish::Move quietA = static_cast<Stockfish::Move>(1);
    Stockfish::Move firstCheckingA = static_cast<Stockfish::Move>(2);
    Stockfish::Move secondCheckingA = static_cast<Stockfish::Move>(3);
    JointCandidateGenerator generator;
    generator.initialize(
        {quietA, firstCheckingA, secondCheckingA}, {Stockfish::MOVE_NONE},
        {0.9f, 0.02f, 0.01f}, {1.0f},
        false, true, false);

    EXPECT_EQ(generator.getNext().moveA, quietA);
    EXPECT_EQ(generator.getNext().moveA, firstCheckingA);
    EXPECT_EQ(generator.getNext().moveA, secondCheckingA);
}

TEST(JointActionTest, RepreparingGumbelPoolPreservesEveryCandidateOnce) {
    JointCandidateGenerator generator;
    generator.initialize(
        {Stockfish::Move(1), Stockfish::Move(2),
         Stockfish::Move(3), Stockfish::Move(4)},
        {Stockfish::Move(5), Stockfish::Move(6), Stockfish::Move(7)},
        {0.40f, 0.30f, 0.20f, 0.10f},
        {0.50f, 0.30f, 0.20f},
        false, true, true);

    generator.prepareGumbelPool(6, 11);
    std::unordered_set<std::pair<size_t, size_t>, PairHash> generated;
    for (int count = 0; count < 2; ++count) {
        const JointActionCandidate candidate = generator.getNext();
        EXPECT_TRUE(generated.insert({candidate.idxA, candidate.idxB}).second);
    }

    generator.prepareGumbelPool(2, 29);
    while (generator.hasNext()) {
        const JointActionCandidate candidate = generator.getNext();
        EXPECT_TRUE(generated.insert({candidate.idxA, candidate.idxB}).second);
    }
    EXPECT_EQ(generated.size(), 12U);
}

TEST(JointActionTest, DisablingGumbelRestoresFactorizedOrder) {
    JointCandidateGenerator generator;
    generator.initialize(
        {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)},
        {Stockfish::MOVE_NONE}, {0.60f, 0.30f, 0.10f}, {1.0f},
        false, true, false);

    generator.prepareGumbelPool(3, 41);
    generator.restoreFactorizedOrder();

    EXPECT_FLOAT_EQ(generator.getNext().jointPrior, 0.60f);
    EXPECT_FLOAT_EQ(generator.getNext().jointPrior, 0.30f);
    EXPECT_FLOAT_EQ(generator.getNext().jointPrior, 0.10f);
}

TEST(NodeTest, DoubleSitPassesTurnToOtherTeam) {
    Node node(Stockfish::BLACK);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};

    ASSERT_TRUE(node.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    ASSERT_EQ(node.get_children().size(), 1U);
    EXPECT_EQ(node.get_children().front()->get_team_to_play(), Stockfish::WHITE);
}

TEST_F(EngineTest, DoubleSitLeavesBoardPositionUnchanged) {
    Board board;
    const std::string fenA = board.fen(BOARD_A);
    const std::string fenB = board.fen(BOARD_B);
    const uint64_t hash = board.hash_key(true);

    board.make_moves(Stockfish::MOVE_NONE, Stockfish::MOVE_NONE);

    EXPECT_EQ(board.fen(BOARD_A), fenA);
    EXPECT_EQ(board.fen(BOARD_B), fenB);
    EXPECT_EQ(board.hash_key(true), hash);
}

TEST_F(EngineTest, SearchMakeMovesUpdatesAndRestoresHistoryPlanes) {
    Board board;
    const Stockfish::Move move = find_move(board, BOARD_A, "g1f3");
    ASSERT_NE(move, Stockfish::MOVE_NONE);

    board.make_moves(move, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.last_move(BOARD_A), move);

    std::vector<float> planes(NB_INPUT_VALUES());
    board_to_planes(board, planes.data(), Stockfish::BLACK, false);
    EXPECT_FLOAT_EQ(plane_value(planes, 32, Stockfish::SQ_G8), 1.0f);
    EXPECT_FLOAT_EQ(plane_value(planes, 33, Stockfish::SQ_F6), 1.0f);

    board.unmake_moves(move, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.last_move(BOARD_A), Stockfish::MOVE_NONE);
    board_to_planes(board, planes.data(), Stockfish::WHITE, false);
    for (int square = 0; square < 64; ++square) {
        EXPECT_FLOAT_EQ(plane_value(planes, 32, square), 0.0f);
        EXPECT_FLOAT_EQ(plane_value(planes, 33, square), 0.0f);
    }
}

TEST_F(EngineTest, JointCaptureDropRoundTripPreservesPocketKeys) {
    Board board;
    board.set_fen(BOARD_A, "4k3/8/8/8/8/8/p7/R3K3 w - - 0 1");
    board.set_fen(BOARD_B, "4k3/8/8/8/8/8/8/4K3[p] b - - 0 1");

    const Stockfish::Move capture = find_move(board, BOARD_A, "a1a2");
    const Stockfish::Move drop = find_move(board, BOARD_B, "P@a7");
    ASSERT_NE(capture, Stockfish::MOVE_NONE);
    ASSERT_NE(drop, Stockfish::MOVE_NONE);

    const std::string initialFenA = board.fen(BOARD_A);
    const std::string initialFenB = board.fen(BOARD_B);
    EXPECT_EQ(board.pos[BOARD_A]->key(), recomputed_position_key(board, BOARD_A));
    EXPECT_EQ(board.pos[BOARD_B]->key(), recomputed_position_key(board, BOARD_B));

    board.make_moves(capture, drop);
    EXPECT_EQ(board.pos[BOARD_A]->key(), recomputed_position_key(board, BOARD_A));
    EXPECT_EQ(board.pos[BOARD_B]->key(), recomputed_position_key(board, BOARD_B));

    board.unmake_moves(capture, drop);
    EXPECT_EQ(board.fen(BOARD_A), initialFenA);
    EXPECT_EQ(board.fen(BOARD_B), initialFenB);
    EXPECT_EQ(board.pos[BOARD_A]->key(), recomputed_position_key(board, BOARD_A));
    EXPECT_EQ(board.pos[BOARD_B]->key(), recomputed_position_key(board, BOARD_B));
}

TEST_F(EngineTest, RejectsDropFromEmptyPocketBeforeMutation) {
    Board board;
    board.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3[P] w - - 0 1");
    const Stockfish::Move drop = find_move(board, BOARD_A, "P@a3");
    ASSERT_NE(drop, Stockfish::MOVE_NONE);

    board.remove_from_hand(
        BOARD_A, Stockfish::make_piece(Stockfish::WHITE, Stockfish::PAWN));
    const std::string fenA = board.fen(BOARD_A);
    const std::string fenB = board.fen(BOARD_B);

#ifndef NDEBUG
    EXPECT_THROW(board.make_moves(drop, Stockfish::MOVE_NONE), std::logic_error);
#else
    EXPECT_FALSE(board.is_legal_move(BOARD_A, drop));
#endif
    EXPECT_EQ(board.fen(BOARD_A), fenA);
    EXPECT_EQ(board.fen(BOARD_B), fenB);
    EXPECT_EQ(board.count_in_hand(BOARD_A, Stockfish::WHITE, Stockfish::PAWN), 0);
}

TEST_F(EngineTest, HasAnyLegalMoveMatchesFullGeneration) {
    Board board;
    auto expectMatchesFullGeneration = [&](int boardNum) {
        EXPECT_EQ(
            board.has_any_legal_move(boardNum),
            !board.legal_moves(boardNum).empty());
    };

    // Ordinary positions return on the first legal board move.
    expectMatchesFullGeneration(BOARD_A);
    expectMatchesFullGeneration(BOARD_B);

    // A real pocket piece can establish mobility without board-move generation.
    board.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3[P] w - - 0 1");
    expectMatchesFullGeneration(BOARD_A);

    // Check evasions and positions with no legal move take the fallback path.
    board.set_fen(
        BOARD_A,
        "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4");
    expectMatchesFullGeneration(BOARD_A);

    board.set_fen(BOARD_A, "7k/5K1p/7P/8/8/8/8/8[] b - - 0 1");
    ASSERT_FALSE(board.is_in_check(BOARD_A));
    expectMatchesFullGeneration(BOARD_A);
}

TEST_F(EngineTest, InterleavedGameReplayPreservesPocketKeys) {
    Board board;
    const std::vector<std::string> moves = {
        "1g1h3", "1f7f6", "2a2a4", "1e2e4", "2b8c6", "1e7e6",
        "2a4a5", "1d2d4", "2e7e5", "1b8c6", "2e2e3", "1b1c3",
        "2g8f6", "1f8b4", "2a5a6", "1h3f4", "2d7d5", "1g8e7",
        "2a6b7", "1f4h5", "2c8b7", "1e8g8", "2g1f3", "1P@h6",
        "2f8d6", "1g7h6", "2b1c3", "1c1h6", "2e5e4", "1e7g6",
        "2f3g5", "2e8g8", "2P@f4", "2h7h6", "2g5h3", "2P@g4",
        "2h3g1", "2d5d4", "2c3b5", "2d4e3", "2d2e3", "1P@g7",
        "2d6b4", "1f8f7", "1f1d3", "1P@a3", "1e1g1", "1a3b2",
        "2c1d2", "1e4e5", "2b4d2", "1b2a1q",
    };

    for (const std::string& token : moves) {
        const int boardNum = token[0] - '1';
        const std::string uci = token.substr(1);
        const Stockfish::Move move = find_move(board, boardNum, uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << token;
        board.push_move(boardNum, move);
        EXPECT_EQ(board.pos[BOARD_A]->key(), recomputed_position_key(board, BOARD_A))
            << token << " changed board A key incorrectly";
        EXPECT_EQ(board.pos[BOARD_B]->key(), recomputed_position_key(board, BOARD_B))
            << token << " changed board B key incorrectly";
    }
}

TEST_F(EngineTest, PromotedPieceCaptureGivesPawnAndBoardCopyPreservesPromotedState) {
    Board board;
    board.set(
        "r1bBk2r/pppn1ppp/4p3/3p4/3PB3/P1P1P3/2P2PPP/q~2QK1NR[NPp] w Kkq - 0 10|"
        "r1bq1bnr/ppp1k1pp/8/3pn1N1/5B2/8/PPP1PPPP/RN1QKB1R[Rqbn] b KQ - 1 7");

    // Board copy constructor must preserve ~ on promoted piece
    Board copy(board);
    EXPECT_NE(copy.fen(BOARD_A).find("q~"), std::string::npos);
    EXPECT_EQ(copy.fen(BOARD_A), board.fen(BOARD_A));
    EXPECT_EQ(copy.fen(BOARD_B), board.fen(BOARD_B));

    // Capturing promoted queen on a1 should add a PAWN to partner on Board B, NOT a Queen
    const Stockfish::Move capturePromotedQueen = find_move(board, BOARD_A, "d1a1");
    ASSERT_NE(capturePromotedQueen, Stockfish::MOVE_NONE);

    const int initialPawnsInHandB = board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN);
    const int initialQueensInHandB = board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::QUEEN);

    board.push_move(BOARD_A, capturePromotedQueen);

    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN), initialPawnsInHandB + 1);
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::QUEEN), initialQueensInHandB);

    // Black on Board B had 1 Queen in hand ([Rqbn]). After dropping that 1 Queen,
    // dropping a 2nd Queen must be illegal because capturing q~ gave a Pawn, not a 2nd Queen.
    const Stockfish::Move firstQueenDrop = Stockfish::make_drop(
        Stockfish::SQ_D6, Stockfish::QUEEN, Stockfish::QUEEN);
    EXPECT_TRUE(board.is_legal_move(BOARD_B, firstQueenDrop));
    board.push_move(BOARD_B, firstQueenDrop);
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::QUEEN), 0);
    const Stockfish::Move secondQueenDrop = Stockfish::make_drop(
        Stockfish::SQ_D5, Stockfish::QUEEN, Stockfish::QUEEN);
    EXPECT_FALSE(board.is_legal_move(BOARD_B, secondQueenDrop));

    // Test that the copy behaves identically
    const Stockfish::Move copyCapture = find_move(copy, BOARD_A, "d1a1");
    ASSERT_NE(copyCapture, Stockfish::MOVE_NONE);
    copy.push_move(BOARD_A, copyCapture);
    EXPECT_EQ(copy.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN), initialPawnsInHandB + 1);
    EXPECT_EQ(copy.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::QUEEN), initialQueensInHandB);
    copy.push_move(BOARD_B, firstQueenDrop);
    EXPECT_EQ(copy.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::QUEEN), 0);
    EXPECT_FALSE(copy.is_legal_move(BOARD_B, secondQueenDrop));
}

TEST_F(EngineTest, DoubleSitBackupChangesValuePerspective) {
    Node parent(Stockfish::BLACK);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};
    ASSERT_TRUE(parent.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    JointActionCandidate sit = parent.get_joint_action(0);
    std::vector<TrajectoryEntry> trajectory = {
        TrajectoryEntry(&parent, JointActionCandidate(), 0),
        TrajectoryEntry(child.get(), sit, -1),
    };

    SearchThread searchThread;
    searchThread.backup(trajectory, 0.5f);

    EXPECT_FLOAT_EQ(parent.get_child_q(0), -0.5f);
}

// A drawn leaf is scored with contempt for the verdict team: the root's by
// default, the first node's on a path backed up without a root, and whichever
// team the search names otherwise.
TEST_F(EngineTest, DrawContemptFollowsTheVerdictTeam) {
    const auto backed_up_draw = [](std::optional<Stockfish::Color> verdictTeam, bool rooted) {
        auto parent = std::make_shared<Node>(Stockfish::BLACK);
        std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
        std::vector<float> priors = {1.0f};
        EXPECT_TRUE(parent->try_init_and_expand(
            actions, actions, priors, priors, true, true, false,
            SearchParams::RuntimeConfig{}));
        auto child = parent->get_children().front();
        child->mark_as_draw(1);
        parent->apply_virtual_loss(0);
        std::vector<TrajectoryEntry> trajectory = {
            TrajectoryEntry(parent.get(), JointActionCandidate(), 0),
            TrajectoryEntry(child.get(), JointActionCandidate(), -1),
        };
        SearchParams::RuntimeConfig config;
        config.drawContempt = 0.2f;
        SearchThread searchThread;
        searchThread.set_runtime_config(config);
        if (rooted) {
            searchThread.set_root_node(parent);
        }
        if (verdictTeam) {
            searchThread.set_verdict_team(*verdictTeam);
        }
        searchThread.backup(trajectory, 0.0f);
        const float q = parent->get_child_q(0);
        searchThread.release_tree_references();
        return q;
    };
    const float rootTeam = backed_up_draw(std::nullopt, true);
    EXPECT_NE(rootTeam, 0.0f);
    EXPECT_FLOAT_EQ(backed_up_draw(std::nullopt, false), rootTeam);
    EXPECT_FLOAT_EQ(backed_up_draw(Stockfish::BLACK, true), rootTeam);
    EXPECT_FLOAT_EQ(backed_up_draw(Stockfish::WHITE, true), -rootTeam);
}

TEST_F(EngineTest, CommonBackupPropagatesProvenLeafState) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};
    ASSERT_TRUE(parent.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    child->mark_as_loss(3);
    parent.apply_virtual_loss(0);

    std::vector<TrajectoryEntry> trajectory = {
        TrajectoryEntry(&parent, JointActionCandidate(), 0),
        TrajectoryEntry(child.get(), JointActionCandidate(), -1),
    };
    SearchThread searchThread;
    searchThread.backup(trajectory, 0.25f);

    EXPECT_EQ(parent.get_node_type(), NodeType::WIN);
    EXPECT_EQ(parent.get_end_in_ply(), 4);
    EXPECT_FLOAT_EQ(parent.get_child_q(0), 1.0f);
}

TEST_F(EngineTest, SelectionStopsAtSolvedExpandedNode) {
    auto root = std::make_shared<Node>(Stockfish::WHITE);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};
    ASSERT_TRUE(root->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    root->mark_as_win(4);

    Board board;
    SearchThread searchThread;
    searchThread.set_root_node(root);

    EXPECT_EQ(searchThread.select_and_expand(board, true).leaf, root);
    EXPECT_EQ(root->get_child_visits().front(), 0);
}

TEST_F(EngineTest, CheckmatePrecedesFiftyMoveDraw) {
    Board board;
    board.set_fen(
        BOARD_A,
        "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 100 4");
    board.set_fen(BOARD_B, "4k3/8/8/8/8/8/8/4K3 w - - 0 1");

    ASSERT_TRUE(board.is_draw());
    ASSERT_TRUE(board.is_checkmate(Stockfish::BLACK, false));
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 0),
              TerminalOutcome::LOSS);
}

TEST_F(EngineTest, MatedRootCanRankMovesOnItsPlayablePartnerBoard) {
    Board board;
    board.set(
        "4k3/8/8/8/8/8/5PPP/4r1K1[] w - - 0 1|"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] b KQkq - 0 1");

    ASSERT_TRUE(board.is_checkmate(Stockfish::WHITE, false));
    ASSERT_TRUE(board.legal_moves(BOARD_A).empty());
    ASSERT_FALSE(board.legal_moves(BOARD_B).empty());

    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::WHITE, Stockfish::WHITE, false, 0),
              TerminalOutcome::LOSS);
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::WHITE, Stockfish::WHITE, false, 0,
                  nullptr, false, true),
              TerminalOutcome::NONE);
}

TEST_F(EngineTest, ClassifiesUnavoidableWaitingBoardMateAsLoss) {
    Board board;
    board.set(
        "3q1r1k/1p4b1/p1r2p1p/3p1b1n/1npP1pB1/N1N1Q2P/PPP2PP1/1R3KR1[BPp] w - - 0 1|"
        "5r1k/1p2q1b1/p1r2p1p/3p1b1n/1npP1pB1/N1N4P/PPPQ1PP1/1R3KR1[BPp] w - - 0 1");

    for (const auto& [boardNum, moveUci] :
         std::vector<std::pair<int, std::string>>{{BOARD_B, "g4h5"}, {BOARD_A, "g4h5"}}) {
        std::string uci = moveUci;
        Stockfish::Move move = Stockfish::UCI::to_move(*board.pos[boardNum], uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << moveUci;
        board.push_move(boardNum, move);
    }

    const std::string fenA = board.fen(BOARD_A);
    const std::string fenB = board.fen(BOARD_B);
    const uint64_t hash = board.hash_key(false);
    int endInPly = 0;
    WaitingMateContinuation continuation;
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 2,
                  &endInPly, false, false, &continuation),
              TerminalOutcome::LOSS);
    EXPECT_EQ(endInPly, 3);
    ASSERT_GE(continuation.activeBoard, 0);
    ASSERT_GE(continuation.waitingBoard, 0);
    ASSERT_NE(continuation.matingMove, Stockfish::MOVE_NONE);
    if (continuation.reply != Stockfish::MOVE_NONE) {
        board.push_move(continuation.activeBoard, continuation.reply);
    }
    board.push_move(continuation.waitingBoard, continuation.matingMove);
    EXPECT_TRUE(board.is_checkmate(Stockfish::BLACK, false));
    board.pop_move(continuation.waitingBoard);
    if (continuation.reply != Stockfish::MOVE_NONE) {
        board.pop_move(continuation.activeBoard);
    }
    EXPECT_EQ(board.fen(BOARD_A), fenA);
    EXPECT_EQ(board.fen(BOARD_B), fenB);
    EXPECT_EQ(board.hash_key(false), hash);

    endInPly = 0;
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, true, 2, &endInPly),
              TerminalOutcome::LOSS);
    EXPECT_EQ(endInPly, 3);

    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 0),
              TerminalOutcome::NONE);
}

TEST_F(EngineTest, BlockedWaitingBoardMateIsNotClassifiedAsLoss) {
    Board board;
    board.set(
        "3q1r1k/1p4b1/p1r2p1p/3p1b1n/1npP1pB1/N1N1Q2P/PPP2PP1/1R3KR1[BPp] w - - 0 1|"
        "5r1k/1p2q1b1/p1r2p1p/3p1b1n/1npP1pB1/N1N4P/PPPQ1PP1/1R3KR1[BPp] w - - 0 1");

    for (const auto& [boardNum, moveUci] :
         std::vector<std::pair<int, std::string>>{{BOARD_B, "B@h2"}, {BOARD_A, "g4h5"}}) {
        std::string uci = moveUci;
        Stockfish::Move move = Stockfish::UCI::to_move(*board.pos[boardNum], uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << moveUci;
        board.push_move(boardNum, move);
    }

    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 2),
              TerminalOutcome::NONE);
}

TEST_F(EngineTest, WaitingBoardMateOutrunsActiveBoardMate) {
    Board board;
    board.set(
        "r1bq1b1r/ppp1k1pp/2Bppn2/2B1N3/3Pp3/2N5/PPP2PPP/R1BbK2R[QPBqnn] w - - 0 1"
        "|"
        "r1b1k2r/p4ppp/2p1pP2/3p4/8/4PN2/PPPn1PPP/RN2K2R[Qp] w - - 0 1");

    ASSERT_EQ(board.side_to_move(BOARD_A), Stockfish::WHITE);
    ASSERT_EQ(board.side_to_move(BOARD_B), Stockfish::WHITE);
    ASSERT_TRUE(board.is_legal_move(
        BOARD_A, find_move(board, BOARD_A, "Q@f7")));
    ASSERT_TRUE(board.is_legal_move(
        BOARD_B, find_move(board, BOARD_B, "Q@e7")));

    for (bool rootTeamHasTimeAdvantage : {false, true}) {
        EXPECT_EQ(classify_terminal_position(
                      board, Stockfish::BLACK, Stockfish::BLACK,
                      rootTeamHasTimeAdvantage, 2),
                  TerminalOutcome::LOSS);
    }
}

TEST_F(EngineTest, WaitingBoardMateRequiresSplitTurns) {
    Board board;
    board.set(
        "3q1r1k/1p4b1/p1r2p1p/3p1b1n/1npP1pB1/N1N1Q2P/PPP2PP1/1R3KR1[BPp] w - - 0 1|"
        "5r1k/1p2q1b1/p1r2p1p/3p1b1n/1npP1pB1/N1N4P/PPPQ1PP1/1R3KR1[BPp] w - - 0 1");

    std::string uci = "g4h5";
    Stockfish::Move move = Stockfish::UCI::to_move(*board.pos[BOARD_A], uci);
    ASSERT_NE(move, Stockfish::MOVE_NONE);
    board.push_move(BOARD_A, move);

    ASSERT_EQ(board.side_to_move(BOARD_A), Stockfish::BLACK);
    ASSERT_EQ(board.side_to_move(BOARD_B), Stockfish::WHITE);
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 1),
              TerminalOutcome::NONE);
}

TEST_F(EngineTest, CurrentDrawPrecedesFutureWaitingBoardMate) {
    Board board;
    board.set(
        "3q1r1k/1p4b1/p1r2p1p/3p1b1n/1npP1pB1/N1N1Q2P/PPP2PP1/1R3KR1[BPp] w - - 0 1|"
        "5r1k/1p2q1b1/p1r2p1p/3p1b1n/1npP1pB1/N1N4P/PPPQ1PP1/1R3KR1[BPp] w - - 0 1");

    for (const auto& [boardNum, moveUci] :
         std::vector<std::pair<int, std::string>>{{BOARD_B, "g4h5"}, {BOARD_A, "g4h5"}}) {
        std::string uci = moveUci;
        Stockfish::Move move = Stockfish::UCI::to_move(*board.pos[boardNum], uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << moveUci;
        board.push_move(boardNum, move);
    }

    // Two more occurrences make board A a threefold, the game's own draw;
    // a twofold is not one for the search.
    board.record_position(BOARD_A);
    board.record_position(BOARD_A);
    ASSERT_TRUE(board.is_draw());
    EXPECT_EQ(classify_terminal_position(
                  board, Stockfish::BLACK, Stockfish::BLACK, false, 2),
              TerminalOutcome::DRAW);
}

TEST_F(EngineTest, CancellingCollisionDoesNotCreateAVisit) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};
    ASSERT_TRUE(parent.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    std::vector<TrajectoryEntry> trajectory = {
        TrajectoryEntry(&parent, JointActionCandidate(), 0),
        TrajectoryEntry(child.get(), parent.get_joint_action(0), -1),
    };

    parent.apply_virtual_loss(0);
    Board board;
    SearchThread searchThread;
    searchThread.cancel_virtual_losses(trajectory);

    EXPECT_EQ(parent.get_child_visits()[0], 0);
    EXPECT_EQ(parent.get_visits(), 0);
    EXPECT_FLOAT_EQ(parent.get_child_q(0), SearchParams::Q_INIT);
}

TEST_F(EngineTest, PassProbabilityUsesNetworkLogitWithoutFloor) {
    Board board;
    auto actions = board.legal_moves(BOARD_A);
    actions.push_back(Stockfish::MOVE_NONE);
    std::vector<float> policyOutput(NB_POLICY_VALUES(), 0.0f);
    policyOutput[POLICY_INDEX.at("pass")] = -20.0f;

    const auto probabilities = get_normalized_probability(
        policyOutput.data(), actions, BOARD_A, board);

    ASSERT_EQ(probabilities.size(), actions.size());
    EXPECT_LT(probabilities.back(), 1e-6f);
}

TEST(PolicyTemperatureTest, TemperatureScalesLogitsBeforeSoftmax) {
    // Odds 1:4 at T 1; halving the logits (T 2) gives odds 1:2, and a
    // temperature of 0.5 squares them to 1:16. Illegal moves stay at zero.
    const std::vector<float> logits = {
        0.0f, std::log(4.0f), -std::numeric_limits<float>::infinity()};
    const auto plain = normalize_logits(logits);
    EXPECT_NEAR(plain[0], 0.2f, 1e-6f);
    EXPECT_NEAR(plain[1], 0.8f, 1e-6f);
    const auto flat = normalize_logits(logits, 2.0f);
    EXPECT_NEAR(flat[0], 1.0f / 3.0f, 1e-6f);
    EXPECT_NEAR(flat[1], 2.0f / 3.0f, 1e-6f);
    EXPECT_EQ(flat[2], 0.0f);
    const auto sharp = normalize_logits(logits, 0.5f);
    EXPECT_NEAR(sharp[0], 1.0f / 17.0f, 1e-6f);
    EXPECT_NEAR(sharp[1], 16.0f / 17.0f, 1e-6f);
}

TEST_F(EngineTest, HalfPolicyNormalizationMatchesFloatPolicy) {
    Board board;
    auto actions = board.legal_moves(BOARD_A);
    actions.push_back(Stockfish::MOVE_NONE);
    std::vector<float> floatPolicy(NB_POLICY_VALUES());
    std::vector<__half> halfPolicy(NB_POLICY_VALUES());
    for (size_t index = 0; index < floatPolicy.size(); ++index) {
        floatPolicy[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.25f;
        halfPolicy[index] = __float2half_rn(floatPolicy[index]);
    }

    const auto floatProbabilities = get_normalized_probability(
        floatPolicy.data(), actions, BOARD_A, board);
    const auto halfProbabilities = get_normalized_probability(
        halfPolicy.data(), actions, BOARD_A, board);

    ASSERT_EQ(halfProbabilities.size(), floatProbabilities.size());
    for (size_t index = 0; index < floatProbabilities.size(); ++index) {
        EXPECT_FLOAT_EQ(halfProbabilities[index], floatProbabilities[index]);
    }
}

TEST_F(EngineTest, LowPriorCheckingMoveDoesNotBypassPolicyOrdering) {
    Board board;
    board.set_fen(
        BOARD_A,
        "7k/ppp2rpP/8/4p1qP/3nP1N1/2NP1P2/PPP2K2/3R3R[Qpp] w - - 0 24");

    auto actions = board.legal_moves(BOARD_A);
    actions.push_back(Stockfish::MOVE_NONE);
    std::vector<float> policyOutput(NB_POLICY_VALUES(), -10.0f);
    policyOutput[POLICY_INDEX.at("h1h3")] = 5.0f;
    policyOutput[POLICY_INDEX.at("Q@g8")] = -5.0f;

    auto probabilities = get_normalized_probability(
        policyOutput.data(), actions, BOARD_A, board);
    size_t quietIdx = actions.size();
    size_t checkingIdx = actions.size();
    for (size_t i = 0; i < actions.size(); ++i) {
        std::string move = board.uci_move(BOARD_A, actions[i]);
        if (move == "h1h3") quietIdx = i;
        if (move == "Q@g8") checkingIdx = i;
    }

    ASSERT_LT(quietIdx, actions.size());
    ASSERT_LT(checkingIdx, actions.size());
    ASSERT_TRUE(board.gives_check(BOARD_A, actions[checkingIdx]));
    EXPECT_LT(probabilities[checkingIdx], probabilities[quietIdx]);

    JointCandidateGenerator generator;
    generator.initialize(
        actions, {Stockfish::MOVE_NONE}, probabilities, {1.0f},
        false, true, false);
    JointActionCandidate first = generator.getNext();
    EXPECT_EQ(board.uci_move(BOARD_A, first.moveA), "h1h3");
    EXPECT_FLOAT_EQ(first.priorA, probabilities[quietIdx]);
}

TEST(SearchConfigTest, RuntimeValuesChangeSearchCalculations) {
    EXPECT_NE(SearchParams::get_cpuct(100.0f, 1.0f, 100.0f),
              SearchParams::get_cpuct(100.0f, 3.0f, 100.0f));
}

TEST(SearchConfigTest, DefaultsPreferObjectiveAndSolverProvenResults) {
    SearchParams::RuntimeConfig config;

    EXPECT_FLOAT_EQ(config.drawContempt, 0.0f);
    EXPECT_TRUE(SearchParams::ENABLE_MATE_EARLY_EXIT);
    EXPECT_TRUE(SearchParams::ENABLE_TIME_EXTENSION);
    EXPECT_TRUE(SearchParams::ENABLE_TREE_REUSE);
    EXPECT_TRUE(config.enableTranspositions);
    EXPECT_FALSE(config.enableGumbelRootSearch);
    EXPECT_EQ(config.rootGumbelPoolSize, 2);
    EXPECT_EQ(config.rootGumbelInitialCandidates, 1);
    EXPECT_EQ(config.rootGumbelReplenishment, 1);
    EXPECT_EQ(config.rootGumbelMaxRoundVisits, 2);
    EXPECT_EQ(SearchParams::TT_MAX_SIZE, TranspositionTable::kDefaultMaxCapacity);
}

TEST_F(EngineTest, FastPolicyIndexMatchesMapLookupForAllMoves) {
    Board board;
    board.set("2rq1rk1/pppnb1p1/4p1p1/3pP1pp/4P3/2N1P1B1/PPP2NPP/R2Q1RK1/NN b - - 0 3|r4rk1/ppp2p1p/4bB1p/8/6b1/2P5/P1PB1PPP/R3R1K1/qbbnnppPB w");

    for (int boardNum : {BOARD_A, BOARD_B}) {
        const Stockfish::Color stm = board.side_to_move(boardNum);
        for (Stockfish::Move move : board.legal_moves(boardNum)) {
            std::string uci = board.uci_move(boardNum, move);
            if (uci.size() == 5 && uci.back() == 'q') {
                uci.pop_back();
            }
            std::string policyMove = (stm == Stockfish::BLACK && move != Stockfish::MOVE_NONE)
                ? mirror_move(uci)
                : uci;

            int expectedIndex = POLICY_INDEX.count(policyMove) ? POLICY_INDEX[policyMove] : -1;
            int fastIndex = get_fast_policy_index(move, stm);
            EXPECT_EQ(fastIndex, expectedIndex) << "Mismatch for move " << uci << " (policy " << policyMove << ")";
        }
    }
}

TEST(SearchConfigTest, ProgressiveWideningScheduleIsExplicit) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.rootPwCoefficient = 4.0f;

    // ceil(coefficient * visits^PW_EXPONENT) with the default exponent of 0.3.
    ASSERT_FLOAT_EQ(config.pwExponent, 0.3f);
    EXPECT_EQ(SearchParams::get_allowed_children(
                  1000, config.pwCoefficient, config.pwExponent), 8);
    EXPECT_EQ(SearchParams::get_allowed_children(
                  1000, config.rootPwCoefficient, config.pwExponent), 32);
    EXPECT_EQ(SearchParams::get_allowed_children(
                  10000, config.pwCoefficient, config.pwExponent), 16);
    EXPECT_EQ(SearchParams::get_allowed_children(
                  10000, config.rootPwCoefficient, config.pwExponent), 64);
}

TEST(SearchConfigTest, MovesLeftDiscountingPrefersFastWinAndDistantLoss) {
    const float discount = 0.20f;
    const float fastPlies = 0.05f;   // 5 plies
    const float distantPlies = 0.95f; // 95 plies

    // Positive evaluation (winning): fast win is preferred over distant win
    float winFast = 1.0f * (1.0f - discount * fastPlies);
    float winDistant = 1.0f * (1.0f - discount * distantPlies);
    EXPECT_GT(winFast, winDistant);
    EXPECT_GT(winFast, 0.98f);
    EXPECT_LT(winDistant, 0.82f);

    // Negative evaluation (losing): distant loss (survival) is preferred over fast loss
    float lossFast = -1.0f * (1.0f - discount * fastPlies);
    float lossDistant = -1.0f * (1.0f - discount * distantPlies);
    EXPECT_GT(lossDistant, lossFast); // lossDistant is less negative (closer to 0)
    EXPECT_LT(lossFast, -0.98f);
    EXPECT_GT(lossDistant, -0.82f);
}

TEST(NodeTest, ProgressiveWideningGatesJointActionExpansion) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.pwMassStart = 0.0f;  // the count formula alone
    config.puctWidening = false;
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};
    std::vector<float> priorsA = {0.9f, 0.09f, 0.01f};
    std::vector<float> priorsB = {1.0f};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, actionsB, priorsA, priorsB, false, true, false,
        config));
    ASSERT_EQ(node.get_children().size(), 1U);
    EXPECT_FLOAT_EQ(node.get_child_q(0), SearchParams::Q_INIT);
    EXPECT_FLOAT_EQ(node.get_children().front()->Q(), 0.0f);
    ASSERT_TRUE(node.has_unexpanded_joint_actions());
    EXPECT_FALSE(node.should_expand_new_child(config));

    node.update(0, 1.0f);
    EXPECT_FALSE(node.should_expand_new_child(config));
    node.update(0, 1.0f);
    EXPECT_TRUE(node.should_expand_new_child(config));

    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(
        nullptr, 0, action, config), nullptr);

    EXPECT_TRUE(node.has_unexpanded_joint_actions());
    EXPECT_FALSE(node.should_expand_new_child(config));
}

TEST(NodeTest, PriorMassWideningFollowsPolicyConfidence) {
    // A confident policy covers the mass target with one child; a flat one
    // needs more, up to the cap on the count formula.
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.pwMassStart = 0.35f;
    config.pwMassExponent = 0.175f;
    config.pwMassCap = 2.0f;
    config.puctWidening = false;  // the mass rule alone
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3), Stockfish::Move(4)};
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};

    Node confident(Stockfish::WHITE);
    confident.set_depth(1);
    ASSERT_TRUE(confident.try_init_and_expand(
        actionsA, actionsB, {0.9f, 0.05f, 0.03f, 0.02f}, {1.0f}, false, true, false, config));
    confident.update(0, 0.0f);
    confident.update(0, 0.0f);
    EXPECT_FALSE(confident.should_expand_new_child(config));

    Node flat(Stockfish::WHITE);
    flat.set_depth(1);
    ASSERT_TRUE(flat.try_init_and_expand(
        actionsA, actionsB, {0.25f, 0.25f, 0.25f, 0.25f}, {1.0f}, false, true, false, config));
    flat.update(0, 0.0f);
    EXPECT_TRUE(flat.should_expand_new_child(config));
    JointActionCandidate action;
    ASSERT_NE(flat.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    flat.update(1, 0.0f);
    // Two children cover 0.5, above the target at two visits (~0.46).
    EXPECT_FALSE(flat.should_expand_new_child(config));

    // The cap, 2 x ceil(1 * N^0.3), bounds widening however far the target is.
    config.pwMassStart = 0.99f;
    std::vector<Stockfish::Move> manyA;
    for (int move = 1; move <= 8; ++move) {
        manyA.push_back(Stockfish::Move(move));
    }
    Node capped(Stockfish::WHITE);
    capped.set_depth(1);
    ASSERT_TRUE(capped.try_init_and_expand(
        manyA, actionsB, std::vector<float>(8, 0.125f), {1.0f}, false, true, false, config));
    capped.update(0, 0.0f);
    for (int child = 1; child < 4; ++child) {
        ASSERT_TRUE(capped.should_expand_new_child(config)) << child;
        ASSERT_NE(capped.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        capped.update(child, 0.0f);
    }
    // Four visits allow 2 x ceil(4^0.3) = 4 children; four are expanded.
    ASSERT_TRUE(capped.has_unexpanded_joint_actions());
    EXPECT_FALSE(capped.should_expand_new_child(config));
}

TEST(NodeTest, PuctWideningOpensNextActionWhenItOutscoresVisitedChildren) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 0.001f;  // the count floor allows one child
    config.fpuReduction = 0.0f;
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};

    // A disappointing first child: the second action's U term, 8.5 * 0.3,
    // dwarfs the first child's -0.5 + 8.5 * 0.5 / 9.
    Node weak(Stockfish::WHITE);
    weak.set_depth(1);
    ASSERT_TRUE(weak.try_init_and_expand(
        actionsA, actionsB, {0.5f, 0.3f, 0.2f}, {1.0f}, false, true, false, config));
    for (int visit = 0; visit < 8; ++visit) {
        weak.update(0, -0.5f);
    }
    config.puctWidening = false;
    EXPECT_FALSE(weak.should_expand_new_child(config));
    config.puctWidening = true;
    EXPECT_TRUE(weak.should_expand_new_child(config));

    // Expansion rechecks the decision under its own lock: the first call
    // opens the approved action, and a second worker holding the same stale
    // approval is refused, since the new child has not been visited yet.
    JointActionCandidate action;
    EXPECT_NE(weak.expand_next_joint_child(
        nullptr, 0, action, config, nullptr, false, nullptr, true), nullptr);
    EXPECT_EQ(weak.expand_next_joint_child(
        nullptr, 0, action, config, nullptr, false, nullptr, true), nullptr);
    EXPECT_EQ(weak.get_children().size(), 2U);

    // A confident, winning first child keeps the node narrow.
    config.fpuReduction = 1.0f;
    Node strong(Stockfish::WHITE);
    strong.set_depth(1);
    ASSERT_TRUE(strong.try_init_and_expand(
        actionsA, actionsB, {0.95f, 0.04f, 0.01f}, {1.0f}, false, true, false, config));
    for (int visit = 0; visit < 8; ++visit) {
        strong.update(0, 0.9f);
    }
    EXPECT_FALSE(strong.should_expand_new_child(config));
}

TEST(NodeTest, FactoredFpuValuesNextActionBySharedMoves) {
    // Joint order: (a1,b1) 0.42, (a1,b2) 0.28, (a2,b1) 0.18, then (a2,b2) 0.12.
    // a2 has done well on board A, so (a2,b2) is estimated at
    // Q_A(a2) + Q_B(b2) - Q_mean = 0.5 - 0.5 + 1/6 instead of the pessimistic FPU.
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 0.001f;
    config.fpuReduction = 0.5f;
    config.puctWidening = true;
    const Stockfish::Move a1 = Stockfish::Move(1), a2 = Stockfish::Move(2),
                          b1 = Stockfish::Move(3), b2 = Stockfish::Move(4);
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    ASSERT_TRUE(node.try_init_and_expand(
        {a1, a2}, {b1, b2}, {0.7f, 0.3f}, {0.6f, 0.4f}, false, true, true, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    ASSERT_EQ(action.moveA, a2);
    ASSERT_EQ(action.moveB, b1);
    ASSERT_EQ(node.peek_next_joint_action().moveA, a2);
    ASSERT_EQ(node.peek_next_joint_action().moveB, b2);
    for (int visit = 0; visit < 4; ++visit) {
        node.update(0, -0.5f);
        node.update(1, -0.5f);
        node.update(2, 0.5f);
    }

    // Plain FPU: -0.64 + 10.4 * 0.12 = 0.61 loses to (a2,b1) at 0.87.
    config.factoredFpuVisits = 0.0f;
    EXPECT_FALSE(node.should_expand_new_child(config));
    // Factored: support 1 / (1/4 + 1/4) = 2 gives the estimate 2 / 3 of the
    // weight, so (a2,b2) scores 1.15.
    config.factoredFpuVisits = 1.0f;
    EXPECT_TRUE(node.should_expand_new_child(config));
    // Heavy shrinkage back toward the FPU leaves it unopened.
    config.factoredFpuVisits = 1000.0f;
    EXPECT_FALSE(node.should_expand_new_child(config));
}

TEST(JointCandidateGeneratorTest, LegalMassMatchesEnumerationAcrossSittingRules) {
    const std::vector<Stockfish::Move> actions = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::MOVE_NONE};
    const std::vector<uint8_t> captures = {0, 1, 0};
    const std::vector<float> priorsA = {0.15f, 0.25f, 0.60f};
    const std::vector<float> priorsB = {0.20f, 0.30f, 0.50f};
    for (const auto required : {REQUIRE_MOVE_NONE, REQUIRE_MOVE_BOARD_A, REQUIRE_MOVE_BOARD_B,
                                REQUIRE_MOVE_BOTH}) {
        for (const bool onA : {false, true}) {
            for (const bool onB : {false, true}) {
                for (const bool advantage : {false, true}) {
                    JointCandidateGenerator generator;
                    generator.initialize(actions, actions, priorsA, priorsB,
                                         advantage, onA, onB, captures, captures,
                                         {}, {}, 0, 8, 1.0f, required);
                    const JointActionRules rules{
                        onA, onB, advantage, onA, onB, required};
                    double expected = 0.0;
                    for (size_t a = 0; a < actions.size(); ++a) {
                        for (size_t b = 0; b < actions.size(); ++b) {
                            if (is_joint_action_legal(rules, actions[a], actions[b], captures[a], captures[b])) {
                                expected += priorsA[a] * priorsB[b];
                            }
                        }
                    }
                    EXPECT_NEAR(generator.legal_prior_mass(), expected, 1e-6);
                }
            }
        }
    }
}

TEST(NodeTest, NormalizedMassExcludesIllegalDoubleSitProbability) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.pwMassStart = 0.35f;
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2), Stockfish::MOVE_NONE},
        {Stockfish::MOVE_NONE}, {0.18f, 0.02f, 0.80f}, {1.0f},
        false, true, false, config));
    node.update(0, 0.0f);
    node.update(0, 0.0f);
    EXPECT_TRUE(node.should_expand_new_child(config));
    config.pwMassNormalize = true;
    EXPECT_FALSE(node.should_expand_new_child(config));
}

TEST(NodeTest, RootMassTargetCanOverrideOrInheritInternalTarget) {
    SearchParams::RuntimeConfig config;
    config.pwMassStart = 0.20f;
    config.pwMassExponent = 0.01f;
    Node node(Stockfish::WHITE);
    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2)}, {Stockfish::MOVE_NONE},
        {0.60f, 0.40f}, {1.0f}, false, true, false, config));
    node.update(0, 0.0f);
    EXPECT_FALSE(node.should_expand_new_child(config));
    config.rootPwMassStart = 0.90f;
    EXPECT_TRUE(node.should_expand_new_child(config));
    node.set_depth(1);
    EXPECT_FALSE(node.should_expand_new_child(config));
    node.set_depth(0);
    config.rootPwMassStart = 0.0f;
    EXPECT_TRUE(node.should_expand_new_child(config));
    config.rootPwMassStart = -1.0f;
    EXPECT_FALSE(node.should_expand_new_child(config));
}

TEST(NodeTest, ZeroLegalMassFallsBackToVisitCount) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.pwMassStart = 0.35f;
    config.pwMassNormalize = true;
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2)}, {Stockfish::MOVE_NONE},
        {0.0f, 0.0f}, {1.0f}, false, true, false, config));
    node.update(0, 0.0f);
    node.update(0, 0.0f);
    EXPECT_TRUE(node.should_expand_new_child(config));
}

TEST(JointCandidateGeneratorTest, LearnedResidualPreservesTotalLegalMass) {
    JointCandidateGenerator generator;
    const std::vector<Stockfish::Move> actions = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::MOVE_NONE};
    // Quiet/sit combinations and double sit are illegal. A capture/sit
    // combination remains legal. Learned factors reorder a proper prefix.
    generator.initialize(actions, actions, {0.6f, 0.3f, 0.1f}, {0.5f, 0.3f, 0.2f},
                         false, true, true, {0, 1, 0}, {0, 1, 0},
                         {0.0f, 4.0f, 1.0f}, {0.0f, 1.0f, 2.0f}, 1, 2, 1.0f);
    double generatedMass = 0.0;
    while (generator.hasNext()) {
        generatedMass += generator.getNext().jointPrior;
    }
    EXPECT_NEAR(generator.legal_prior_mass(), 0.81, 1e-6);
    EXPECT_NEAR(generatedMass, generator.legal_prior_mass(), 1e-6);
    // Reinitializing an exhausted generator must replace its cached mass.
    generator.initialize({}, {}, {}, {}, false, false, false);
    EXPECT_FLOAT_EQ(generator.legal_prior_mass(), 0.0f);
}

TEST(JointCandidateGeneratorTest, JointFactorsRescorePrefixAndPreserveFallback) {
    JointCandidateGenerator generator;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    const std::vector<Stockfish::Move> actionsB = {
        Stockfish::Move(3), Stockfish::Move(4)};
    generator.initialize(
        actionsA, actionsB, {0.9f, 0.1f}, {0.9f, 0.1f},
        false, true, true, {}, {},
        {0.0f, 10.0f}, {0.0f, 1.0f}, 1, 2, 1.0f);

    ASSERT_TRUE(generator.hasNext());
    const JointActionCandidate first = generator.getNext();
    EXPECT_EQ(first.moveA, actionsA[1]);
    EXPECT_EQ(first.moveB, actionsB[1]);

    std::set<std::pair<uint32_t, uint32_t>> generated;
    generated.emplace(
        static_cast<uint32_t>(first.moveA),
        static_cast<uint32_t>(first.moveB));
    while (generator.hasNext()) {
        const JointActionCandidate candidate = generator.getNext();
        generated.emplace(
            static_cast<uint32_t>(candidate.moveA),
            static_cast<uint32_t>(candidate.moveB));
    }
    EXPECT_EQ(generated.size(), 4U);
}

TEST(JointCandidateGeneratorTest, JointPoolMergesWithHigherPriorityFallback) {
    JointCandidateGenerator generator;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2),
        Stockfish::Move(3), Stockfish::Move(4)};
    const std::vector<Stockfish::Move> actionsB = {
        Stockfish::Move(5), Stockfish::Move(6), Stockfish::Move(7)};
    const std::vector<float> priorsA = {0.4f, 0.3f, 0.2f, 0.1f};
    const std::vector<float> priorsB = {0.7f, 0.2f, 0.1f};
    const std::vector<float> factorsA(actionsA.size(), 0.0f);
    const std::vector<float> factorsB(actionsB.size(), 0.0f);
    generator.initialize(
        actionsA, actionsB, priorsA, priorsB,
        false, true, true, {}, {}, factorsA, factorsB, 1, 2, 1.0f);

    const JointActionCandidate first = generator.getNext();
    EXPECT_EQ(first.moveA, actionsA[0]);
    EXPECT_EQ(first.moveB, actionsB[0]);
    EXPECT_FLOAT_EQ(first.expansionPriority, 0.28f);

    const JointActionCandidate second = generator.getNext();
    EXPECT_EQ(second.moveA, actionsA[1]);
    EXPECT_EQ(second.moveB, actionsB[0]);
    EXPECT_FLOAT_EQ(second.expansionPriority, 0.21f);

    // This pair is outside the learned top-2 x top-2 pool, but its
    // factorized prior exceeds every remaining learned-pool candidate.
    const JointActionCandidate fallback = generator.peekNext();
    EXPECT_EQ(fallback.moveA, actionsA[2]);
    EXPECT_EQ(fallback.moveB, actionsB[0]);
    EXPECT_FLOAT_EQ(fallback.expansionPriority, 0.14f);
    const JointActionCandidate third = generator.getNext();
    EXPECT_EQ(third.moveA, fallback.moveA);
    EXPECT_EQ(third.moveB, fallback.moveB);

    std::set<std::pair<uint32_t, uint32_t>> generated = {{
        static_cast<uint32_t>(first.moveA),
        static_cast<uint32_t>(first.moveB)}, {
        static_cast<uint32_t>(second.moveA),
        static_cast<uint32_t>(second.moveB)}, {
        static_cast<uint32_t>(third.moveA),
        static_cast<uint32_t>(third.moveB)}};
    while (generator.hasNext()) {
        const JointActionCandidate candidate = generator.getNext();
        generated.emplace(
            static_cast<uint32_t>(candidate.moveA),
            static_cast<uint32_t>(candidate.moveB));
    }
    EXPECT_EQ(generated.size(), actionsA.size() * actionsB.size());
}

TEST(JointCandidateGeneratorTest, RepreparingLargerPoolPreservesExpandedIndices) {
    JointCandidateGenerator generator;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    const std::vector<Stockfish::Move> actionsB = {
        Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6)};
    const std::vector<float> priors = {0.6f, 0.3f, 0.1f};
    const std::vector<float> factorsA = {0.0f, 0.0f, 10.0f};
    const std::vector<float> factorsB = {0.0f, 0.0f, 1.0f};
    generator.initialize(
        actionsA, actionsB, priors, priors,
        false, true, true, {}, {}, factorsA, factorsB, 1, 1, 1.0f);

    const JointActionCandidate first = generator.getNext();
    ASSERT_EQ(first.moveA, actionsA[0]);
    ASSERT_EQ(first.moveB, actionsB[0]);
    const std::vector<float> promotedPriors =
        generator.reprepareJointPolicyPool(3, 1.0f);

    ASSERT_EQ(promotedPriors.size(), 1U);
    EXPECT_FLOAT_EQ(
        promotedPriors[0], generator.getGenerated(0).jointPrior);
    EXPECT_NE(promotedPriors[0], first.jointPrior);
    const JointActionCandidate promotedNext = generator.peekNext();
    EXPECT_EQ(promotedNext.moveA, actionsA[2]);
    EXPECT_EQ(promotedNext.moveB, actionsB[2]);

    std::set<std::pair<uint32_t, uint32_t>> generated = {{
        static_cast<uint32_t>(first.moveA),
        static_cast<uint32_t>(first.moveB)}};
    const JointActionCandidate second = generator.getNext();
    generated.emplace(
        static_cast<uint32_t>(second.moveA),
        static_cast<uint32_t>(second.moveB));
    generator.reprepareJointPolicyPool(3, 1.0f);
    while (generator.hasNext()) {
        const JointActionCandidate candidate = generator.getNext();
        generated.emplace(
            static_cast<uint32_t>(candidate.moveA),
            static_cast<uint32_t>(candidate.moveB));
    }
    EXPECT_EQ(generated.size(), 9U);
}

TEST(NodeTest, ReusedRootRebuildsJointPolicyPool) {
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;
    config.jointPolicyTopK = 1;
    config.rootJointPolicyTopK = 3;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    const std::vector<Stockfish::Move> actionsB = {
        Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6)};
    const std::vector<float> priors = {0.6f, 0.3f, 0.1f};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, actionsB, priors, priors, false, true, true, config,
        {}, {}, {0.0f, 0.0f, 10.0f}, {0.0f, 0.0f, 1.0f}, 1));
    const JointActionCandidate originalChild = node.get_joint_action(0);
    ASSERT_EQ(originalChild.moveA, actionsA[0]);
    ASSERT_EQ(originalChild.moveB, actionsB[0]);

    node.set_depth(0);
    node.configure_root_search(config);

    const JointActionCandidate rescoredChild = node.get_joint_action(0);
    EXPECT_EQ(rescoredChild.moveA, originalChild.moveA);
    EXPECT_EQ(rescoredChild.moveB, originalChild.moveB);
    EXPECT_NE(rescoredChild.jointPrior, originalChild.jointPrior);
    const JointActionCandidate promotedNext = node.peek_next_joint_action();
    EXPECT_EQ(promotedNext.moveA, actionsA[2]);
    EXPECT_EQ(promotedNext.moveB, actionsB[2]);
}

TEST(NodeTest, RootProgressiveWideningExploresMoreCandidates) {
    SearchParams::RuntimeConfig config;
    config.pwCoefficient = 1.0f;
    config.rootPwCoefficient = 4.0f;
    EXPECT_GT(SearchParams::get_allowed_children(
                  10000, config.rootPwCoefficient, config.pwExponent),
              SearchParams::get_allowed_children(
                  10000, config.pwCoefficient, config.pwExponent));
}

TEST(NodeTest, RootVisitsGeneratedChildBeforeWidening) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.pwMassStart = 0.0f;  // the count formula alone
    config.puctWidening = false;
    config.enableGumbelRootSearch = false;
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, actionsB, {0.8f, 0.15f, 0.05f}, {1.0f}, false, true, false,
        config));
    ASSERT_EQ(node.get_children().size(), 1U);
    EXPECT_FALSE(node.should_expand_new_child(config));

    node.update(0, 0.25f);

    EXPECT_TRUE(node.should_expand_new_child(config));
}

TEST(NodeTest, InFlightVisitAllowsBatchToWiden) {
    SearchParams::RuntimeConfig config;
    config.pwMassStart = 0.0f;  // the count formula alone
    config.puctWidening = false;
    Node node(Stockfish::WHITE);
    node.set_depth(1);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.8f, 0.15f, 0.05f}, {1.0f},
        false, true, false, config));
    node.update_terminal(0.0f);
    EXPECT_FALSE(node.should_expand_new_child(config));

    node.apply_virtual_loss(0);
    EXPECT_TRUE(node.should_expand_new_child(config));
    node.remove_virtual_loss(0);
}

TEST(NodeTest, AtomicVirtualLossDivertsNextSelection) {
    Node node(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.5f, 0.5f}, {1.0f},
        false, true, false, config));
    node.update(0, 0.0f);

    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    Node::ChildSelection firstSelection =
        node.select_child_and_apply_virtual_loss(config);
    Node::ChildSelection secondSelection =
        node.select_child_and_apply_virtual_loss(config);
    auto& [firstChild, firstIdx, firstReserved, firstPending] = firstSelection;
    auto& [secondChild, secondIdx, secondReserved, secondPending] = secondSelection;
    ASSERT_NE(firstChild, nullptr);
    ASSERT_NE(secondChild, nullptr);
    // Which child goes first depends on CPUCT against the first-play
    // urgency of the unvisited sibling; the virtual loss must send the
    // second selection to the other one either way.
    EXPECT_NE(firstIdx, secondIdx);
    EXPECT_TRUE(firstIdx == 0 || firstIdx == 1);
    EXPECT_TRUE(secondIdx == 0 || secondIdx == 1);
    EXPECT_TRUE(firstReserved);
    EXPECT_TRUE(secondReserved);
    EXPECT_EQ(firstPending, nullptr);
    EXPECT_EQ(secondPending, nullptr);

    node.remove_virtual_loss(firstIdx);
    node.remove_virtual_loss(secondIdx);
    firstChild->release_evaluation_reservation();
    secondChild->release_evaluation_reservation();
}

TEST(NodeTest, PendingEvaluationDivertsSelectionToAvailableSibling) {
    Node node(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    auto children = node.get_children();
    ASSERT_TRUE(children[0]->try_reserve_evaluation());

    auto [selectedChild, selectedIdx, evaluationReserved, pendingEvaluation] =
        node.select_child_and_apply_virtual_loss(config);
    EXPECT_EQ(selectedChild, children[1]);
    EXPECT_EQ(selectedIdx, 1);
    EXPECT_TRUE(evaluationReserved);
    EXPECT_EQ(pendingEvaluation, nullptr);

    node.remove_virtual_loss(selectedIdx);
    selectedChild->release_evaluation_reservation();
    children[0]->release_evaluation_reservation();
}

TEST(NodeTest, BlockedBatchLeafDivertsSelectionToAvailableSibling) {
    Node node(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    const auto children = node.get_children();
    const std::unordered_set<const Node*> blocked = {children[0].get()};
    auto [selectedChild, selectedIdx, evaluationReserved, pendingEvaluation] =
        node.select_child_and_apply_virtual_loss(config, &blocked);

    EXPECT_EQ(selectedChild, children[1]);
    EXPECT_EQ(selectedIdx, 1);
    EXPECT_TRUE(evaluationReserved);
    EXPECT_EQ(pendingEvaluation, nullptr);

    node.remove_virtual_loss(selectedIdx);
    selectedChild->release_evaluation_reservation();
}

TEST(NodeTest, SelectionWaitsWhenEveryChildEvaluationIsPending) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;

    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1)}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        false, true, false, config));
    auto children = node.get_children();
    ASSERT_TRUE(children[0]->try_reserve_evaluation());

    auto [selectedChild, selectedIdx, evaluationReserved, pendingEvaluation] =
        node.select_child_and_apply_virtual_loss(config);
    EXPECT_EQ(selectedChild, nullptr);
    EXPECT_EQ(selectedIdx, -1);
    EXPECT_FALSE(evaluationReserved);
    EXPECT_EQ(pendingEvaluation, children[0]);

    children[0]->release_evaluation_reservation();
}

TEST(NodeTest, DynamicFpuBoostsUnvisitedChildInWinningParent) {
    Node node(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;
    config.enableDynamicFpu = true;
    config.enableGumbelRootSearch = false;
    config.fpuReduction = 0.5f;

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.6f, 0.4f}, {1.0f},
        false, true, false, config));
    // Parent is strongly winning: +0.9
    node.update(0, 0.9f);

    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    // With dynamic FPU (parentQ=0.9, fpuReduction=0.5, visitedPolicy=0.6),
    // unvisited child 1 has FPU Q = 0.9 - 0.5 * sqrt(0.6) = ~0.51 > -1.0.
    auto selection = node.select_child_and_apply_virtual_loss(config);
    EXPECT_NE(selection.child, nullptr);
    EXPECT_TRUE(selection.hasEvaluationReservation);
    node.remove_virtual_loss(selection.childIdx);
    selection.child->release_evaluation_reservation();
}

TEST(NodeTest, DynamicFpuIsInvariantToParentValueOffset) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableDynamicFpu = true;
    config.enableGumbelRootSearch = false;
    config.fpuReduction = 1.0f;
    config.cpuctInit = 0.0f;
    config.cpuctBase = 1.0e20f;

    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2)},
        {Stockfish::MOVE_NONE}, {0.1f, 0.9f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    // Offset the parent and its visited edge to -1. An absolute [-1, 1]
    // clamp would flatten the unvisited edge to -1 too and select it by index.
    node.update(1, -1.0f);
    Node::ChildSelection selection =
        node.select_child_and_apply_virtual_loss(config);
    EXPECT_EQ(selection.childIdx, 1);
    if (selection.hasEvaluationReservation) {
        selection.child->release_evaluation_reservation();
    }
    node.remove_virtual_loss(selection.childIdx);
}

TEST(NodeTest, OrdinaryPuctFindsBestUnvisitedPriorAfterGumbelExpansion) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = true;
    config.rootGumbelPoolSize = 8;
    config.rootGumbelInitialCandidates = 8;
    config.rootNoiseSeed = 17;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3),
        Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6),
        Stockfish::Move(7), Stockfish::Move(8)};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE},
        {0.130f, 0.129f, 0.128f, 0.127f,
         0.124f, 0.123f, 0.120f, 0.119f},
        {1.0f}, false, true, false, config));
    JointActionCandidate action;
    while (node.get_num_generated() < actionsA.size()) {
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config),
                  nullptr);
    }

    int expectedIdx = -1;
    float highestPrior = -1.0f;
    for (size_t index = 0; index < node.get_num_generated(); ++index) {
        const float prior = node.get_joint_action(static_cast<int>(index)).jointPrior;
        if (prior > highestPrior) {
            highestPrior = prior;
            expectedIdx = static_cast<int>(index);
        }
    }
    ASSERT_NE(expectedIdx, 0);  // The Gumbel pool actually reordered this seed.

    config.enableGumbelRootSearch = false;
    node.configure_root_search(config);
    node.update_terminal(0.0f);  // Give the PUCT exploration term a nonzero N.
    Node::ChildSelection selection =
        node.select_child_and_apply_virtual_loss(config);
    EXPECT_EQ(selection.childIdx, expectedIdx);
    if (selection.hasEvaluationReservation) {
        selection.child->release_evaluation_reservation();
    }
    node.remove_virtual_loss(selection.childIdx);
}

TEST(NodeTest, GumbelRootBalancesCandidatesBeforeSequentialHalving) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = true;
    config.rootGumbelPoolSize = 8;
    config.rootGumbelInitialCandidates = 4;
    config.rootGumbelReplenishment = 2;
    config.rootGumbelMaxRoundVisits = 4;
    config.rootNoiseSeed = 17;
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3),
        Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6),
        Stockfish::Move(7), Stockfish::Move(8)};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE},
        {0.30f, 0.20f, 0.15f, 0.12f, 0.09f, 0.06f, 0.05f, 0.03f},
        {1.0f}, false, true, false, config));
    while (node.get_children().size() < 4U) {
        JointActionCandidate action;
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    }
    EXPECT_FALSE(node.should_expand_new_child(config));

    auto completeSimulation = [&](float value) {
        Node::ChildSelection selection =
            node.select_child_and_apply_virtual_loss(config);
        EXPECT_NE(selection.child, nullptr);
        if (!selection.child) {
            return -1;
        }
        if (selection.hasEvaluationReservation) {
            selection.child->release_evaluation_reservation();
        }
        node.update_and_remove_virtual_loss(selection.childIdx, value);
        return selection.childIdx;
    };

    std::unordered_set<int> firstRound;
    for (int simulation = 0; simulation < 4; ++simulation) {
        firstRound.insert(completeSimulation(0.0f));
    }
    EXPECT_EQ(firstRound.size(), 4U);

    std::unordered_set<int> secondRound;
    for (int simulation = 0; simulation < 4; ++simulation) {
        secondRound.insert(completeSimulation(0.25f));
    }
    EXPECT_EQ(secondRound.size(), 2U);
}

TEST(NodeTest, GumbelRootProgressivelyReplenishesAfterFinalist) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = true;
    config.rootGumbelPoolSize = 6;
    config.rootGumbelInitialCandidates = 2;
    config.rootGumbelReplenishment = 1;
    config.rootGumbelMaxRoundVisits = 1;
    config.rootNoiseSeed = 23;

    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3),
         Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6)},
        {Stockfish::MOVE_NONE},
        {0.30f, 0.24f, 0.18f, 0.12f, 0.09f, 0.07f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    auto completeSimulation = [&]() {
        Node::ChildSelection selection =
            node.select_child_and_apply_virtual_loss(config);
        ASSERT_NE(selection.child, nullptr);
        if (selection.hasEvaluationReservation) {
            selection.child->release_evaluation_reservation();
        }
        node.update_and_remove_virtual_loss(selection.childIdx, 0.0f);
    };
    completeSimulation();
    completeSimulation();
    completeSimulation();

    const Node::ChildSelection replenishSignal =
        node.select_child_and_apply_virtual_loss(config);
    EXPECT_EQ(replenishSignal.child, nullptr);
    EXPECT_TRUE(node.should_expand_new_child(config));

    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    EXPECT_EQ(node.get_children().size(), 3U);
}

TEST(NodeTest, GumbelRootEliminatesSolverProvenLosingAction) {
    Node node(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = true;
    config.rootGumbelPoolSize = 4;
    config.rootGumbelInitialCandidates = 2;
    config.rootNoiseSeed = 31;

    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2),
         Stockfish::Move(3), Stockfish::Move(4)},
        {Stockfish::MOVE_NONE}, {0.4f, 0.3f, 0.2f, 0.1f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    const auto children = node.get_children();
    children[0]->mark_as_win(3);

    Node::ChildSelection selection =
        node.select_child_and_apply_virtual_loss(config);
    ASSERT_NE(selection.child, nullptr);
    EXPECT_EQ(selection.child, children[1]);
    if (selection.hasEvaluationReservation) {
        selection.child->release_evaluation_reservation();
    }
    node.remove_virtual_loss(selection.childIdx);
}

TEST(NodeTest, GumbelRootReconfiguresReusedSubtree) {
    Node node(Stockfish::WHITE);
    node.set_depth(2);
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = true;
    config.rootGumbelPoolSize = 6;
    config.rootGumbelInitialCandidates = 2;
    config.rootNoiseSeed = 47;

    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3),
         Stockfish::Move(4), Stockfish::Move(5), Stockfish::Move(6)},
        {Stockfish::MOVE_NONE},
        {0.30f, 0.24f, 0.18f, 0.12f, 0.09f, 0.07f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);

    node.set_depth(0);
    node.configure_root_search(config);
    EXPECT_FALSE(node.should_expand_new_child(config));

    std::unordered_set<int> selected;
    for (int simulation = 0; simulation < 2; ++simulation) {
        Node::ChildSelection choice =
            node.select_child_and_apply_virtual_loss(config);
        ASSERT_NE(choice.child, nullptr);
        selected.insert(choice.childIdx);
        if (choice.hasEvaluationReservation) {
            choice.child->release_evaluation_reservation();
        }
        node.update_and_remove_virtual_loss(choice.childIdx, 0.0f);
    }
    EXPECT_EQ(selected.size(), 2U);
}

TEST(NodeTest, ConcurrentExpansionReturnsMatchingActionIndex) {
    Node node(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA;
    std::vector<float> priorsA;
    for (int i = 1; i <= 64; ++i) {
        actionsA.push_back(Stockfish::Move(i));
        priorsA.push_back(static_cast<float>(65 - i));
    }
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};
    std::vector<float> priorsB = {1.0f};

    ASSERT_TRUE(node.try_init_and_expand(
        actionsA, actionsB, priorsA, priorsB, false, true, false,
        SearchParams::RuntimeConfig{}));

    std::mutex resultsMutex;
    std::vector<std::pair<int, Stockfish::Move>> results;
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) {
        workers.emplace_back([&]() {
            while (node.has_unexpanded_joint_actions()) {
                JointActionCandidate action;
                int childIdx = -1;
                auto child = node.expand_next_joint_child(
                    nullptr, 0, action, SearchParams::RuntimeConfig{}, &childIdx);
                if (child) {
                    std::lock_guard<std::mutex> guard(resultsMutex);
                    results.emplace_back(childIdx, action.moveA);
                }
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }

    ASSERT_EQ(results.size(), actionsA.size() - 1);
    for (const auto& [childIdx, move] : results) {
        EXPECT_EQ(node.get_joint_action(childIdx).moveA, move);
    }
}

TEST(NodeTest, TranspositionEdgeUsesParentPerspectiveWithoutInheritedVisits) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        static_cast<Stockfish::Move>(1), static_cast<Stockfish::Move>(2)};
    std::vector<Stockfish::Move> actionsB = {Stockfish::MOVE_NONE};
    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, actionsB, {0.75f, 0.25f}, {1.0f}, false, true, false,
        SearchParams::RuntimeConfig{}));

    parent.update_terminal(1.0f);
    parent.update_terminal(1.0f);

    auto existing = std::make_shared<Node>(Stockfish::BLACK);
    existing->set_value(0.75f);
    JointActionCandidate action;
    int childIdx = -1;
    ASSERT_NE(parent.expand_next_joint_child(
        existing, 123, action, SearchParams::RuntimeConfig{}, &childIdx), nullptr);

    EXPECT_FLOAT_EQ(parent.get_child_q(childIdx), -0.75f);
    EXPECT_EQ(parent.get_child_visits()[childIdx], 1);
}

TEST_F(EngineTest, ReservedCanonicalExpansionRestoresBoardAndEdgeState) {
    Board board;
    const uint64_t initialHash = board.hash_key(false);
    const std::string initialFenA = board.fen(BOARD_A);
    const std::string initialFenB = board.fen(BOARD_B);
    const auto legalMoves = board.legal_moves(BOARD_A);
    ASSERT_GE(legalMoves.size(), 2U);

    auto root = std::make_shared<Node>(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.pwMassStart = 0.0f;  // the count formula alone
    config.puctWidening = false;
    config.enableTranspositions = true;
    ASSERT_TRUE(root->try_init_and_expand(
        {legalMoves[0], legalMoves[1]}, {Stockfish::MOVE_NONE},
        {0.9f, 0.1f}, {1.0f}, false, true, false, config));
    root->update(0, 0.0f);

    const JointActionCandidate action = root->peek_next_joint_action();
    board.make_moves(action.moveA, action.moveB);
    const uint64_t childHash = board.search_hash_key(Stockfish::BLACK, true);
    board.unmake_moves(action.moveA, action.moveB);

    auto canonical = std::make_shared<Node>(Stockfish::BLACK, childHash);
    ASSERT_TRUE(canonical->try_reserve_evaluation());
    TranspositionTable table;
    ASSERT_EQ(table.insertOrGet(childHash, canonical), canonical);

    SearchThread searchThread;
    searchThread.set_root_node(root);
    searchThread.set_runtime_config(config);
    searchThread.set_transposition_table(&table);
    const LeafSelection selection = searchThread.select_and_expand(board, false);

    EXPECT_EQ(selection.leaf, nullptr);
    EXPECT_EQ(selection.pendingEvaluation, canonical);
    EXPECT_EQ(board.hash_key(false), initialHash);
    EXPECT_EQ(board.fen(BOARD_A), initialFenA);
    EXPECT_EQ(board.fen(BOARD_B), initialFenB);
    ASSERT_EQ(root->get_children().size(), 2U);
    EXPECT_EQ(root->get_children()[1], canonical);
    EXPECT_EQ(root->get_child_visits()[1], 0);

    canonical->release_evaluation_reservation();
}

TEST_F(EngineTest, InitialGeneratedChildUsesCanonicalTransposition) {
    Board board;
    const auto legalMoves = board.legal_moves(BOARD_A);
    ASSERT_FALSE(legalMoves.empty());

    auto root = std::make_shared<Node>(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableTranspositions = true;
    ASSERT_TRUE(root->try_init_and_expand(
        {legalMoves[0]}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        false, true, false, config));
    const JointActionCandidate action = root->get_joint_action(0);

    board.make_moves(action.moveA, action.moveB);
    const uint64_t childHash = board.search_hash_key(Stockfish::BLACK, true);
    board.unmake_moves(action.moveA, action.moveB);

    auto canonical = std::make_shared<Node>(Stockfish::BLACK, childHash);
    TranspositionTable table;
    ASSERT_EQ(table.insertOrGet(childHash, canonical), canonical);

    SearchThread searchThread;
    searchThread.set_root_node(root);
    searchThread.set_runtime_config(config);
    searchThread.set_transposition_table(&table);
    const LeafSelection selection = searchThread.select_and_expand(board, false);

    EXPECT_EQ(selection.leaf, canonical);
    EXPECT_TRUE(selection.hasEvaluationReservation);
    EXPECT_EQ(selection.pendingEvaluation, nullptr);
    EXPECT_EQ(root->get_children()[0], canonical);
    EXPECT_EQ(board.search_hash_key(Stockfish::BLACK, true), childHash);
    EXPECT_EQ(table.getHits(), 1U);

    root->remove_virtual_loss(0);
    canonical->release_evaluation_reservation();
    board.unmake_moves(action.moveA, action.moveB);
}

TEST_F(EngineTest, BlockedCanonicalLeafIsExcludedAndReservationIsReleased) {
    Board board;
    const uint64_t initialHash = board.hash_key(false);
    const auto legalMoves = board.legal_moves(BOARD_A);
    ASSERT_FALSE(legalMoves.empty());

    auto root = std::make_shared<Node>(Stockfish::WHITE);
    SearchParams::RuntimeConfig config;
    config.enableTranspositions = true;
    ASSERT_TRUE(root->try_init_and_expand(
        {legalMoves[0]}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        false, true, false, config));
    const JointActionCandidate action = root->get_joint_action(0);

    board.make_moves(action.moveA, action.moveB);
    const uint64_t childHash = board.search_hash_key(Stockfish::BLACK, true);
    board.unmake_moves(action.moveA, action.moveB);

    auto canonical = std::make_shared<Node>(Stockfish::BLACK, childHash);
    TranspositionTable table;
    ASSERT_EQ(table.insertOrGet(childHash, canonical), canonical);
    const std::unordered_set<const Node*> blocked = {canonical.get()};

    SearchThread searchThread;
    searchThread.set_root_node(root);
    searchThread.set_runtime_config(config);
    searchThread.set_transposition_table(&table);
    const LeafSelection collision = searchThread.select_and_expand(
        board, false, &blocked);

    EXPECT_EQ(collision.leaf, nullptr);
    EXPECT_EQ(collision.pendingEvaluation, nullptr);
    EXPECT_EQ(collision.exhaustedSubtree, canonical);
    EXPECT_FALSE(canonical->is_evaluation_pending());
    EXPECT_EQ(board.hash_key(false), initialHash);
    EXPECT_EQ(root->get_children()[0], canonical);

    const LeafSelection exhausted = searchThread.select_and_expand(
        board, false, &blocked);
    EXPECT_EQ(exhausted.leaf, nullptr);
    EXPECT_EQ(exhausted.exhaustedSubtree, root);
    EXPECT_EQ(board.hash_key(false), initialHash);
}

TEST(NodeTest, EvaluationReservationIsExclusiveUntilReleased) {
    Node node(Stockfish::WHITE);

    EXPECT_TRUE(node.try_reserve_evaluation());
    EXPECT_FALSE(node.try_reserve_evaluation());

    node.release_evaluation_reservation();
    EXPECT_TRUE(node.try_reserve_evaluation());
    node.release_evaluation_reservation();
}

TEST(NodeTest, PendingEvaluationRetainsReplacedChild) {
    Node parent(Stockfish::WHITE);
    ASSERT_TRUE(parent.try_init_and_expand(
        {Stockfish::Move(1)}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        false, true, false, SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    ASSERT_TRUE(child->try_reserve_evaluation());

    auto selection = parent.select_child_and_apply_virtual_loss();
    ASSERT_EQ(selection.child, nullptr);
    ASSERT_EQ(selection.pendingEvaluation, child);

    std::weak_ptr<Node> childLifetime = child;
    parent.replace_child(0, std::make_shared<Node>(Stockfish::BLACK));
    child.reset();
    EXPECT_FALSE(childLifetime.expired());

    selection.pendingEvaluation->release_evaluation_reservation();
    selection.pendingEvaluation.reset();
    EXPECT_TRUE(childLifetime.expired());
}

TEST(NodeTest, QAveragesOnlyRealVisits) {
    Node node(Stockfish::WHITE);

    node.update_terminal(0.8f);
    EXPECT_FLOAT_EQ(node.Q(), 0.8f);

    node.update_terminal(0.2f);
    EXPECT_FLOAT_EQ(node.Q(), 0.5f);
}

TEST(NodeTest, SolvedQIsExactBeforeBackup) {
    Node winning(Stockfish::WHITE);
    Node losing(Stockfish::WHITE);
    Node drawn(Stockfish::WHITE);

    winning.mark_as_win(1);
    losing.mark_as_loss(1);
    drawn.mark_as_draw(1);

    EXPECT_FLOAT_EQ(winning.Q(), 1.0f);
    EXPECT_FLOAT_EQ(losing.Q(), -1.0f);
    EXPECT_FLOAT_EQ(drawn.Q(), 0.0f);
}

TEST(MctsSolverTest, PropagatesMateAtArbitraryDepth) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};

    ASSERT_TRUE(parent.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    child->mark_as_loss(7);
    parent.init_child_node_types();

    EXPECT_TRUE(parent.update_child_node_type(0, child->get_node_type()));
    EXPECT_EQ(parent.get_node_type(), NodeType::WIN);
    EXPECT_EQ(parent.get_end_in_ply(), 8);
}

TEST(MctsSolverTest, PropagatesDrawAfterAllMovesAreSolved) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    std::vector<float> priors = {1.0f};

    ASSERT_TRUE(parent.try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto child = parent.get_children().front();
    child->mark_as_draw(1);
    parent.init_child_node_types();

    EXPECT_TRUE(parent.update_child_node_type(0, child->get_node_type()));
    EXPECT_EQ(parent.get_node_type(), NodeType::DRAW);
}

TEST(MctsSolverTest, LaterMateInOneReplacesTheFirstProvenWin) {
    SearchParams::RuntimeConfig config;
    auto root = std::make_shared<Node>(Stockfish::WHITE);
    ASSERT_TRUE(root->try_init_and_expand(
        {static_cast<Stockfish::Move>(1), static_cast<Stockfish::Move>(2)},
        {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));
    JointActionCandidate expanded;
    ASSERT_NE(root->expand_next_joint_child(nullptr, 0, expanded, config), nullptr);
    ASSERT_EQ(root->get_num_generated(), 2U);

    // The more popular edge proves a longer mate first. A worker still in
    // flight subsequently finds mate in one on the other edge.
    root->update(0, 1.0f);
    root->get_child(0)->mark_as_loss(6);
    ASSERT_EQ(root->get_node_type(), NodeType::WIN);
    ASSERT_EQ(root->get_end_in_ply(), 7);
    root->get_child(1)->mark_as_loss(0);

    EXPECT_EQ(root->get_best_move_idx_with_q_weight(), 1);
    EXPECT_EQ(root->get_end_in_ply(), 1);
    EXPECT_FALSE(root->update_child_node_type(1, NodeType::LOSS));
    EXPECT_EQ(root->get_end_in_ply(), 1);
}

TEST(MctsSolverTest, ShorterMateUpdatesEverySolvedAncestor) {
    SearchParams::RuntimeConfig config;
    auto parent = std::make_shared<Node>(Stockfish::BLACK);
    auto root = std::make_shared<Node>(Stockfish::WHITE);
    ASSERT_TRUE(parent->try_init_and_expand(
        {static_cast<Stockfish::Move>(3)}, {Stockfish::MOVE_NONE},
        {1.0f}, {1.0f}, false, true, false, config));
    ASSERT_TRUE(root->try_init_and_expand(
        {static_cast<Stockfish::Move>(1), static_cast<Stockfish::Move>(2)},
        {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));
    JointActionCandidate expanded;
    ASSERT_NE(root->expand_next_joint_child(nullptr, 0, expanded, config), nullptr);
    parent->replace_child(0, root);
    root->get_child(0)->mark_as_loss(6);
    ASSERT_EQ(parent->get_node_type(), NodeType::LOSS);
    ASSERT_EQ(parent->get_end_in_ply(), 8);

    root->get_child(1)->mark_as_loss(0);
    EXPECT_EQ(parent->get_node_type(), NodeType::LOSS);
    EXPECT_EQ(parent->get_end_in_ply(), 2);
    EXPECT_FALSE(parent->update_child_node_type(0, NodeType::WIN));
}

TEST(MctsSolverTest, ProvenLossKeepsBestSearchedMoveInsteadOfDelayingMate) {
    Node parent(Stockfish::WHITE);
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;

    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));

    JointActionCandidate secondAction;
    int secondIndex = -1;
    ASSERT_NE(parent.expand_next_joint_child(
        nullptr, 0, secondAction, config, &secondIndex), nullptr);
    ASSERT_EQ(secondIndex, 1);

    for (int visit = 0; visit < 10; ++visit) {
        parent.update(0, -0.5f);
    }
    parent.update(secondIndex, -0.5f);

    const auto children = parent.get_children();
    children[0]->mark_as_win(1);
    children[secondIndex]->mark_as_win(9);
    parent.init_child_node_types();
    parent.update_child_node_type(0, NodeType::WIN);
    parent.update_child_node_type(secondIndex, NodeType::WIN);
    ASSERT_EQ(parent.get_node_type(), NodeType::LOSS);

    // The old loss policy selected child 1 solely because its mate was longer.
    // A live seat should retain the move the actual search preferred.
    EXPECT_EQ(parent.get_best_move_idx_with_q_weight(), 0);
}

TEST(MctsSolverTest, PositiveContemptAvoidsHighVisitSolvedDraw) {
    Node parent(Stockfish::WHITE);
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;

    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));

    JointActionCandidate secondAction;
    int secondIndex = -1;
    ASSERT_NE(parent.expand_next_joint_child(
        nullptr, 0, secondAction, config, &secondIndex), nullptr);
    ASSERT_EQ(secondIndex, 1);

    for (int visit = 0; visit < 10; ++visit) {
        parent.update(0, -1.0f);
    }
    parent.update(secondIndex, 0.5f);

    const auto children = parent.get_children();
    children[0]->mark_as_draw(1);
    parent.init_child_node_types();
    parent.update_child_node_type(0, NodeType::DRAW);

    EXPECT_EQ(parent.get_best_move_idx_with_q_weight(0.0f, 0.0f), 0);
    EXPECT_EQ(parent.get_best_move_idx_with_q_weight(
        0.0f, 0.0f, true),
        secondIndex);
}

TEST(MctsSolverTest, LivePartnerRootRemainsSearchableAfterProvenLoss) {
    Node parent(Stockfish::WHITE);
    const std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;
    parent.configure_root_search(config, false);

    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));

    JointActionCandidate secondAction;
    int secondIndex = -1;
    ASSERT_NE(parent.expand_next_joint_child(
        nullptr, 0, secondAction, config, &secondIndex), nullptr);
    ASSERT_EQ(secondIndex, 1);

    const auto children = parent.get_children();
    children[0]->mark_as_win(1);
    children[secondIndex]->mark_as_win(3);
    parent.init_child_node_types();
    EXPECT_FALSE(parent.update_child_node_type(0, NodeType::WIN));
    EXPECT_FALSE(parent.update_child_node_type(secondIndex, NodeType::WIN));
    EXPECT_EQ(parent.get_node_type(), NodeType::UNSOLVED);

    Node::ChildSelection selection =
        parent.select_child_and_apply_virtual_loss(config);
    ASSERT_NE(selection.child, nullptr);
    if (selection.hasEvaluationReservation) {
        selection.child->release_evaluation_reservation();
    }
    parent.remove_virtual_loss(selection.childIdx);
}

TEST(MctsSolverTest, ReverseProofReachesEveryTranspositionParent) {
    const std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    const std::vector<float> priors = {1.0f};
    auto firstParent = std::make_shared<Node>(Stockfish::WHITE);
    auto secondParent = std::make_shared<Node>(Stockfish::WHITE);

    ASSERT_TRUE(firstParent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    ASSERT_TRUE(secondParent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));

    auto canonicalChild = std::make_shared<Node>(Stockfish::BLACK, 42);
    firstParent->replace_child(0, canonicalChild);
    secondParent->replace_child(0, canonicalChild);

    canonicalChild->mark_as_loss(3);

    EXPECT_EQ(firstParent->get_node_type(), NodeType::WIN);
    EXPECT_EQ(firstParent->get_end_in_ply(), 4);
    EXPECT_EQ(secondParent->get_node_type(), NodeType::WIN);
    EXPECT_EQ(secondParent->get_end_in_ply(), 4);
}

TEST(MctsSolverTest, ReverseProofPropagatesTransitively) {
    const std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    const std::vector<float> priors = {1.0f};
    auto grandparent = std::make_shared<Node>(Stockfish::WHITE);
    auto parent = std::make_shared<Node>(Stockfish::BLACK);

    ASSERT_TRUE(grandparent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    ASSERT_TRUE(parent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    grandparent->replace_child(0, parent);

    const auto leaf = parent->get_children().front();
    leaf->mark_as_loss(5);

    ASSERT_EQ(parent->get_node_type(), NodeType::WIN);
    EXPECT_EQ(parent->get_end_in_ply(), 6);
    EXPECT_EQ(grandparent->get_node_type(), NodeType::LOSS);
    EXPECT_EQ(grandparent->get_end_in_ply(), 7);
}

TEST(MctsSolverTest, ReverseProofIgnoresReplacedChild) {
    const std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    const std::vector<float> priors = {1.0f};
    auto parent = std::make_shared<Node>(Stockfish::WHITE);

    ASSERT_TRUE(parent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    const auto replacedChild = parent->get_children().front();
    auto canonicalChild = std::make_shared<Node>(Stockfish::BLACK, 84);

    parent->replace_child(0, canonicalChild);
    replacedChild->mark_as_loss(9);
    EXPECT_EQ(parent->get_node_type(), NodeType::UNSOLVED);

    canonicalChild->mark_as_loss(2);
    ASSERT_EQ(parent->get_node_type(), NodeType::WIN);
    EXPECT_EQ(parent->get_end_in_ply(), 3);
}

TEST(MctsSolverTest, ReverseProofCatchesAlreadySolvedCanonicalChild) {
    const std::vector<Stockfish::Move> actions = {Stockfish::MOVE_NONE};
    const std::vector<float> priors = {1.0f};
    auto parent = std::make_shared<Node>(Stockfish::WHITE);

    ASSERT_TRUE(parent->try_init_and_expand(
        actions, actions, priors, priors, true, true, false,
        SearchParams::RuntimeConfig{}));
    auto solvedCanonical = std::make_shared<Node>(Stockfish::BLACK, 126);
    solvedCanonical->mark_as_loss(2);

    parent->replace_child(0, solvedCanonical);

    EXPECT_EQ(parent->get_node_type(), NodeType::WIN);
    EXPECT_EQ(parent->get_end_in_ply(), 3);
}

TEST(MctsSolverTest, AvoidsProvenLosingChildWhileDefenseRemains) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    std::vector<float> priorsA = {0.9f, 0.1f};
    SearchParams::RuntimeConfig config;

    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, priorsA, {1.0f},
        false, true, false, config));
    for (int visit = 0; visit < 10; ++visit) {
        parent.update(0, 0.5f);
    }

    JointActionCandidate action;
    int defenseIdx = -1;
    ASSERT_NE(parent.expand_next_joint_child(
        nullptr, 0, action, config, &defenseIdx), nullptr);
    ASSERT_EQ(defenseIdx, 1);
    parent.update(defenseIdx, -0.5f);

    auto children = parent.get_children();
    children[0]->mark_as_win(3);
    parent.init_child_node_types();
    EXPECT_FALSE(parent.update_child_node_type(0, children[0]->get_node_type()));
    ASSERT_EQ(parent.get_node_type(), NodeType::UNSOLVED);

    EXPECT_EQ(parent.get_best_move_idx_with_q_weight(), defenseIdx);
    auto [selectedChild, selectedIdx, evaluationReserved, pendingEvaluation] =
        parent.select_child_and_apply_virtual_loss(config);
    ASSERT_NE(selectedChild, nullptr);
    EXPECT_EQ(selectedIdx, defenseIdx);
    EXPECT_TRUE(evaluationReserved);
    EXPECT_EQ(pendingEvaluation, nullptr);
    parent.remove_virtual_loss(selectedIdx);
    selectedChild->release_evaluation_reservation();
}

TEST(MctsSolverTest, WidensImmediatelyWhenAllExpandedChildrenLose) {
    Node parent(Stockfish::WHITE);
    std::vector<Stockfish::Move> actionsA = {
        Stockfish::Move(1), Stockfish::Move(2)};
    SearchParams::RuntimeConfig config;

    ASSERT_TRUE(parent.try_init_and_expand(
        actionsA, {Stockfish::MOVE_NONE}, {0.9f, 0.1f}, {1.0f},
        false, true, false, config));
    ASSERT_TRUE(parent.has_unexpanded_joint_actions());

    auto firstChild = parent.get_children().front();
    firstChild->mark_as_win(3);
    parent.init_child_node_types();
    EXPECT_FALSE(parent.update_child_node_type(0, firstChild->get_node_type()));
    ASSERT_EQ(parent.get_node_type(), NodeType::UNSOLVED);

    EXPECT_TRUE(parent.should_expand_new_child(config));
}

TEST(TranspositionTableTest, InsertOrGetReturnsCanonicalNode) {
    TranspositionTable table;
    auto first = std::make_shared<Node>(Stockfish::WHITE, 42);
    auto duplicate = std::make_shared<Node>(Stockfish::WHITE, 42);

    EXPECT_EQ(table.insertOrGet(42, first), first);
    EXPECT_EQ(table.insertOrGet(42, duplicate), first);
    EXPECT_EQ(table.getHits(), 1);
}

TEST(SearchParamsTest, EarlyStoppingRequiresFactoredVisitLead) {
    EXPECT_TRUE(SearchParams::has_insurmountable_visit_lead(100.0f, 40.0f, 2.0f));
    EXPECT_FALSE(SearchParams::has_insurmountable_visit_lead(100.0f, 60.0f, 2.0f));
    EXPECT_FALSE(SearchParams::has_insurmountable_visit_lead(100.0f, 50.0f, 2.0f));
}

TEST(PonderModeTest, SearchInfoResetStartTime) {
    auto start = std::chrono::steady_clock::now() - std::chrono::milliseconds(500);
    SearchInfo info(start, 1000);
    EXPECT_GE(info.elapsed(), 400.0);

    info.reset_start_time();
    EXPECT_LT(info.elapsed(), 100.0);
}

TEST(PonderModeTest, EffectiveMoveTimePublishesExtensionsLockFree) {
    SearchInfo info(std::chrono::steady_clock::now(), 1000);
    EXPECT_EQ(info.get_effective_move_time(), 1000);

    ASSERT_TRUE(info.try_extend_time(2.0f, 1));
    EXPECT_GT(info.get_effective_move_time(), 1000);
    EXPECT_EQ(info.get_extension_count(), 1);
    EXPECT_FALSE(info.try_extend_time(2.0f, 1));
}

TEST(PonderModeTest, HardLimitCapsTimeExtensions) {
    SearchInfo info(std::chrono::steady_clock::now(), 1000);
    info.set_hard_limit(1000);

    // The whole allocation is already granted, so there is nothing to extend
    // into and the search may not run past the requested move time.
    EXPECT_FALSE(info.try_extend_time(1.5f, 2));
    EXPECT_EQ(info.get_effective_move_time(), 1000);
    EXPECT_EQ(info.get_extension_count(), 0);

    // A ceiling above the move time is split evenly between the extensions.
    SearchInfo headroom(std::chrono::steady_clock::now(), 1000);
    headroom.set_hard_limit(1200);
    ASSERT_TRUE(headroom.try_extend_time(2.0f, 2));
    EXPECT_EQ(headroom.get_effective_move_time(), 1100);
    ASSERT_TRUE(headroom.try_extend_time(2.0f, 2));
    EXPECT_EQ(headroom.get_effective_move_time(), 1200);
    EXPECT_FALSE(headroom.try_extend_time(2.0f, 2));
}

TEST(PonderModeTest, LateExtensionGetsItsShareOfTheCeiling) {
    // 900 ms into a 1000 ms move, a remaining-time extension would add only
    // 50 ms; under a granted ceiling it still adds its share of the headroom.
    SearchInfo info(
        std::chrono::steady_clock::now() - std::chrono::milliseconds(900), 1000);
    info.set_hard_limit(3000);
    ASSERT_TRUE(info.try_extend_time(1.5f, 2));
    EXPECT_EQ(info.get_effective_move_time(), 2000);
}

TEST(PonderModeTest, SearchOptionsPonderFlags) {
    SearchOptions normalOpts = SearchOptions::uci(1000, 1, false);
    EXPECT_FALSE(normalOpts.isPonder);
    EXPECT_TRUE(normalOpts.enablePonder);

    SearchOptions ponderOpts = SearchOptions::uci(1000, 1, true);
    EXPECT_TRUE(ponderOpts.isPonder);
    EXPECT_TRUE(ponderOpts.enablePonder);
}

TEST(PonderModeTest, AgentPonderHitTransitions) {
    Agent agent;
    EXPECT_FALSE(agent.is_pondering());

    SearchInfo info(std::chrono::steady_clock::now() - std::chrono::milliseconds(300), 1000);
    agent.ponderhit(); // Safe to call when not running
    EXPECT_FALSE(agent.is_pondering());
}

TEST_F(EngineTest, TreeReuseRetainsNonPrincipalOpponentReplies) {
    Board board;
    constexpr bool teamHasTimeAdvantage = false;
    auto root = std::make_shared<Node>(
        Stockfish::WHITE,
        board.search_hash_key(Stockfish::WHITE, teamHasTimeAdvantage));

    const Stockfish::Move ownMove = find_move(board, BOARD_A, "e2e4");
    ASSERT_NE(ownMove, Stockfish::MOVE_NONE);
    ASSERT_TRUE(root->try_init_and_expand(
        {ownMove}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        teamHasTimeAdvantage, true, false, SearchParams::RuntimeConfig{}));

    const auto rootChildren = root->get_children();
    ASSERT_EQ(rootChildren.size(), 1U);
    const std::shared_ptr<Node>& opponentNode = rootChildren.front();

    Board afterOwnMove(board);
    afterOwnMove.make_moves(ownMove, Stockfish::MOVE_NONE);
    const Stockfish::Move firstReply =
        find_move(afterOwnMove, BOARD_A, "e7e5");
    const Stockfish::Move secondReply =
        find_move(afterOwnMove, BOARD_A, "c7c5");
    ASSERT_NE(firstReply, Stockfish::MOVE_NONE);
    ASSERT_NE(secondReply, Stockfish::MOVE_NONE);
    ASSERT_TRUE(opponentNode->try_init_and_expand(
        {firstReply, secondReply}, {Stockfish::MOVE_NONE},
        {0.75f, 0.25f}, {1.0f}, !teamHasTimeAdvantage, true, true,
        SearchParams::RuntimeConfig{}));

    JointActionCandidate expandedReply;
    int expandedReplyIndex = -1;
    ASSERT_TRUE(opponentNode->expand_next_joint_child(
        nullptr, 0, expandedReply, SearchParams::RuntimeConfig{},
        &expandedReplyIndex));
    ASSERT_EQ(expandedReplyIndex, 1);

    const auto replyNodes = opponentNode->get_children();
    ASSERT_EQ(replyNodes.size(), 2U);
    replyNodes[0]->mark_as_win(5);
    replyNodes[1]->mark_as_win(3);

    Agent agent;
    AgentTreeReuseTestPeer::set_root(agent, root);
    agent.store_next_root_candidates(board, teamHasTimeAdvantage);
    ASSERT_EQ(AgentTreeReuseTestPeer::retained_candidate_count(agent), 3U);

    const JointActionCandidate nonPrincipalReply =
        opponentNode->get_joint_action(1);
    Board actualPosition(afterOwnMove);
    actualPosition.make_moves(
        nonPrincipalReply.moveA, nonPrincipalReply.moveB);

    const std::shared_ptr<Node> reused = agent.try_reuse_tree(
        actualPosition.search_hash_key(
            Stockfish::WHITE, teamHasTimeAdvantage), Stockfish::WHITE,
        Agent::board_signature(actualPosition), false);
    EXPECT_EQ(reused, replyNodes[1]);
    ASSERT_NE(reused, nullptr);
    EXPECT_EQ(reused->get_node_type(), NodeType::WIN);
    EXPECT_EQ(reused->get_end_in_ply(), 3);
}

// Self-play keeps one tree per team: a team's next search continues its own
// tree through its move and the reply, never the other team's.
TEST_F(EngineTest, PlayedLineIsRetainedForTheSameTeamsNextSearch) {
    enum class Grandchild { OPEN, UNEXPANDED, SOLVED, OFF_TREE };
    for (const Grandchild grandchild :
         {Grandchild::OPEN, Grandchild::UNEXPANDED, Grandchild::SOLVED, Grandchild::OFF_TREE}) {
        Board board;
        auto root = std::make_shared<Node>(
            Stockfish::WHITE, board.search_hash_key(Stockfish::WHITE, false));
        const Stockfish::Move ownMove = find_move(board, BOARD_A, "e2e4");
        ASSERT_TRUE(root->try_init_and_expand(
            {ownMove}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
            false, true, false, SearchParams::RuntimeConfig{}));
        const std::shared_ptr<Node> opponentNode = root->get_children().front();

        Board afterOwnMove(board);
        afterOwnMove.make_moves(ownMove, Stockfish::MOVE_NONE);
        const Stockfish::Move reply = find_move(afterOwnMove, BOARD_A, "e7e5");
        const Stockfish::Move otherReply = find_move(afterOwnMove, BOARD_A, "c7c5");
        ASSERT_TRUE(opponentNode->try_init_and_expand(
            {reply, otherReply}, {Stockfish::MOVE_NONE}, {0.75f, 0.25f}, {1.0f},
            true, true, true, SearchParams::RuntimeConfig{}));
        const std::shared_ptr<Node> ownNextNode = opponentNode->get_children().front();

        Board afterReply(afterOwnMove);
        afterReply.make_moves(reply, Stockfish::MOVE_NONE);
        if (grandchild != Grandchild::UNEXPANDED) {
            ASSERT_TRUE(ownNextNode->try_init_and_expand(
                {find_move(afterReply, BOARD_A, "g1f3")}, {Stockfish::MOVE_NONE},
                {1.0f}, {1.0f}, false, true, false, SearchParams::RuntimeConfig{}));
        }
        if (grandchild == Grandchild::SOLVED) {
            ownNextNode->mark_as_win(3);
        }

        Agent agent;
        AgentTreeReuseTestPeer::set_root(agent, root);
        const JointActionCandidate replyAction = opponentNode->get_joint_action(0);
        const JointActionCandidate line[] = {
            root->get_joint_action(0),
            grandchild == Grandchild::OFF_TREE
                ? JointActionCandidate(otherReply, 0.25f, 1, Stockfish::MOVE_NONE, 1.0f, 0)
                : replyAction};
        agent.retain_played_line(board, {line[0], line[1]});
        const bool kept = grandchild == Grandchild::OPEN;
        ASSERT_EQ(AgentTreeReuseTestPeer::retained_candidate_count(agent), kept ? 1U : 0U)
            << "case " << static_cast<int>(grandchild);
        if (kept) {
            EXPECT_EQ(agent.try_reuse_tree(
                          afterReply.search_hash_key(Stockfish::WHITE, TimeState{}),
                          Stockfish::WHITE, Agent::board_signature(afterReply), false),
                      ownNextNode);
        }
    }
}

// The permanent brain searches the opponents' position for our next search to
// adopt, starting from the subtree our last search left: its verdicts are
// judged for us, as both of those searches judge them.
TEST(PermanentBrainTest, JudgesVerdictsForTheTeamWhoseTreeItIs) {
    for (const Stockfish::Color us : {Stockfish::WHITE, Stockfish::BLACK}) {
        SearchOptions options = SearchOptions::uci(500);
        options.clock = TimeState::clocked(us, 2000, 300, 200, 150);
        const SearchOptions background = Agent::background_search_options(options, us);
        ASSERT_TRUE(background.verdictTeam.has_value());
        EXPECT_EQ(*background.verdictTeam, us);
        EXPECT_TRUE(background.background);
        EXPECT_FALSE(SearchOptions::uci(500).verdictTeam.has_value());
    }
}

TEST_F(EngineTest, TreeReuseNeedsTheClockTheTreeWasSearchedUnder) {
    Board board;
    // White to move on board A alone: its own move is free. Black then has
    // both boards and pays 200 ms for its reply, so White's next root sits
    // at a 500 ms lead.
    const TimeState rootTime =
        TimeState::clocked(Stockfish::WHITE, 300, 100, 200);
    auto root = std::make_shared<Node>(
        Stockfish::WHITE, board.search_hash_key(Stockfish::WHITE, rootTime));
    const Stockfish::Move ownMove = find_move(board, BOARD_A, "e2e4");
    ASSERT_NE(ownMove, Stockfish::MOVE_NONE);
    ASSERT_TRUE(root->try_init_and_expand(
        {ownMove}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        true, true, false, SearchParams::RuntimeConfig{}));
    const std::shared_ptr<Node> opponentNode = root->get_children().front();

    Board afterOwnMove(board);
    afterOwnMove.make_moves(ownMove, Stockfish::MOVE_NONE);
    const Stockfish::Move reply = find_move(afterOwnMove, BOARD_A, "e7e5");
    ASSERT_NE(reply, Stockfish::MOVE_NONE);
    ASSERT_TRUE(opponentNode->try_init_and_expand(
        {reply}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        false, true, true, SearchParams::RuntimeConfig{}));
    const std::shared_ptr<Node> replyNode = opponentNode->get_children().front();

    Board nextRoot(afterOwnMove);
    nextRoot.make_moves(reply, Stockfish::MOVE_NONE);
    const auto reuse = [&](const TimeState& now) {
        Agent agent;
        AgentTreeReuseTestPeer::set_root(agent, root);
        agent.store_next_root_candidates(board, rootTime);
        return agent.try_reuse_tree(
            nextRoot.search_hash_key(Stockfish::WHITE, now), Stockfish::WHITE,
            Agent::board_signature(nextRoot), false);
    };

    EXPECT_EQ(reuse(TimeState::clocked(Stockfish::WHITE, 500, 100, 200)), replyNode);
    // 50 ms of drift is the same class, but deeper down it can change who may
    // sit, so the retained nodes' actions no longer hold.
    EXPECT_EQ(reuse(TimeState::clocked(Stockfish::WHITE, 450, 100, 200)), nullptr);
}

TEST_F(EngineTest, CaptureFeedMateMustSurviveTheRecaptureThatSuppliesABlocker) {
    // Rxa4 feeds a rook for a first-rank drop mate on board B, but Black,
    // then on turn on board A, can take back with Qxa4 and hand White on B
    // a rook to block with: no mate.
    Board board;
    board.set(
        "5r1k/6pp/8/4p3/r2q4/8/8/R6K[] w - - 0 1"
        "|"
        "4k3/8/8/8/8/8/6PP/7K[] b - - 0 1");
    for (const TimeState& time : {TimeState::legacy(Stockfish::WHITE, true),
                                  TimeState::clocked(Stockfish::WHITE, 50, 100, 100)}) {
        JointActionCandidate action;
        int plyToMate = 0;
        const bool found = AgentTreeReuseTestPeer::find_root_mate_winning_races(
            board, Stockfish::WHITE, time, action, plyToMate);
        EXPECT_FALSE(found && plyToMate == 1
                     && board.uci_move(BOARD_A, action.moveA) == "a1a4")
            << "claimed the capture feed as mate in one";
    }
}

TEST_F(EngineTest, TreeReuseIndexesPositionsThreeJointPliesDeep) {
    // Ponder retains one predicted reply. A partner-board exchange while we
    // think - opponent moves, partner answers, opponent moves again - lands
    // three joint plies down, which is where reuse has to still find a node.
    Board board;
    constexpr bool teamHasTimeAdvantage = false;
    const SearchParams::RuntimeConfig config{};
    auto root = std::make_shared<Node>(
        Stockfish::WHITE,
        board.search_hash_key(Stockfish::WHITE, teamHasTimeAdvantage));

    // Our move, the root edge that store_next_root_candidates walks below.
    const Stockfish::Move ownMove = find_move(board, BOARD_A, "e2e4");
    ASSERT_NE(ownMove, Stockfish::MOVE_NONE);
    ASSERT_TRUE(root->try_init_and_expand(
        {ownMove}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        teamHasTimeAdvantage, true, false, config));
    Board afterOwnMove(board);
    afterOwnMove.make_moves(ownMove, Stockfish::MOVE_NONE);

    // Level 0: the opponents answer on our board and open the partner board.
    const std::shared_ptr<Node> opponentNode = root->get_children().front();
    const Stockfish::Move replyA = find_move(afterOwnMove, BOARD_A, "e7e5");
    const Stockfish::Move replyB = find_move(afterOwnMove, BOARD_B, "d2d4");
    ASSERT_NE(replyA, Stockfish::MOVE_NONE);
    ASSERT_NE(replyB, Stockfish::MOVE_NONE);
    ASSERT_TRUE(opponentNode->try_init_and_expand(
        {replyA}, {replyB}, {1.0f}, {1.0f},
        !teamHasTimeAdvantage, true, true, config));
    const std::shared_ptr<Node> replyNode = opponentNode->get_children().front();
    Board afterReply(afterOwnMove);
    afterReply.make_moves(opponentNode->get_joint_action(0).moveA,
                          opponentNode->get_joint_action(0).moveB);

    // Level 1: our team moves again, our partner included.
    const Stockfish::Move ourA = find_move(afterReply, BOARD_A, "g1f3");
    const Stockfish::Move partnerB = find_move(afterReply, BOARD_B, "d7d5");
    ASSERT_NE(ourA, Stockfish::MOVE_NONE);
    ASSERT_NE(partnerB, Stockfish::MOVE_NONE);
    ASSERT_TRUE(replyNode->try_init_and_expand(
        {ourA}, {partnerB}, {1.0f}, {1.0f},
        teamHasTimeAdvantage, true, true, config));
    replyNode->update(0, 0.0f);
    const std::shared_ptr<Node> ourNode = replyNode->get_children().front();
    Board afterOurs(afterReply);
    afterOurs.make_moves(replyNode->get_joint_action(0).moveA,
                         replyNode->get_joint_action(0).moveB);

    // Level 2: the opponents move once more on both boards.
    const Stockfish::Move deepA = find_move(afterOurs, BOARD_A, "b8c6");
    const Stockfish::Move deepB = find_move(afterOurs, BOARD_B, "c1f4");
    ASSERT_NE(deepA, Stockfish::MOVE_NONE);
    ASSERT_NE(deepB, Stockfish::MOVE_NONE);
    ASSERT_TRUE(ourNode->try_init_and_expand(
        {deepA}, {deepB}, {1.0f}, {1.0f},
        !teamHasTimeAdvantage, true, true, config));
    ourNode->update(0, 0.0f);
    const std::shared_ptr<Node> deepNode = ourNode->get_children().front();
    Board deepPosition(afterOurs);
    deepPosition.make_moves(ourNode->get_joint_action(0).moveA,
                            ourNode->get_joint_action(0).moveB);

    Agent agent;
    AgentTreeReuseTestPeer::set_root(agent, root);
    agent.store_next_root_candidates(board, teamHasTimeAdvantage);
    // Levels 0, 1 and 3. Level 2 has the opposing team on move, so no search
    // can ever be rooted there and it is not worth an index entry.
    EXPECT_EQ(AgentTreeReuseTestPeer::retained_candidate_count(agent), 3U);
    ASSERT_EQ(deepNode->get_team_to_play(), Stockfish::WHITE);

    const std::shared_ptr<Node> reused = agent.try_reuse_tree(
        deepPosition.search_hash_key(
            Stockfish::WHITE, teamHasTimeAdvantage), Stockfish::WHITE,
        Agent::board_signature(deepPosition), false);
    EXPECT_EQ(reused, deepNode);
}

TEST_F(EngineTest, TreeReuseRejectsUnrelatedPositionAtSameDepth) {
    Board board;
    constexpr bool teamHasTimeAdvantage = false;
    const SearchParams::RuntimeConfig config{};
    auto root = std::make_shared<Node>(
        Stockfish::WHITE,
        board.search_hash_key(Stockfish::WHITE, teamHasTimeAdvantage));

    const Stockfish::Move ownMove = find_move(board, BOARD_A, "e2e4");
    ASSERT_NE(ownMove, Stockfish::MOVE_NONE);
    ASSERT_TRUE(root->try_init_and_expand(
        {ownMove}, {Stockfish::MOVE_NONE}, {1.0f}, {1.0f},
        teamHasTimeAdvantage, true, false, config));

    Agent agent;
    AgentTreeReuseTestPeer::set_root(agent, root);
    agent.store_next_root_candidates(board, teamHasTimeAdvantage);

    // A position the retained walk never reached must not be adopted.
    Board elsewhere(board);
    const Stockfish::Move otherMove = find_move(elsewhere, BOARD_A, "d2d4");
    ASSERT_NE(otherMove, Stockfish::MOVE_NONE);
    elsewhere.make_moves(otherMove, Stockfish::MOVE_NONE);

    EXPECT_EQ(agent.try_reuse_tree(
                  elsewhere.search_hash_key(
                      Stockfish::BLACK, !teamHasTimeAdvantage), Stockfish::BLACK,
                  Agent::board_signature(elsewhere), false),
              nullptr);
}

TEST_F(EngineTest, CaptureFeedRootMateReportsWholeProofLine) {
    Board board;
    board.set(
        "4rk2/1pp2ppp/1pp2b2/8/2P3B1/7P/PPP2PPP/4R1K1[] w - - 0 1"
        "|"
        "r2qnrk1/pp3ppp/2np2Bb/3NpPb1/3n1p2/3BpN1P/PPPB1PPP/R2Q1RK1"
        "[QRNNqrbn] b - - 0 1");

    JointActionCandidate rootAction;
    int rootPlyToMate = 0;
    std::vector<MateProofPly> principalVariation;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_with_pv(
        board, Stockfish::WHITE, true, rootAction, rootPlyToMate,
        principalVariation));
    ASSERT_EQ(rootAction.moveA, Stockfish::MOVE_NONE);
    ASSERT_EQ(board.uci_move(BOARD_B, rootAction.moveB), "d4f3");
    ASSERT_EQ(rootPlyToMate, 7);

    // The capture only feeds the mate. A proof line that stopped at the
    // capture would report a lone quiet-looking move as the whole mate.
    ASSERT_EQ(principalVariation.size(), static_cast<size_t>(rootPlyToMate));
    EXPECT_EQ(principalVariation.front().moveA, rootAction.moveA);
    EXPECT_EQ(principalVariation.front().moveB, rootAction.moveB);

    Board line(board);
    for (size_t ply = 0; ply < principalVariation.size(); ++ply) {
        const MateProofPly& step = principalVariation[ply];
        ASSERT_TRUE(step.moveA != Stockfish::MOVE_NONE
                    || step.moveB != Stockfish::MOVE_NONE)
            << "both boards pass at ply " << ply;
        if (step.moveA != Stockfish::MOVE_NONE) {
            ASSERT_TRUE(line.is_legal_move(BOARD_A, step.moveA))
                << "illegal Board A move at ply " << ply;
        }
        if (step.moveB != Stockfish::MOVE_NONE) {
            ASSERT_TRUE(line.is_legal_move(BOARD_B, step.moveB))
                << "illegal Board B move at ply " << ply;
        }
        line.make_moves(step.moveA, step.moveB);
    }
    EXPECT_TRUE(line.is_checkmate(Stockfish::BLACK, false));
}

TEST_F(EngineTest, ScoutedDropMateReportsTheWholeTwoBoardProofLine) {
    Board board;
    board.set(
        "r2q1kr1/pppbnp1p/5P1p/1B1P1p1N/N2Pp3/P1Pp2P1/2B1BP1P/R2QK2R"
        "[BNNQPqbnn] w KQ - 0 29|"
        "2r2r2/p2p2k1/1p2p2p/3b1pb1/P7/5P2/KP1p1PPP/2nR3R[P] w - - 1 41");
    JointActionCandidate action;
    int ply = 0;
    std::vector<MateProofPly> pv;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_with_pv(
        board, Stockfish::WHITE, true, action, ply, pv, 200000));
    ASSERT_EQ(ply, 9);
    ASSERT_EQ(pv.size(), static_cast<size_t>(ply));
    EXPECT_EQ(board.uci_move(BOARD_A, pv.front().moveA), "N@e6");
    for (const auto& step : pv) {
        ASSERT_TRUE(board.is_legal_move(BOARD_A, step.moveA));
        ASSERT_TRUE(board.is_legal_move(BOARD_B, step.moveB));
        board.make_moves(step.moveA, step.moveB);
    }
    EXPECT_TRUE(board.is_checkmate(Stockfish::BLACK, false));
}

TEST_F(EngineTest, RootMateProofRetainsEveryDefenderContinuation) {
    Board board;
    board.set(
        "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2"
        "|"
        "r1bk4/ppp1npNp/2nb3B/3B2B1/3P4/2P5/P1P2PPP/R2QK2R[bpp] b KQ");

    Agent agent;
    JointActionCandidate rootAction;
    int rootPlyToMate = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_and_retain(
        agent, board, Stockfish::WHITE, true,
        rootAction, rootPlyToMate));
    ASSERT_EQ(board.uci_move(BOARD_A, rootAction.moveA), "d1h5");
    ASSERT_EQ(rootAction.moveB, Stockfish::MOVE_NONE);
    ASSERT_EQ(rootPlyToMate, 9);

    Board afterRoot(board);
    afterRoot.make_moves(rootAction.moveA, rootAction.moveB);
    const std::vector<Stockfish::Move> defenderReplies =
        afterRoot.legal_moves(BOARD_A);
    ASSERT_FALSE(defenderReplies.empty());

    for (Stockfish::Move reply : defenderReplies) {
        Board continuation(afterRoot);
        continuation.push_move(BOARD_A, reply);

        JointActionCandidate cachedAction;
        int cachedPlyToMate = 0;
        ASSERT_TRUE(AgentTreeReuseTestPeer::reuse_mate_continuation(
            agent, continuation, Stockfish::WHITE, true,
            cachedAction, cachedPlyToMate))
            << "missing continuation after "
            << afterRoot.uci_move(BOARD_A, reply);
        EXPECT_GT(cachedPlyToMate, 0);
        EXPECT_LE(cachedPlyToMate, rootPlyToMate - 2);
        EXPECT_NE(cachedAction.moveA, Stockfish::MOVE_NONE);
        EXPECT_EQ(cachedAction.moveB, Stockfish::MOVE_NONE);
        EXPECT_TRUE(continuation.is_legal_move(
            BOARD_A, cachedAction.moveA));
    }
}

TEST_F(EngineTest, RootMateContinuationRejectsPartnerBoardChange) {
    Board board;
    board.set(
        "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2"
        "|"
        "r1bk4/ppp1npNp/2nb3B/3B2B1/3P4/2P5/P1P2PPP/R2QK2R[bpp] b KQ");

    Agent agent;
    JointActionCandidate rootAction;
    int rootPlyToMate = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_and_retain(
        agent, board, Stockfish::WHITE, true,
        rootAction, rootPlyToMate));

    board.make_moves(rootAction.moveA, rootAction.moveB);
    const std::vector<Stockfish::Move> defenderReplies =
        board.legal_moves(BOARD_A);
    ASSERT_FALSE(defenderReplies.empty());
    board.push_move(BOARD_A, defenderReplies.front());

    JointActionCandidate cachedAction;
    int cachedPlyToMate = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, board, Stockfish::WHITE, true,
        cachedAction, cachedPlyToMate));

    const std::vector<Stockfish::Move> partnerMoves =
        board.legal_moves(BOARD_B);
    ASSERT_FALSE(partnerMoves.empty());
    board.push_move(BOARD_B, partnerMoves.front());

    EXPECT_FALSE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, board, Stockfish::WHITE, true,
        cachedAction, cachedPlyToMate));
}

TEST_F(EngineTest, FreshMateInOneOverridesCachedLongerMate) {
    Board board;
    board.set_fen(BOARD_A,
        "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2");
    board.set_fen(BOARD_B,
        "k7/8/8/8/4n3/8/6PP/6RK[] b - - 0 1");
    Agent agent(1);
    JointActionCandidate cached;
    cached.moveA = find_move(board, BOARD_A, "d1h5");
    ASSERT_NE(cached.moveA, Stockfish::MOVE_NONE);
    AgentTreeReuseTestPeer::retain_mate(agent, board, Stockfish::WHITE, cached, 9);
    JointActionCandidate reused;
    int cachedPly = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, board, Stockfish::WHITE, true, reused, cachedPly));
    ASSERT_EQ(cachedPly, 9);

    SearchOptions options;
    options.targetNodes = 100;
    // Both the cached proof and the immediate preflight return before workers
    // are dispatched, so no inference backend or loaded network is needed.
    const auto chosen = agent.run_search(
        board, {nullptr}, Stockfish::WHITE, true, options);
    EXPECT_EQ(chosen.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, chosen.moveB), "e4f2");
}

TEST_F(EngineTest, ReusedTreeIsReindexedIntoTranspositionTable) {
    SearchParams::RuntimeConfig config;
    auto root = std::make_shared<Node>(Stockfish::WHITE, 101);
    ASSERT_TRUE(root->try_init_and_expand(
        {static_cast<Stockfish::Move>(1)}, {Stockfish::MOVE_NONE},
        {1.0f}, {1.0f}, false, true, false, config));
    const std::shared_ptr<Node> child = root->get_children().front();
    child->set_hash(202);

    ASSERT_TRUE(child->try_init_and_expand(
        {static_cast<Stockfish::Move>(2)}, {Stockfish::MOVE_NONE},
        {1.0f}, {1.0f}, false, true, false, config));
    const std::shared_ptr<Node> grandchild = child->get_children().front();
    grandchild->set_hash(303);

    Agent agent;
    AgentTreeReuseTestPeer::reindex_reused_subtree(agent, root);

    EXPECT_EQ(AgentTreeReuseTestPeer::lookup(agent, 101), root);
    EXPECT_EQ(AgentTreeReuseTestPeer::lookup(agent, 202), child);
    EXPECT_EQ(AgentTreeReuseTestPeer::lookup(agent, 303), grandchild);
}

TEST_F(EngineTest, InitialMoves) {
    Board board;
    // Assuming Board() default ctor sets up start position
    // If not, we can explicitly set it:
    board.set_fen(BOARD_A, board.startingFen);
    
    std::vector<Stockfish::Move> movesA = board.legal_moves(BOARD_A);
    // Standard chess start position has 20 moves.
    EXPECT_EQ(movesA.size(), 20);

    // Test a specific move exists (e.g., e2e4)
    bool found_e2e4 = false;
    for (const auto& move : movesA) {
        if (board.uci_move(BOARD_A, move) == "e2e4") {
            found_e2e4 = true;
            break;
        }
    }
    EXPECT_TRUE(found_e2e4);
}

TEST_F(EngineTest, MakeMove) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    
    // Find e2e4
    Stockfish::Move e2e4 = Stockfish::Move::MOVE_NONE;
    auto moves = board.legal_moves(BOARD_A);
    for (const auto& m : moves) {
        if (board.uci_move(BOARD_A, m) == "e2e4") {
            e2e4 = m;
            break;
        }
    }
    ASSERT_NE(e2e4, Stockfish::Move::MOVE_NONE);

    // Apply move on board A
    board.push_move(BOARD_A, e2e4);
    
    std::string fen = board.fen(BOARD_A);
    // e4 should be occupied by a white pawn. Checking FEN substring roughly.
    // FEN after e2e4: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1
    // Note: FEN might vary slightly with en passant target.
    EXPECT_NE(fen.find("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"), std::string::npos);
}

TEST_F(EngineTest, BughouseDrop) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);

    // Manually add pawn to hand
    board.add_to_hand(BOARD_A, Stockfish::make_piece(Stockfish::WHITE, Stockfish::PAWN));
    
    // Verify pawn is in hand
    int pawn_count = board.count_in_hand(BOARD_A, Stockfish::WHITE, Stockfish::PAWN);
    EXPECT_EQ(pawn_count, 1);
    
    auto moves = board.legal_moves(BOARD_A);
    
    bool found_drop = false;
    Stockfish::Move drop_e4 = Stockfish::MOVE_NONE;

    for (const auto& m : moves) {
        std::string uci = board.uci_move(BOARD_A, m);
        // UCI format uses lowercase for pieces in drops
        if (uci == "P@e4") {
            found_drop = true;
            drop_e4 = m;
            break;
        }
    }
    
    EXPECT_TRUE(found_drop);
    ASSERT_NE(drop_e4, Stockfish::MOVE_NONE);
    
    board.push_move(BOARD_A, drop_e4);
    std::string fen = board.fen(BOARD_A);
    // After drop p@e4, the board should have a pawn on e4
    EXPECT_NE(fen.find("4P3"), std::string::npos) << "FEN: " << fen;
}

TEST_F(EngineTest, BughouseCaptureTransfer) {
    Board board;
    board.set_fen(BOARD_A, "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
    board.set_fen(BOARD_B, board.startingFen);
    
    // Find and make the capture move exd5 on board A
    auto moves = board.legal_moves(BOARD_A);
    Stockfish::Move capture_move = Stockfish::MOVE_NONE;
    
    for (const auto& m : moves) {
        std::string uci = board.uci_move(BOARD_A, m);
        if (uci == "e4d5") {
            capture_move = m;
            break;
        }
    }
    
    ASSERT_NE(capture_move, Stockfish::MOVE_NONE) << "Capture move e4d5 not found";
    
    // Before capture, board B should have no pawns in hand
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN), 0);
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::WHITE, Stockfish::PAWN), 0);
    
    // Make the capture on board A (White captures Black's pawn)
    board.push_move(BOARD_A, capture_move);
    
    // After capture, the captured pawn should appear on the partner board for the opponent's team
    // White captured Black's pawn on board A, so Black gets a pawn on board B
    int black_pawn_in_hand = board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN);
    EXPECT_EQ(black_pawn_in_hand, 1) << "Captured pawn should transfer to partner board";
    
    // Verify that if it's Black's turn, they can drop the pawn
    // Since board B starts with White to move, we need to make a move first
    auto board_b_moves = board.legal_moves(BOARD_B);
    EXPECT_GT(board_b_moves.size(), 0);
    
    // Make a move on board B so Black can move
    board.push_move(BOARD_B, board_b_moves[0]);
    
    // Now check if Black can drop the pawn
    auto black_moves = board.legal_moves(BOARD_B);
    bool has_black_pawn_drop = false;
    for (const auto& m : black_moves) {
        std::string uci = board.uci_move(BOARD_B, m);
        if (uci.find("P@") == 0) {  // Black pawn drop
            has_black_pawn_drop = true;
            break;
        }
    }
    EXPECT_TRUE(has_black_pawn_drop) << "Black should be able to drop the captured pawn";
}

TEST_F(EngineTest, PerftDepth1) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    auto moves = board.legal_moves(BOARD_A);
    EXPECT_EQ(moves.size(), 20) << "Starting position should have 20 legal moves";
}

TEST_F(EngineTest, PerftDepth2) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    
    auto moves = board.legal_moves(BOARD_A);
    long long total_nodes = 0;
    
    for (const auto& move : moves) {
        board.push_move(BOARD_A, move);
        auto responses = board.legal_moves(BOARD_A);
        total_nodes += responses.size();
        board.pop_move(BOARD_A);
    }
    
    EXPECT_EQ(total_nodes, 400) << "Perft(2) from starting position should be 400";
}

TEST_F(EngineTest, PerftDepth3) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    
    std::function<long long(int)> perft = [&](int depth) -> long long {
        if (depth == 0) return 1;
        
        auto moves = board.legal_moves(BOARD_A);
        if (depth == 1) return moves.size();
        
        long long nodes = 0;
        for (const auto& move : moves) {
            board.push_move(BOARD_A, move);
            nodes += perft(depth - 1);
            board.pop_move(BOARD_A);
        }
        return nodes;
    };
    
    long long nodes = perft(3);
    EXPECT_EQ(nodes, 8902) << "Perft(3) from starting position should be 8902";
}

TEST_F(EngineTest, ZobristHashConsistency) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    
    uint64_t initial_hash = board.hash_key(BOARD_A);
    
    auto moves = board.legal_moves(BOARD_A);
    ASSERT_GT(moves.size(), 0);
    
    for (const auto& move : moves) {
        board.push_move(BOARD_A, move);
        uint64_t after_move_hash = board.hash_key(BOARD_A);
        
        EXPECT_NE(after_move_hash, initial_hash) << "Hash should change after move " << board.uci_move(BOARD_A, move);
        
        board.pop_move(BOARD_A);
        uint64_t after_unmake_hash = board.hash_key(BOARD_A);
        
        EXPECT_EQ(after_unmake_hash, initial_hash) << "Hash should restore after unmake of move " << board.uci_move(BOARD_A, move);
    }
}

TEST_F(EngineTest, CombinedHashUsesRule50AndTimeAdvantageNotGamePly) {
    Board early;
    Board late;
    early.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3 w - - 7 1");
    late.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3 w - - 7 900");

    EXPECT_EQ(early.hash_key(false), late.hash_key(false));
    EXPECT_NE(early.hash_key(false), early.hash_key(true));

    late.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3 w - - 8 900");
    EXPECT_NE(early.hash_key(false), late.hash_key(false));
}

TEST_F(EngineTest, CombinedHashIncludesRepetitionContext) {
    Board historical;
    auto findMove = [&historical](const std::string& uci) {
        for (Stockfish::Move move : historical.legal_moves(BOARD_A)) {
            if (historical.uci_move(BOARD_A, move) == uci) {
                return move;
            }
        }
        return Stockfish::MOVE_NONE;
    };

    for (const char* uci : {"g1f3", "b8c6", "f3g1", "c6b8"}) {
        Stockfish::Move move = findMove(uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE);
        historical.push_move(BOARD_A, move);
    }

    Board fresh;
    fresh.set_fen(
        BOARD_A,
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 3");

    EXPECT_EQ(historical.board_only_key(BOARD_A), fresh.board_only_key(BOARD_A));
    EXPECT_EQ(historical.rule50_count(BOARD_A), fresh.rule50_count(BOARD_A));
    EXPECT_NE(historical.hash_key(false), fresh.hash_key(false));
}

TEST_F(EngineTest, RepetitionHistoryRoundTripsWithSearchMoves) {
    Board board;
    const uint64_t initialHash = board.hash_key(false);
    const size_t initialHistoryCount = board.positionHistory[BOARD_A].size();
    Stockfish::Move move = find_move(board, BOARD_A, "g1f3");
    ASSERT_NE(move, Stockfish::MOVE_NONE);

    board.make_moves(move, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.positionHistory[BOARD_A].size(), initialHistoryCount + 1);
    EXPECT_NE(board.hash_key(false), initialHash);

    board.unmake_moves(move, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.positionHistory[BOARD_A].size(), initialHistoryCount);
    EXPECT_EQ(board.hash_key(false), initialHash);
}

TEST_F(EngineTest, CombinedHashMergesInterleavedCrossBoardOrders) {
    // The sound merge class: each board saw the same moves in the same order,
    // only the interleaving between the boards differs. Same last move, same
    // positions stood on, same repetition future - one node.
    auto play = [](Board& board, int boardNum,
                   std::initializer_list<const char*> ucis) {
        for (const char* uci : ucis) {
            Stockfish::Move move = find_move(board, boardNum, uci);
            ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
            board.push_move(boardNum, move);
        }
    };

    Board boardFirst;
    play(boardFirst, BOARD_A, {"g1f3", "b8c6"});
    play(boardFirst, BOARD_B, {"e2e4", "e7e5"});

    Board interleaved;
    play(interleaved, BOARD_B, {"e2e4"});
    play(interleaved, BOARD_A, {"g1f3"});
    play(interleaved, BOARD_B, {"e7e5"});
    play(interleaved, BOARD_A, {"b8c6"});

    EXPECT_EQ(boardFirst.hash_key(false), interleaved.hash_key(false));
    EXPECT_EQ(boardFirst.hash_key(true), interleaved.hash_key(true));
}

TEST_F(EngineTest, CombinedHashSeparatesPositionsReachedByDifferentLastMove) {
    // Same placement, different move just played. The network reads the last
    // move as two input planes, so a shared node would serve one path an
    // evaluation computed for the other.
    auto play = [](Board& board, std::initializer_list<const char*> ucis) {
        for (const char* uci : ucis) {
            Stockfish::Move move = find_move(board, BOARD_A, uci);
            ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
            board.push_move(BOARD_A, move);
        }
    };

    Board endsWithKnightMove;
    play(endsWithKnightMove, {"g1f3", "b8c6", "b1c3", "g8f6"});
    Board endsWithOtherKnightMove;
    play(endsWithOtherKnightMove, {"b1c3", "g8f6", "g1f3", "b8c6"});

    ASSERT_EQ(endsWithKnightMove.board_only_key(BOARD_A),
              endsWithOtherKnightMove.board_only_key(BOARD_A));
    ASSERT_NE(endsWithKnightMove.last_move(BOARD_A),
              endsWithOtherKnightMove.last_move(BOARD_A));
    EXPECT_NE(endsWithKnightMove.hash_key(false),
              endsWithOtherKnightMove.hash_key(false));
}

TEST_F(EngineTest, CombinedHashSeparatesDifferentRepetitionMaps) {
    // The current placement and last move agree, but the intermediate
    // positions visited by the two move orders do not. Merging would make a
    // later repetition transition depend on which parent reached the node.
    auto play = [](Board& board, std::initializer_list<const char*> ucis) {
        for (const char* uci : ucis) {
            Stockfish::Move move = find_move(board, BOARD_A, uci);
            ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
            board.push_move(BOARD_A, move);
        }
    };

    Board kingsideKnightFirst;
    play(kingsideKnightFirst, {"g1f3", "b8c6", "b1c3", "g8f6"});
    Board queensideKnightFirst;
    play(queensideKnightFirst, {"b1c3", "b8c6", "g1f3", "g8f6"});

    ASSERT_EQ(kingsideKnightFirst.last_move(BOARD_A),
              queensideKnightFirst.last_move(BOARD_A));
    ASSERT_EQ(kingsideKnightFirst.rule50_count(BOARD_A),
              queensideKnightFirst.rule50_count(BOARD_A));
    EXPECT_NE(kingsideKnightFirst.hash_key(false),
              queensideKnightFirst.hash_key(false));
    EXPECT_NE(kingsideKnightFirst.hash_key(true),
              queensideKnightFirst.hash_key(true));
}

TEST_F(EngineTest, CombinedHashSeparatesDifferentRepetitionStatus) {
    // Same placement, same last move, same fifty-move counter - but one has
    // stood here before. The network reads that as an input plane, so these
    // are two nodes.
    auto play = [](Board& board, std::initializer_list<const char*> ucis) {
        for (const char* uci : ucis) {
            Stockfish::Move move = find_move(board, BOARD_A, uci);
            ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
            board.push_move(BOARD_A, move);
        }
    };

    Board secondVisit;
    play(secondVisit, {"g1f3", "b8c6", "f3g1", "c6b8", "g1f3"});
    Board firstVisit;
    play(firstVisit, {"b1c3", "b8c6", "c3b1", "c6b8", "g1f3"});

    ASSERT_EQ(secondVisit.board_only_key(BOARD_A),
              firstVisit.board_only_key(BOARD_A));
    ASSERT_EQ(secondVisit.last_move(BOARD_A), firstVisit.last_move(BOARD_A));
    ASSERT_EQ(secondVisit.rule50_count(BOARD_A), firstVisit.rule50_count(BOARD_A));
    ASSERT_EQ(secondVisit.repetition_status(BOARD_A), 1);
    ASSERT_EQ(firstVisit.repetition_status(BOARD_A), 0);
    EXPECT_NE(secondVisit.hash_key(false), firstVisit.hash_key(false));
}

TEST_F(EngineTest, RepetitionHashSeparatesDifferentFutureDrawContexts) {
    // Both paths stand on the start position for the second time, with the
    // same current repetition status. Only one has visited Nf3 before. They
    // must not share a graph node because playing Nf3 has different repetition
    // semantics below the two states.
    auto play = [](Board& board, std::initializer_list<const char*> ucis) {
        for (const char* uci : ucis) {
            Stockfish::Move move = find_move(board, BOARD_A, uci);
            ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
            board.push_move(BOARD_A, move);
        }
    };

    Board loopedThroughNf3;
    play(loopedThroughNf3, {"g1f3", "b8c6", "f3g1", "c6b8"});
    Board loopedThroughNc3;
    play(loopedThroughNc3, {"b1c3", "b8c6", "c3b1", "c6b8"});

    ASSERT_EQ(loopedThroughNf3.repetition_count(BOARD_A), 2);
    ASSERT_EQ(loopedThroughNc3.repetition_count(BOARD_A), 2);
    EXPECT_NE(loopedThroughNf3.hash_key(false), loopedThroughNc3.hash_key(false));

    const std::array<int, 2> inSearch{1, 1};
    play(loopedThroughNf3, {"g1f3"});
    play(loopedThroughNc3, {"g1f3"});
    EXPECT_TRUE(loopedThroughNf3.is_repetition_draw(inSearch));
    EXPECT_FALSE(loopedThroughNc3.is_repetition_draw(inSearch));
    EXPECT_TRUE(loopedThroughNf3.is_draw(inSearch));
    EXPECT_FALSE(loopedThroughNc3.is_draw(inSearch));
}

TEST_F(EngineTest, FiftyMoveDrawStaysProvableBecauseTheCounterIsInTheKey) {
    Board board;
    board.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3 w - - 100 200");
    const std::array<int, 2> inSearch{1, 1};

    EXPECT_TRUE(board.is_draw_on_board(BOARD_A, 1));
    EXPECT_FALSE(board.is_repetition_draw(inSearch));
}

TEST_F(EngineTest, CombinedHashIncludesTransferredPocketPieces) {
    Board board;
    const uint64_t emptyPocketHash = board.hash_key(false);

    board.add_to_hand(
        BOARD_A, Stockfish::make_piece(Stockfish::BLACK, Stockfish::QUEEN));

    EXPECT_NE(board.hash_key(false), emptyPocketHash);
}

TEST_F(EngineTest, CapturedDroppedQueenTransfersToPartnerWithUpdatedHash) {
    Board board;
    board.set_fen(BOARD_A, "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    board.set_fen(BOARD_B, "6k1/8/8/8/8/8/8/7K[Q] w - - 0 1");

    auto find_move = [&](int boardNum, const std::string& uci) {
        for (Stockfish::Move move : board.legal_moves(boardNum)) {
            if (board.uci_move(boardNum, move) == uci) {
                return move;
            }
        }
        return Stockfish::MOVE_NONE;
    };

    Stockfish::Move queenDrop = find_move(BOARD_B, "Q@h8");
    ASSERT_NE(queenDrop, Stockfish::MOVE_NONE);
    board.push_move(BOARD_B, queenDrop);

    const uint64_t beforeCaptureHash = board.hash_key(false);
    Stockfish::Move kingCapture = find_move(BOARD_B, "g8h8");
    ASSERT_NE(kingCapture, Stockfish::MOVE_NONE);
    board.push_move(BOARD_B, kingCapture);

    EXPECT_EQ(board.count_in_hand(BOARD_A, Stockfish::WHITE, Stockfish::QUEEN), 1);
    EXPECT_NE(board.hash_key(false), beforeCaptureHash);

    board.pop_move(BOARD_B);
    EXPECT_EQ(board.count_in_hand(BOARD_A, Stockfish::WHITE, Stockfish::QUEEN), 0);
    EXPECT_EQ(board.hash_key(false), beforeCaptureHash);
}

TEST_F(EngineTest, ZobristHashUniqueness) {
    Board board;
    std::set<uint64_t> seen_hashes;
    
    board.set_fen(BOARD_A, board.startingFen);
    seen_hashes.insert(board.hash_key(BOARD_A));
    
    auto moves = board.legal_moves(BOARD_A);
    for (const auto& move : moves) {
        board.push_move(BOARD_A, move);
        uint64_t hash = board.hash_key(BOARD_A);
        
        EXPECT_EQ(seen_hashes.count(hash), 0) << "Hash collision detected for move " << board.uci_move(BOARD_A, move);
        seen_hashes.insert(hash);
        
        board.pop_move(BOARD_A);
    }
}

TEST_F(EngineTest, EnPassantCapture) {
    Board board;
    board.set_fen(BOARD_A, "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2");
    
    auto moves = board.legal_moves(BOARD_A);
    Stockfish::Move ep_capture = Stockfish::MOVE_NONE;
    
    for (const auto& m : moves) {
        std::string uci = board.uci_move(BOARD_A, m);
        if (uci == "e5d6") {
            ep_capture = m;
            break;
        }
    }
    
    ASSERT_NE(ep_capture, Stockfish::MOVE_NONE) << "En passant capture should be legal";
    
    board.push_move(BOARD_A, ep_capture);
    std::string fen = board.fen(BOARD_A);
    
    EXPECT_NE(fen.find("3P4"), std::string::npos) << "White pawn should be on d6 after en passant";
    EXPECT_EQ(fen.find("3pP3"), std::string::npos) << "Black pawn on d5 should be captured";
}

TEST_F(EngineTest, Castling) {
    Board board;
    board.set_fen(BOARD_A, "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
    
    auto moves = board.legal_moves(BOARD_A);
    
    bool found_kingside = false;
    bool found_queenside = false;
    
    for (const auto& m : moves) {
        std::string uci = board.uci_move(BOARD_A, m);
        if (uci == "e1g1") found_kingside = true;
        if (uci == "e1c1") found_queenside = true;
    }
    
    EXPECT_TRUE(found_kingside) << "Kingside castling (e1g1) should be legal";
    EXPECT_TRUE(found_queenside) << "Queenside castling (e1c1) should be legal";
}

TEST_F(EngineTest, Promotion) {
    Board board;
    board.set_fen(BOARD_A, "8/P7/8/8/8/8/8/4K2k w - - 0 1");
    
    auto moves = board.legal_moves(BOARD_A);
    
    bool found_queen_promo = false;
    bool found_rook_promo = false;
    bool found_bishop_promo = false;
    bool found_knight_promo = false;
    
    for (const auto& m : moves) {
        std::string uci = board.uci_move(BOARD_A, m);
        if (uci == "a7a8q") found_queen_promo = true;
        if (uci == "a7a8r") found_rook_promo = true;
        if (uci == "a7a8b") found_bishop_promo = true;
        if (uci == "a7a8n") found_knight_promo = true;
    }
    
    // The policy head only knows queen and knight promotions, so those are
    // the only ones the engine's own move lists offer - a rook or bishop
    // promotion stays a legal move for the opponent to play against us.
    EXPECT_TRUE(found_queen_promo) << "Queen promotion should be searched";
    EXPECT_FALSE(found_rook_promo) << "Rook promotion should not be searched";
    EXPECT_FALSE(found_bishop_promo) << "Bishop promotion should not be searched";
    EXPECT_TRUE(found_knight_promo) << "Knight promotion should be searched";
    for (const char* uci : {"a7a8r", "a7a8b"}) {
        std::string text = uci;
        const Stockfish::Move move = Stockfish::UCI::to_move(*board.pos[BOARD_A], text);
        ASSERT_NE(move, Stockfish::MOVE_NONE);
        EXPECT_TRUE(board.is_legal_move(BOARD_A, move)) << uci;
    }
}

TEST_F(EngineTest, TeamLegalMovesSearchQueenAndKnightPromotionsOnly) {
    Board board;
    board.set_fen(BOARD_A, "8/P7/8/8/8/8/8/4K2k w - - 0 1");

    std::set<std::string> promotions;
    for (const auto& [boardNum, move] :
         board.legal_moves(Stockfish::WHITE, false)) {
        if (boardNum == BOARD_A
            && Stockfish::type_of(move) == Stockfish::PROMOTION) {
            promotions.insert(board.uci_move(boardNum, move));
        }
    }

    EXPECT_EQ(promotions, (std::set<std::string>{"a7a8n", "a7a8q"}));
}

TEST_F(EngineTest, PolicySupportsQueenAndKnightPromotionsOnly) {
    Board board;
    board.set_fen(BOARD_A, "8/P7/8/8/8/8/8/4K2k w - - 0 1");

    for (const Stockfish::Move move : board.legal_moves(BOARD_A)) {
        const std::string uci = board.uci_move(BOARD_A, move);
        if (uci == "a7a8q" || uci == "a7a8n") {
            EXPECT_TRUE(is_policy_move_representable(board, BOARD_A, move)) << uci;
        } else if (uci == "a7a8r" || uci == "a7a8b") {
            EXPECT_FALSE(is_policy_move_representable(board, BOARD_A, move)) << uci;
        }
    }
}

TEST_F(EngineTest, MoveUnmakeSymmetry) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    
    std::string initial_fen = board.fen(BOARD_A);
    uint64_t initial_hash = board.hash_key(BOARD_A);
    
    auto moves = board.legal_moves(BOARD_A);
    
    for (const auto& move : moves) {
        board.push_move(BOARD_A, move);
        board.pop_move(BOARD_A);
        
        EXPECT_EQ(board.fen(BOARD_A), initial_fen) << "FEN should match after unmake of " << board.uci_move(BOARD_A, move);
        EXPECT_EQ(board.hash_key(BOARD_A), initial_hash) << "Hash should match after unmake of " << board.uci_move(BOARD_A, move);
    }
}

TEST_F(EngineTest, BughouseMoveIndependence) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);
    board.set_fen(BOARD_B, board.startingFen);
    
    auto moves_b_initial = board.legal_moves(BOARD_B).size();
    
    auto moves_a = board.legal_moves(BOARD_A);
    ASSERT_GT(moves_a.size(), 0);
    
    Stockfish::Move non_capture = Stockfish::MOVE_NONE;
    for (const auto& m : moves_a) {
        std::string uci = board.uci_move(BOARD_A, m);
        if (uci == "e2e4") {
            non_capture = m;
            break;
        }
    }
    ASSERT_NE(non_capture, Stockfish::MOVE_NONE);
    
    board.push_move(BOARD_A, non_capture);
    
    EXPECT_EQ(board.legal_moves(BOARD_B).size(), moves_b_initial) 
        << "Board B move count should not change for non-capture moves on Board A";
    
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::WHITE, Stockfish::PAWN), 0)
        << "No pieces should be added to hand for non-capture moves";
    EXPECT_EQ(board.count_in_hand(BOARD_B, Stockfish::BLACK, Stockfish::PAWN), 0)
        << "No pieces should be added to hand for non-capture moves";
}

TEST_F(EngineTest, SingleBoardForcedMateOnPosition4) {
    Board board;
    board.set(
        "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2"
        "|"
        "r1bk4/ppp1npNp/2nb3B/3B2B1/3P4/2P5/P1P2PPP/R2QK2R[bpp] b KQ");

    EXPECT_EQ(board.side_to_move(BOARD_A), Stockfish::WHITE);
    EXPECT_EQ(board.side_to_move(BOARD_B), Stockfish::BLACK);

    JointActionCandidate rootMateAction;
    int rootMatePly = 0;
    bool rootFound = Agent::find_root_mate(board, Stockfish::WHITE, true, rootMateAction, rootMatePly);
    EXPECT_TRUE(rootFound);
    EXPECT_NE(rootMateAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_A, rootMateAction.moveA), "d1h5");
    EXPECT_EQ(rootMateAction.moveB, Stockfish::MOVE_NONE);

    // Test on starting position (should quickly return false)
    Board startBoard;
    JointActionCandidate startMateAction;
    int startMatePly = 0;
    auto t0 = std::chrono::high_resolution_clock::now();
    bool startFound = Agent::find_root_mate(startBoard, Stockfish::WHITE, true, startMateAction, startMatePly);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Starting position mate search time: " << ms << " ms, found=" << startFound << std::endl;
    EXPECT_FALSE(startFound);
}

TEST_F(EngineTest, CertifiesCandidateWithNoPartnerIntervention) {
    Board board;
    board.set(
        "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2"
        "|"
        "r1bk4/ppp1npNp/2nb3B/3B2B1/3P4/2P5/P1P2PPP/R2QK2R[bpp] b KQ");
    JointActionCandidate candidate;
    int candidatePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, true, candidate, candidatePly));

    Agent::MateSearchBudget budget;
    budget.remainingNodes = SearchParams::INTERNAL_MATE_CERT_NODE_BUDGET;
    int certifiedPly = 0;
    MateCertificateTier tier = MateCertificateTier::NONE;

    EXPECT_TRUE(Agent::certify_mate_candidate(
        board, Stockfish::WHITE, true, candidate, candidatePly,
        budget, certifiedPly, tier));
    EXPECT_EQ(tier, MateCertificateTier::CHECKS_ONLY);
    EXPECT_GT(certifiedPly, 0);
}

namespace {

// Whether every sit in @p line was legal when it was played, with the clock
// charged ply by ply as the search charges it.
::testing::AssertionResult line_sits_within_clock(
    Board board, const std::vector<MateProofPly>& line,
    Stockfish::Color team, TimeState time) {
    Stockfish::Color mover = team;
    for (size_t ply = 0; ply < line.size(); ++ply) {
        const MateProofPly& step = line[ply];
        const bool onA = board.side_to_move(BOARD_A) == mover;
        const bool onB = board.side_to_move(BOARD_B) == ~mover;
        const bool captureA = step.moveA != Stockfish::MOVE_NONE
            && board.is_capture(BOARD_A, step.moveA);
        const bool captureB = step.moveB != Stockfish::MOVE_NONE
            && board.is_capture(BOARD_B, step.moveB);
        const JointActionRules rules{
            onA, onB, time.can_sit(mover),
            onA && board.has_any_legal_move(BOARD_A),
            onB && board.has_any_legal_move(BOARD_B)};
        if (!is_joint_action_legal(
                rules, step.moveA, step.moveB, captureA, captureB)) {
            return ::testing::AssertionFailure()
                << "illegal sit at ply " << ply << " with a lead of "
                << time.lead_ms(mover) << " ms";
        }
        time.advance(mover, onA && onB);
        board.make_moves(step.moveA, step.moveB);
        mover = ~mover;
    }
    return ::testing::AssertionSuccess();
}

constexpr const char* kSatPartnerMate =
    "r2q3r/ppp5/2n1Npkp/3p4/3P4/2P1P3/P1P2PPP/R2QK1NR[PNpppnbbrq] w KQ - 0 2"
    "|"
    "r1bk4/ppp1npNp/2nb3B/3B2B1/3P4/2P5/P1P2PPP/R2QK2R[bpp] b KQ";

}  // namespace

TEST_F(EngineTest, RootMateScanSitsOnlyWhileTheLeadLasts) {
    Board board;
    board.set(kSatPartnerMate);

    // With a lead that covers the whole line, the sat-board proof stands.
    JointActionCandidate action;
    int plyToMate = 0;
    std::vector<MateProofPly> line;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_with_pv(
        board, Stockfish::WHITE,
        TimeState::clocked(Stockfish::WHITE, 10000, 100, 100),
        action, plyToMate, line));
    EXPECT_EQ(board.uci_move(BOARD_A, action.moveA), "d1h5");
    EXPECT_EQ(plyToMate, 9);

    // 250 ms pays for two sits of a line that needs five: the proof above,
    // which the scan used to return on any lead, is not one this clock allows.
    const TimeState shortLead =
        TimeState::clocked(Stockfish::WHITE, 250, 100, 100);
    EXPECT_FALSE(line_sits_within_clock(board, line, Stockfish::WHITE, shortLead));
    // Whatever the scan proves now, it may only sit while the clock allows.
    line.clear();
    if (AgentTreeReuseTestPeer::find_root_mate_with_pv(
            board, Stockfish::WHITE, shortLead, action, plyToMate, line)) {
        EXPECT_TRUE(line_sits_within_clock(board, line, Stockfish::WHITE, shortLead));
    }
}

TEST_F(EngineTest, MateContinuationsReplayOnlyWhileTheLeadCoversThem) {
    Board board;
    board.set(kSatPartnerMate);
    Agent agent;
    JointActionCandidate rootAction;
    int rootPlyToMate = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::find_root_mate_and_retain(
        agent, board, Stockfish::WHITE, true, rootAction, rootPlyToMate));

    Board continuation(board);
    continuation.make_moves(rootAction.moveA, rootAction.moveB);
    continuation.push_move(BOARD_A, continuation.legal_moves(BOARD_A).front());

    JointActionCandidate action;
    int plyToMate = 0;
    ASSERT_TRUE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, continuation, Stockfish::WHITE,
        TimeState::clocked(Stockfish::WHITE, 10000, 100, 100),
        action, plyToMate));
    const int movesLeft = (plyToMate + 1) / 2;
    ASSERT_GE(movesLeft, 2);
    // Exactly the moves the stored line still sits through, then 50 ms short.
    EXPECT_TRUE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, continuation, Stockfish::WHITE,
        TimeState::clocked(Stockfish::WHITE, movesLeft * 100, 100, 100),
        action, plyToMate));
    EXPECT_FALSE(AgentTreeReuseTestPeer::reuse_mate_continuation(
        agent, continuation, Stockfish::WHITE,
        TimeState::clocked(Stockfish::WHITE, movesLeft * 100 - 50, 100, 100),
        action, plyToMate));
}

TEST_F(EngineTest, CertificateTiersFollowTheClock) {
    Board board;
    board.set(kSatPartnerMate);
    JointActionCandidate candidate;
    int candidatePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, true, candidate, candidatePly));

    const auto certify = [&](const TimeState& time, MateCertificateTier& tier) {
        Agent::MateSearchBudget budget;
        budget.remainingNodes = SearchParams::INTERNAL_MATE_CERT_NODE_BUDGET;
        int certifiedPly = 0;
        tier = MateCertificateTier::NONE;
        return Agent::certify_mate_candidate(
            board, Stockfish::WHITE, time, candidate, candidatePly,
            budget, certifiedPly, tier);
    };
    MateCertificateTier tier = MateCertificateTier::NONE;
    EXPECT_TRUE(certify(TimeState::clocked(Stockfish::WHITE, 10000, 100, 100), tier));
    EXPECT_EQ(tier, MateCertificateTier::CHECKS_ONLY);

    // Too short a lead for the sat-board tiers: only the joint tier, which
    // follows the clock, may certify.
    if (certify(TimeState::clocked(Stockfish::WHITE, 250, 100, 100), tier)) {
        EXPECT_EQ(tier, MateCertificateTier::FULL_JOINT);
    }
    // A team that may not sit is never certified a sat-board line.
    EXPECT_FALSE(certify(TimeState::clocked(Stockfish::WHITE, -250, 100, 100), tier));
}

TEST_F(EngineTest, CandidateCertificateRejectsExhaustedRaceScan) {
    Board board;
    board.set(
        "6k1/5ppp/8/8/8/8/8/R5K1[] w - - 0 1"
        "|"
        "7k/8/8/8/8/8/8/K7[] w - - 0 1");
    Stockfish::Move rookMate = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "a1a8") {
            rookMate = move;
            break;
        }
    }
    ASSERT_NE(rookMate, Stockfish::MOVE_NONE);
    const JointActionCandidate candidate(
        rookMate, 1.0f, 0, Stockfish::MOVE_NONE, 1.0f, 0,
        JointActionRules{true, false, true, true, false}, false, false);
    Agent::MateSearchBudget budget;
    budget.remainingNodes = 0;
    int certifiedPly = 0;
    MateCertificateTier tier = MateCertificateTier::NONE;

    EXPECT_FALSE(Agent::certify_mate_candidate(
        board, Stockfish::WHITE, true, candidate, 1,
        budget, certifiedPly, tier));
    EXPECT_EQ(budget.remainingNodes, 0U);
    EXPECT_EQ(tier, MateCertificateTier::NONE);
}

TEST_F(EngineTest, CertifiesBoundedPartnerInterventions) {
    Board board;
    board.set(
        "7k/8/4K3/8/8/8/5Q2/6R1[] w - - 0 1"
        "|"
        "7k/8/8/1N6/8/1N1N4/8/KN1N4[] w - - 0 1");
    ASSERT_GT(board.legal_moves(BOARD_B).size(), 24U);
    Stockfish::Move queenCheck = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "f2f8") {
            queenCheck = move;
            break;
        }
    }
    ASSERT_NE(queenCheck, Stockfish::MOVE_NONE);
    const JointActionCandidate candidate(
        queenCheck, 1.0f, 0, Stockfish::MOVE_NONE, 1.0f, 0,
        JointActionRules{true, false, true, true, false}, false, false);
    Agent::MateSearchBudget budget;
    budget.remainingNodes = SearchParams::INTERNAL_MATE_CERT_NODE_BUDGET;
    int certifiedPly = 0;
    MateCertificateTier tier = MateCertificateTier::NONE;

    EXPECT_TRUE(Agent::certify_mate_candidate(
        board, Stockfish::WHITE, true, candidate, 3,
        budget, certifiedPly, tier));
    EXPECT_EQ(tier, MateCertificateTier::REDUCED_PARTNER);
    EXPECT_EQ(certifiedPly, 3);
}

TEST_F(EngineTest, CandidateCertificateRejectsInterventionOverflow) {
    Board board;
    board.set(
        "7k/8/4K3/8/8/8/5Q2/6R1[] w - - 0 1"
        "|"
        "7k/8/8/8/8/8/8/K7[QR] w - - 0 1");
    ASSERT_GT(
        board.checking_moves(BOARD_B).size(),
        static_cast<size_t>(
            SearchParams::INTERNAL_MATE_CERT_MAX_PARTNER_INTERVENTIONS));
    Stockfish::Move queenCheck = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "f2f8") {
            queenCheck = move;
            break;
        }
    }
    ASSERT_NE(queenCheck, Stockfish::MOVE_NONE);
    const JointActionCandidate candidate(
        queenCheck, 1.0f, 0, Stockfish::MOVE_NONE, 1.0f, 0,
        JointActionRules{true, false, true, true, false}, false, false);
    Agent::MateSearchBudget budget;
    budget.remainingNodes = 100;
    int certifiedPly = 0;
    MateCertificateTier tier = MateCertificateTier::NONE;

    EXPECT_FALSE(Agent::certify_mate_candidate(
        board, Stockfish::WHITE, true, candidate, 3,
        budget, certifiedPly, tier));
    EXPECT_EQ(tier, MateCertificateTier::NONE);
    EXPECT_EQ(certifiedPly, 0);
}

TEST_F(EngineTest, JointForcedMateWithOnlyOneBoardOnTurn) {
    Board board;
    board.set(
        "r6k/6pp/8/8/8/8/5Q2/4KR2[] w - - 0 1"
        "|"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1");

    ASSERT_EQ(board.side_to_move(BOARD_A), Stockfish::WHITE);
    ASSERT_EQ(board.side_to_move(BOARD_B), Stockfish::WHITE);

    Stockfish::Move queenCheck = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "f2f8") {
            queenCheck = move;
            break;
        }
    }
    ASSERT_NE(queenCheck, Stockfish::MOVE_NONE);
    ASSERT_TRUE(board.gives_check(BOARD_A, queenCheck));

    JointActionCandidate mateAction;
    int matePly = 0;
    EXPECT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, true, mateAction, matePly));
    EXPECT_TRUE(mateAction.moveA != Stockfish::MOVE_NONE
                || mateAction.moveB != Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_A, mateAction.moveA), "f2f8");
    EXPECT_EQ(mateAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(matePly, 3);
}

TEST_F(EngineTest, JointForcedMateAccountsForCrossBoardDefense) {
    Board board;
    board.set(
        "r6k/6pp/8/8/8/8/5Q2/4KR2[] w - - 0 1"
        "|"
        "7k/8/8/8/8/8/n7/R6K[] w - - 0 1");

    auto find_move = [&](int boardNum, const std::string& uci) {
        for (Stockfish::Move move : board.legal_moves(boardNum)) {
            if (board.uci_move(boardNum, move) == uci) {
                return move;
            }
        }
        return Stockfish::MOVE_NONE;
    };

    const Stockfish::Move queenCheck = find_move(BOARD_A, "f2f8");
    ASSERT_NE(queenCheck, Stockfish::MOVE_NONE);
    board.make_moves(queenCheck, Stockfish::MOVE_NONE);

    const Stockfish::Move forcedRookCapture = find_move(BOARD_A, "a8f8");
    const Stockfish::Move partnerKnightCapture = find_move(BOARD_B, "a1a2");
    ASSERT_NE(forcedRookCapture, Stockfish::MOVE_NONE);
    ASSERT_NE(partnerKnightCapture, Stockfish::MOVE_NONE);
    board.make_moves(forcedRookCapture, partnerKnightCapture);
    EXPECT_EQ(board.count_in_hand(
        BOARD_A, Stockfish::BLACK, Stockfish::KNIGHT), 1);

    const Stockfish::Move rookCheck = find_move(BOARD_A, "f1f8");
    ASSERT_NE(rookCheck, Stockfish::MOVE_NONE);
    board.make_moves(rookCheck, Stockfish::MOVE_NONE);
    EXPECT_FALSE(board.is_checkmate(Stockfish::BLACK, false));
    board.unmake_moves(rookCheck, Stockfish::MOVE_NONE);
    board.unmake_moves(forcedRookCapture, partnerKnightCapture);
    board.unmake_moves(queenCheck, Stockfish::MOVE_NONE);

    JointActionCandidate mateAction;
    int matePly = 0;
    EXPECT_FALSE(Agent::find_root_mate(
        board, Stockfish::WHITE, true, mateAction, matePly));
}

TEST_F(EngineTest, CandidateCertificateRejectsCrossBoardDefense) {
    Board board;
    board.set(
        "r6k/6pp/8/8/8/8/5Q2/4KR2[] w - - 0 1"
        "|"
        "7k/8/8/8/8/8/n7/R6K[] w - - 0 1");
    Stockfish::Move queenCheck = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "f2f8") {
            queenCheck = move;
            break;
        }
    }
    ASSERT_NE(queenCheck, Stockfish::MOVE_NONE);
    const JointActionCandidate candidate(
        queenCheck, 1.0f, 0, Stockfish::MOVE_NONE, 1.0f, 0,
        JointActionRules{true, false, true, true, false}, false, false);
    Agent::MateSearchBudget budget;
    budget.remainingNodes = SearchParams::INTERNAL_MATE_CERT_NODE_BUDGET;
    int certifiedPly = 0;
    MateCertificateTier tier = MateCertificateTier::NONE;

    EXPECT_FALSE(Agent::certify_mate_candidate(
        board, Stockfish::WHITE, true, candidate, 3,
        budget, certifiedPly, tier));
    EXPECT_EQ(tier, MateCertificateTier::NONE);
    EXPECT_EQ(certifiedPly, 0);
}

namespace {

// Board A: 1.Kf7 Kh7 2.Rh1#, a mate with no capture in it. Board B: our
// partner (black) is on turn, so white's team is on turn on both boards.
// Inert: bare kings, nothing there can ever be captured. Leaky: our partner's
// knight on a1 is lost to Rc1 and Rxa1 (or axb3 / Rxc2 if it runs) once the
// opponents get two moves there, and a knight in the defender's hand blocks
// the rook's check on the h-file.
constexpr const char* kQuietMateBoardA = "7k/8/5K2/8/8/8/8/R7[] w - - 0 1";
constexpr const char* kInertBoardB = "7k/8/8/8/8/8/8/K7[] b - - 0 1";
constexpr const char* kLeakyBoardB = "2R5/8/8/7k/8/8/P7/n6K[] b - - 0 1";

struct BehindCertificate {
    bool certified = false;
    MateCertificateTier tier = MateCertificateTier::NONE;
    JointActionCandidate action;
    int plyToMate = 0;
    bool budgetSpent = false;
};

// Certifies 1.Kf7 as a probe would hand it over - sitting board B - under a
// white-team lead of @p leadMs at 100 ms a move for both teams.
BehindCertificate certify_quiet_mate(const char* boardB, int64_t leadMs) {
    Board board;
    board.set(std::string(kQuietMateBoardA) + "|" + boardB);
    Stockfish::Move kingStep = Stockfish::MOVE_NONE;
    for (Stockfish::Move move : board.legal_moves(BOARD_A)) {
        if (board.uci_move(BOARD_A, move) == "f6f7") {
            kingStep = move;
        }
    }
    EXPECT_NE(kingStep, Stockfish::MOVE_NONE);
    const JointActionCandidate probeCandidate(
        kingStep, 1.0f, 0, Stockfish::MOVE_NONE, 1.0f, 0,
        JointActionRules{true, true, true, true, true}, false, false);
    Agent::MateSearchBudget budget;
    budget.remainingNodes = 4'000'000;
    BehindCertificate result;
    result.certified = Agent::certify_mate_candidate(
        board, Stockfish::WHITE,
        TimeState::clocked(Stockfish::WHITE, leadMs, 100, 100),
        probeCandidate, 3, budget, result.plyToMate, result.tier, nullptr,
        &result.action);
    result.budgetSpent = budget.exhausted || budget.remainingNodes == 0;
    EXPECT_EQ(board.fen(BOARD_A) + "|" + board.fen(BOARD_B),
              [&] {
                  Board fresh;
                  fresh.set(std::string(kQuietMateBoardA) + "|" + boardB);
                  return fresh.fen(BOARD_A) + "|" + fresh.fen(BOARD_B);
              }());
    return result;
}

}  // namespace

// Behind on time, the defenders may sit board A and spend their lead on
// board B, and white has to move there each time. With nothing on board B
// to capture or mate with, that only delays the mate: it is a mate however
// far behind white is, and the joint tier, which plays the real clock, says
// so. The probe's sit on board B is illegal here, so the certified action
// pairs Kf7 with a move there.
TEST_F(EngineTest, CertifiesAMateBehindOnTimeWhenTheOtherBoardIsInert) {
    for (const int64_t leadMs : {-300, 0}) {
        SCOPED_TRACE(leadMs);
        const BehindCertificate result = certify_quiet_mate(kInertBoardB, leadMs);
        ASSERT_TRUE(result.certified);
        EXPECT_EQ(result.tier, MateCertificateTier::FULL_JOINT);
        Board board;
        board.set(std::string(kQuietMateBoardA) + "|" + kInertBoardB);
        EXPECT_EQ(board.uci_move(BOARD_A, result.action.moveA), "f6f7");
        EXPECT_NE(result.action.moveB, Stockfish::MOVE_NONE);
        EXPECT_GE(result.plyToMate, 3);
    }
}

// The same capture-free line is no mate once the opponents get the two
// moves on board B it takes to win the knight: whether they buy them with a
// lead or white hands them over by having to move there, the knight comes
// to the defender's hand and blocks the h-file. A line with no capture in it
// is not a proof while the other board can still feed a defence. Its fixed
// test position is the probe's: Fairy finds this mate on board A alone.
TEST_F(EngineTest, RejectsACaptureFreeMateTheOtherBoardFeedsADefenceTo) {
    // Level, the solver refutes the line outright. Behind, the defenders'
    // waiting multiplies the lines past this budget; out of nodes is no
    // certificate either, which is all a caller acts on.
    const BehindCertificate level = certify_quiet_mate(kLeakyBoardB, 0);
    EXPECT_FALSE(level.certified);
    EXPECT_FALSE(level.budgetSpent);
    const BehindCertificate behind = certify_quiet_mate(kLeakyBoardB, -300);
    EXPECT_FALSE(behind.certified);
    EXPECT_EQ(behind.tier, MateCertificateTier::NONE);
    // Far enough ahead to sit board B through the whole line, the knight
    // never comes under fire and the single-board proof stands.
    const BehindCertificate ahead = certify_quiet_mate(kLeakyBoardB, 1000);
    EXPECT_TRUE(ahead.certified);
    EXPECT_EQ(ahead.tier, MateCertificateTier::CHECKS_ONLY);
}

// The exact edge on the leaky board. At 100 ms white sits board B for Kf7
// and is then level: the defenders may not sit, Kh7 is forced, and Rh1+
// beside a king move leaves black's partner on turn with nothing to capture.
// At 99 ms the sit leaves the defenders 1 ms ahead: they wait on board A,
// white has to move on board B, Rc1 follows, and the knight is lost in time
// to block. The sat-board rule would ask for 300 ms; the clock needs 100.
TEST_F(EngineTest, CertificateFollowsTheClockToTheMillisecond) {
    const BehindCertificate atEdge = certify_quiet_mate(kLeakyBoardB, 100);
    EXPECT_TRUE(atEdge.certified);
    EXPECT_EQ(atEdge.tier, MateCertificateTier::FULL_JOINT);
    const BehindCertificate short1 = certify_quiet_mate(kLeakyBoardB, 99);
    EXPECT_FALSE(short1.certified);
    EXPECT_FALSE(short1.budgetSpent);
}

TEST_F(EngineTest, JointForcedMateBudgetExhaustionIsConservative) {
    Board board;
    board.set(
        "r6k/6pp/8/8/8/8/5Q2/4KR2[] w - - 0 1"
        "|"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] b KQkq - 0 1");

    const uint64_t hashBefore = board.hash_key(false);
    JointActionCandidate mateAction;
    int matePly = 0;
    EXPECT_FALSE(Agent::find_root_mate(
        board, Stockfish::WHITE, false, mateAction, matePly, 1));
    EXPECT_EQ(board.hash_key(false), hashBefore);
}

TEST_F(EngineTest, ImmediateMateIn1DetectedInAllModesAndTurnConfigurations) {
    // 1. Capture Mate in 1 on Board A, Board B not on turn (Team White)
    // Board A has Scholar's mate: 1. Qxf7#
    // Board B is Black to move (not our turn)
    {
        Board board;
        board.set(
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
            "|"
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");

        // Test in 'go' mode (teamHasTimeAdvantage = false)
        JointActionCandidate mateGo;
        int plyGo = 0;
        bool foundGo = Agent::find_root_mate(board, Stockfish::WHITE, false, mateGo, plyGo);
        EXPECT_TRUE(foundGo);
        EXPECT_EQ(board.uci_move(BOARD_A, mateGo.moveA), "h5f7");
        EXPECT_EQ(mateGo.moveB, Stockfish::MOVE_NONE);
        EXPECT_EQ(plyGo, 1);

        // Test in 'sit' mode (teamHasTimeAdvantage = true)
        JointActionCandidate mateSit;
        int plySit = 0;
        bool foundSit = Agent::find_root_mate(board, Stockfish::WHITE, true, mateSit, plySit);
        EXPECT_TRUE(foundSit);
        EXPECT_EQ(board.uci_move(BOARD_A, mateSit.moveA), "h5f7");
        EXPECT_EQ(mateSit.moveB, Stockfish::MOVE_NONE);
        EXPECT_EQ(plySit, 1);
    }

    // 2. Mate in 1 on Board B for Team White (White on A, Black on B)
    // Board A is Black to move (not our turn)
    // Board B is Black to move (our turn for partner) with Fool's mate: 1... Qh4#
    {
        Board board;
        board.set(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
            "|"
            "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2");

        JointActionCandidate mateGo;
        int plyGo = 0;
        bool foundGo = Agent::find_root_mate(board, Stockfish::WHITE, false, mateGo, plyGo);
        EXPECT_TRUE(foundGo);
        EXPECT_EQ(mateGo.moveA, Stockfish::MOVE_NONE);
        EXPECT_EQ(board.uci_move(BOARD_B, mateGo.moveB), "d8h4");

        JointActionCandidate mateSit;
        int plySit = 0;
        bool foundSit = Agent::find_root_mate(board, Stockfish::WHITE, true, mateSit, plySit);
        EXPECT_TRUE(foundSit);
        EXPECT_EQ(mateSit.moveA, Stockfish::MOVE_NONE);
        EXPECT_EQ(board.uci_move(BOARD_B, mateSit.moveB), "d8h4");
    }

    // 3. Both boards on turn with non-capture drop mate in 1 on Board A: Q@f7#
    // Board A is White to move (Q@f7#)
    // Board B is Black to move (our turn)
    {
        Board board;
        board.set(
            "r1bqkb1r/ppppp1pp/2n5/8/2B1P3/8/PPPP1PPP/RNBQK1NR[Q] w KQkq - 0 1"
            "|"
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

        // In 'sit' mode (time advantage): (Q@f7#, pass) is legal and selected
        JointActionCandidate mateSit;
        int plySit = 0;
        bool foundSit = Agent::find_root_mate(board, Stockfish::WHITE, true, mateSit, plySit);
        EXPECT_TRUE(foundSit);
        EXPECT_EQ(board.uci_move(BOARD_A, mateSit.moveA), "Q@f7");
        EXPECT_EQ(mateSit.moveB, Stockfish::MOVE_NONE);

        // In 'go' mode (no time advantage): non-capture on A with pass on B is not legal,
        // so joint action (Q@f7#, legalMoveOnB) is selected and immediately delivers mate
        JointActionCandidate mateGo;
        int plyGo = 0;
        bool foundGo = Agent::find_root_mate(board, Stockfish::WHITE, false, mateGo, plyGo);
        EXPECT_TRUE(foundGo);
        EXPECT_EQ(board.uci_move(BOARD_A, mateGo.moveA), "Q@f7");
        EXPECT_NE(mateGo.moveB, Stockfish::MOVE_NONE);
    }
}

// Regression for Chess.com match 182144901205/182144901207. White has just
// mated on Board A, but its down-time partner still has to move on Board B.
// Captures such as Qxd2 would feed Black a bishop for B@d8, so the engine must
// return a quiet mate-preserving move instead of treating the root as already
// terminal and emitting bestmove (none).
TEST_F(EngineTest, DownTimeTeamMustPreserveMateBeforeRootIsTerminal) {
    Board board;
    board.set(
        "r1k1Q3/ppp3pp/3Pp1np/b2p4/8/2P1P3/PP1Q1PPP/R3K1R1[P] b Q - 0 27|"
        "r4knr/p1p3pp/2p1Pp2/6B1/1b1qp1b1/2N5/PPPBPPBP/R1BK3R[NNNqrbnnp] b - - 3 17");

    ASSERT_TRUE(board.is_checkmate(Stockfish::BLACK, true));
    ASSERT_FALSE(board.legal_moves(Stockfish::WHITE, false).empty());

    JointActionCandidate mateAction;
    int matePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, false, mateAction, matePly));
    EXPECT_EQ(mateAction.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(mateAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_FALSE(board.is_capture(BOARD_B, mateAction.moveB));
    EXPECT_EQ(matePly, 1);
}

// Regression: is_checkmate() identifies a team by the color it plays on Board A,
// so a mate delivered on Board B must be tested with the attacker's own team id.
// Using ~attackerColor there searched for a mate against our own team, which both
// hid every Board B mate and reported our own losses as forced wins.
TEST_F(EngineTest, SingleBoardForcedMateFoundOnBoardB) {
    // Same forced mate as SingleBoardForcedMateOnPosition4, mirrored onto Board B
    // so that our partner (Black) is the attacker.
    Board board;
    board.set(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        "|"
        "r2qk1nr/p1p2ppp/2p1p3/3p4/3P4/2N1nPKP/PPP5/R2Q3R[pnPPPNBBRQ] b kq - 0 2");

    EXPECT_EQ(board.side_to_move(BOARD_A), Stockfish::WHITE);
    EXPECT_EQ(board.side_to_move(BOARD_B), Stockfish::BLACK);

    JointActionCandidate mateAction;
    int matePly = 0;
    bool found = Agent::find_root_mate(board, Stockfish::WHITE, true, mateAction, matePly);
    EXPECT_TRUE(found);
    EXPECT_EQ(mateAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, mateAction.moveB), "d8h4");
    EXPECT_EQ(matePly, 9);
}

// A quiet capture can be the first move of a mate on the partner board. Both
// queen captures send a black knight to Board B, enabling
// N@f2+ Bxf2 Nxf2# after Black's forced intervening move on Board A.
TEST_F(EngineTest, RootMateScanFindsCrossBoardCaptureFeedMate) {
    Board board;
    board.set(
        "r2q1r2/p1p2pkp/3n1bp1/7n/3P2Qn/7P/PPPp1PP1/4R1K1[QRBNr] w - - 0 1"
        "|"
        "r4q1k/ppp2p1p/2P2Nnp/4p3/8/2N1Bq~1b/PPPPB2P/R1BKR2n~[NPPPpbb] b - - 0 1");
    const std::string originalFenA = board.fen(BOARD_A);
    const std::string originalFenB = board.fen(BOARD_B);

    JointActionCandidate mateAction;
    int matePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, true, mateAction, matePly, 2000));
    ASSERT_NE(mateAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(mateAction.moveB, Stockfish::MOVE_NONE);
    const std::string feedMove = board.uci_move(BOARD_A, mateAction.moveA);
    EXPECT_EQ(feedMove, "g4h4");
    EXPECT_EQ(matePly, 5);

    // Probing every capture and reply must leave the caller's board untouched.
    EXPECT_EQ(board.fen(BOARD_A), originalFenA);
    EXPECT_EQ(board.fen(BOARD_B), originalFenB);

    // With h4 empty, the equivalent Qxh5 knight feed must also be recognized.
    Board alternate;
    alternate.set(
        "r2q1r2/p1p2pkp/3n1bp1/7n/3P2Q1/7P/PPPp1PP1/4R1K1[QRBNr] w - - 0 1"
        "|"
        "r4q1k/ppp2p1p/2P2Nnp/4p3/8/2N1Bq~1b/PPPPB2P/R1BKR2n~[NPPPpbb] b - - 0 1");
    JointActionCandidate alternateMate;
    int alternateMatePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        alternate, Stockfish::WHITE, true,
        alternateMate, alternateMatePly, 2000));
    ASSERT_NE(alternateMate.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(alternate.uci_move(BOARD_A, alternateMate.moveA), "g4h5");
    EXPECT_EQ(alternateMate.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(alternateMatePly, 5);

    // Swapping the physical boards changes the team id from White to Black,
    // but must not change the proof or let A-to-B candidates starve B-to-A.
    Board swapped;
    swapped.set(
        "r4q1k/ppp2p1p/2P2Nnp/4p3/8/2N1Bq~1b/PPPPB2P/R1BKR2n~[NPPPpbb] b - - 0 1"
        "|"
        "r2q1r2/p1p2pkp/3n1bp1/7n/3P2Qn/7P/PPPp1PP1/4R1K1[QRBNr] w - - 0 1");
    JointActionCandidate swappedMate;
    int swappedMatePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        swapped, Stockfish::BLACK, true, swappedMate, swappedMatePly, 2000));
    EXPECT_EQ(swappedMate.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(swappedMate.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(swapped.uci_move(BOARD_B, swappedMate.moveB), "g4h4");
    EXPECT_EQ(swappedMatePly, 5);
}

// A proven capture-feed mate must not make the prepass return before checking
// for a shorter mate that is already available on either board.
TEST_F(EngineTest, RootMateScanPrefersShortestDirectMateOverCaptureFeed) {
    Board queenDropOnA;
    queenDropOnA.set(
        "r1bq1b1r/ppp1k1pp/3npp2/4N1B1/3Q4/2N2N2/PPP2KPP/R6R[NQqbnPPP] w - - 0 1"
        "|"
        "r1b1k2r/ppp2ppp/2p1p3/6B1/B2nn3/2P1P3/P4PPP/R1B1K2R[pPP] b kq - 0 1");
    JointActionCandidate mateOnA;
    int matePlyOnA = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        queenDropOnA, Stockfish::WHITE, true,
        mateOnA, matePlyOnA, 15000));
    ASSERT_NE(mateOnA.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(queenDropOnA.uci_move(BOARD_A, mateOnA.moveA), "Q@f7")
        << "reported ply " << matePlyOnA;
    EXPECT_EQ(mateOnA.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(matePlyOnA, 5);

    Board queenDropOnB;
    queenDropOnB.set(
        "r2q1rk1/ppp1bpBp/3p4/3B4/3pP3/1B1P4/PPP2PPP/R2b1RK1[NNNnnp] b - - 0 1"
        "|"
        "r2q1r1k/p1pb1pnp/2pbp2N/3n4/3Pp2P/2B1P3/PPP2PP1/R2QK2R[Qp] w KQ - 0 1");
    JointActionCandidate mateOnB;
    int matePlyOnB = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        queenDropOnB, Stockfish::BLACK, true,
        mateOnB, matePlyOnB, 15000));
    EXPECT_EQ(mateOnB.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(mateOnB.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(queenDropOnB.uci_move(BOARD_B, mateOnB.moveB), "Q@g8")
        << "reported ply " << matePlyOnB;
    EXPECT_EQ(matePlyOnB, 3);
}

TEST_F(EngineTest, RootMateScanFindsDeepBishopCaptureFeedMate) {
    Board board;
    board.set(
        "r4r2/1ppbn1pk/p3p2q/3pRn1B/5pP1/1BPP4/P1PB1PPP/1R4K1[QNp] b - - 0 1"
        "|"
        "rnbN1b1r/pppk1Ppp/4pp2/4p3/4B3/8/PPPn1PPP/R3K1NR[QNPqb] w - - 0 1");

    JointActionCandidate mateAction;
    int matePly = 0;
    // Seven plies deep behind a queen capture, so this one needs the budget of
    // an ordinary timed search rather than the minimum allocation a few-hundred
    // node self-play search receives.
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::BLACK, true,
        mateAction, matePly, SearchParams::MATE_SEARCH_NODE_BUDGET));
    ASSERT_NE(mateAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_A, mateAction.moveA), "h6h5");
    EXPECT_EQ(mateAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(matePly, 7);
}

TEST_F(EngineTest, RootForcedLossScanProvesEveryDefenseAndSelectsDelay) {
    Board board;
    board.set(
        "rQ2k2r/p1B1qppp/b1p1pn2/3p4/3P4/2PbPNB1/PR2NPPP/3Q1K1R[Npn] b - - 0 1"
        "|"
        "r1b2k1r/pp3ppp/3p4/1N1Pq3/6n1/B5P1/P1P2PPP/3R1RK1[BPPbnpp] b - - 0 1");
    const std::string originalFenA = board.fen(BOARD_A);
    const std::string originalFenB = board.fen(BOARD_B);

    JointActionCandidate delayingAction;
    int lossPly = 0;
    ASSERT_TRUE(Agent::find_root_forced_loss(
        board, Stockfish::BLACK, false,
        delayingAction, lossPly, 40000));
    EXPECT_NE(delayingAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(delayingAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_TRUE(board.is_legal_move(BOARD_A, delayingAction.moveA));
    EXPECT_GT(lossPly, 0);
    EXPECT_EQ(board.fen(BOARD_A), originalFenA);
    EXPECT_EQ(board.fen(BOARD_B), originalFenB);

    JointActionCandidate unprovenAction;
    int unprovenPly = 0;
    EXPECT_FALSE(Agent::find_root_forced_loss(
        board, Stockfish::BLACK, false,
        unprovenAction, unprovenPly, 1));
    EXPECT_EQ(board.fen(BOARD_A), originalFenA);
    EXPECT_EQ(board.fen(BOARD_B), originalFenB);

    Board safePosition;
    JointActionCandidate falseLossAction;
    int falseLossPly = 0;
    EXPECT_FALSE(Agent::find_root_forced_loss(
        safePosition, Stockfish::WHITE, true,
        falseLossAction, falseLossPly, 2000));
}

TEST_F(EngineTest, RootLossScanRetainsLosingActionWhenAnotherIsUnproven) {
    Board board;
    board.set(
        "5rk1/ppp2ppp/8/2b5/3q1B2/3r1BP1/P4PP1/1R3RK1 w - - 0 1"
        "|"
        "rnbqkb1R/ppp1ppp1/6p1/3pN1p1/3Pn3/5Nb1/PPP1P1PK/R1BQ1B2 w - - 0 1");
    const std::string originalFenA = board.fen(BOARD_A);
    const std::string originalFenB = board.fen(BOARD_B);

    std::vector<RootLossProof> proofs;
    EXPECT_FALSE(Agent::find_root_loss_proofs(
        board, Stockfish::BLACK, false, proofs, 40000));

    ASSERT_EQ(proofs.size(), 1);
    EXPECT_EQ(proofs[0].action.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(proofs[0].action.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, proofs[0].action.moveB), "h2g1");
    EXPECT_GT(proofs[0].plyToMate, 0);
    EXPECT_EQ(board.fen(BOARD_A), originalFenA);
    EXPECT_EQ(board.fen(BOARD_B), originalFenB);

    Board swapped;
    swapped.set(originalFenB + "|" + originalFenA);
    proofs.clear();
    EXPECT_FALSE(Agent::find_root_loss_proofs(
        swapped, Stockfish::WHITE, false, proofs, 40000));
    ASSERT_EQ(proofs.size(), 1);
    ASSERT_NE(proofs[0].action.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(swapped.uci_move(BOARD_A, proofs[0].action.moveA), "h2g1");
    EXPECT_EQ(proofs[0].action.moveB, Stockfish::MOVE_NONE);
}

// Regression for game 183149301015. With both boards live, this root
// has 7,606 legal joint actions. Dividing the reverse-mate budget across all of
// them gave the MCTS favourite only a few hundred probes, so 21...Nxd1 paired
// with 15.Nxg7+ survived the safety scan despite allowing the forced mating
// attack beginning exf7+ and a knight drop on e5.
TEST_F(EngineTest, RootLossScanConcentratesBudgetOnWideRootFavourite) {
    Board board;
    board.set(
        "r2qk2r/ppp1bppp/4P3/8/3P1N1n/7B/PPP2nPP/R1BQ2K1[Bn] b kq - 1 21"
        "|"
        "rnbqk1r1/ppp1ppbp/7p/b3P2N/3Pp3/2N5/PPP2PPP/R2QKBNR[RPpp] w KQq - 2 15");

    JointActionCandidate blunder;
    blunder.moveA = find_move(board, BOARD_A, "f2d1");
    blunder.moveB = find_move(board, BOARD_B, "h5g7");
    ASSERT_NE(blunder.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(blunder.moveB, Stockfish::MOVE_NONE);
    const std::string signatureBefore = Agent::board_signature(board);

    std::vector<RootLossProof> proofs;
    const std::vector<JointActionCandidate> preferredActions{blunder};
    Agent::find_root_loss_proofs(
        board, Stockfish::BLACK, false, proofs, 3000000,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(800),
        nullptr, &preferredActions);

    const auto proof = std::find_if(
        proofs.begin(), proofs.end(), [&](const RootLossProof& candidate) {
            return candidate.action.moveA == blunder.moveA
                && candidate.action.moveB == blunder.moveB;
        });
    ASSERT_NE(proof, proofs.end());
    EXPECT_GT(proof->plyToMate, 1);
    ASSERT_EQ(proof->principalVariation.size(),
              static_cast<size_t>(proof->plyToMate));
    EXPECT_EQ(board.uci_move(BOARD_A, proof->principalVariation[0].moveA),
              "f2d1");
    EXPECT_EQ(board.uci_move(BOARD_B, proof->principalVariation[0].moveB),
              "h5g7");

    Board proofLine(board);
    for (const MateProofPly& ply : proof->principalVariation) {
        if (ply.moveA != Stockfish::MOVE_NONE) {
            ASSERT_TRUE(proofLine.is_legal_move(BOARD_A, ply.moveA));
        }
        if (ply.moveB != Stockfish::MOVE_NONE) {
            ASSERT_TRUE(proofLine.is_legal_move(BOARD_B, ply.moveB));
        }
        proofLine.make_moves(ply.moveA, ply.moveB);
    }
    EXPECT_TRUE(proofLine.is_checkmate(Stockfish::BLACK, false));
    EXPECT_EQ(Agent::board_signature(board), signatureBefore);
}

// Regression for game 183185901749/183185901751. N@g5/P@e2 lets the
// time-ahead opponent sit on Board A and play B@c6+ on Board B. Every check
// evasion loses the queen on d5; its transfer enables Q@f2# on Board A.
TEST_F(EngineTest, RootLossScanRejectsWaitingBishopSkewerQueenFeed) {
    Board board;
    board.set(
        "3qkb1r/1rp1pbpp/p1p5/3p4/3P2n1/2NP1N2/PP4PP/"
        "R1BQ1K1R[Np] w k - 0 15|"
        "r3k1nr/p1p2ppp/b3p3/3qN3/3Pp3/2P5/P1P2PPP/"
        "R1BQK2R[BBPPPbnnp] b KQkq - 2 10");

    JointActionCandidate blunder;
    blunder.moveA = find_move(board, BOARD_A, "N@g5");
    blunder.moveB = find_move(board, BOARD_B, "P@e2");
    ASSERT_NE(blunder.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(blunder.moveB, Stockfish::MOVE_NONE);

    std::vector<RootLossProof> proofs;
    const std::vector<JointActionCandidate> preferredActions{blunder};
    Agent::find_root_loss_proofs(
        board, Stockfish::WHITE, false, proofs, 3000000,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(800),
        nullptr, &preferredActions);

    const auto proof = std::find_if(
        proofs.begin(), proofs.end(), [&](const RootLossProof& candidate) {
            return candidate.action.moveA == blunder.moveA
                && candidate.action.moveB == blunder.moveB;
        });
    ASSERT_NE(proof, proofs.end());
    ASSERT_GE(proof->principalVariation.size(), 4u);
    EXPECT_EQ(proof->principalVariation[0].moveA, blunder.moveA);
    EXPECT_EQ(proof->principalVariation[0].moveB, blunder.moveB);
    EXPECT_EQ(proof->principalVariation[1].moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(proof->principalVariation[1].moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(
                  BOARD_B, proof->principalVariation[1].moveB),
              "B@c6");
}

TEST_F(EngineTest, RootLossScanRespectsImmediateCaptureFeedMateRace) {
    Board board;
    board.set(
        "r1bq1b1r/ppp1k1pp/2B1pn2/2B1N3/3Pp3/2N5/PPP2PPP/R1BbK2R[PBqnnp] b - - 0 1"
        "|"
        "r1b1k2r/p4ppp/2p1pP2/3p4/4n3/4PN2/PPPQ1PPP/RN2K2R[Qp] b - - 0 1");

    for (bool teamHasTimeAdvantage : {false, true}) {
        std::vector<RootLossProof> proofs;
        Agent::find_root_loss_proofs(
            board, Stockfish::BLACK, teamHasTimeAdvantage,
            proofs, 100000);

        std::set<std::string> losingMoves;
        for (const RootLossProof& proof : proofs) {
            if (proof.action.moveA != Stockfish::MOVE_NONE) {
                losingMoves.insert(board.uci_move(
                    BOARD_A, proof.action.moveA));
            }
        }
        EXPECT_TRUE(losingMoves.contains("P@d6"));
        EXPECT_TRUE(losingMoves.contains("N@d6"));
        EXPECT_TRUE(losingMoves.contains("Q@d6"));
        EXPECT_FALSE(losingMoves.contains("d8d6"));
    }
}

// Regression for mate benchmark position 1. After Black plays B@c6 on Board B,
// White can capture either knight with the queen. That capture supplies a
// knight to Black on Board A, where N@f3 is immediately decisive.
TEST_F(EngineTest, DetectsKnightCaptureFeedAfterBc6) {
    Board board;
    board.set(
        "r1b1k2r/ppp1qp1p/2P1pp1p/3p2n1/3P4/2P1N3/P1P1NPPP/R1BQKB1R[Bp] b KQkq - 0 1"
        "|"
        "r1b1kb1r/pppnq2p/4p1p1/6N1/3P4/2n2Q2/P1P1nPPP/R1B2R1K[PPNb] b kq - 0 1");

    std::vector<Stockfish::Move> losingDrops;
    for (const std::string defense : {"B@c6", "B@h5", "B@c4", "e7g7"}) {
        Board defended(board);
        const Stockfish::Move bishopDrop = find_move(
            defended, BOARD_B, defense);
        ASSERT_NE(bishopDrop, Stockfish::MOVE_NONE) << defense;
        defended.push_move(BOARD_B, bishopDrop);

        JointActionCandidate mateAction;
        int matePly = 0;
        ASSERT_TRUE(Agent::find_root_mate(
            defended, Stockfish::BLACK, true,
            mateAction, matePly, 100000)) << defense;
        EXPECT_EQ(mateAction.moveA, Stockfish::MOVE_NONE);
        ASSERT_NE(mateAction.moveB, Stockfish::MOVE_NONE);
        const std::string capture = defended.uci_move(
            BOARD_B, mateAction.moveB);
        EXPECT_TRUE(capture == "f3e2" || capture == "f3c3")
            << defense << ": " << capture;
        EXPECT_EQ(matePly, 5) << defense;
        losingDrops.push_back(bishopDrop);
    }

    std::vector<RootLossProof> proofs;
    std::vector<JointActionCandidate> preferredActions;
    for (Stockfish::Move move : losingDrops) {
        JointActionCandidate preferred;
        preferred.moveB = move;
        preferredActions.push_back(preferred);
    }
    Agent::find_root_loss_proofs(
        board, Stockfish::WHITE, false, proofs, 10000000,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(120),
        nullptr, &preferredActions);
    for (const std::string defense : {"B@c6", "B@h5", "B@c4", "e7g7"}) {
        EXPECT_TRUE(std::any_of(
            proofs.begin(), proofs.end(), [&](const RootLossProof& proof) {
                return proof.action.moveA == Stockfish::MOVE_NONE
                    && proof.action.moveB != Stockfish::MOVE_NONE
                    && board.uci_move(BOARD_B, proof.action.moveB) == defense;
            })) << defense;
    }
}

// Regression for mate benchmark position 2. Black is in check on board B and has only
// two king moves; both lose, one to a mate in 3 and one to a 12-ply proof that
// runs through a capture feed. The scan proved this feed-first in 1586ms - past
// any window a 1000ms move can give it - and reaches it inside the live budget
// only because the direct bound is searched first.
TEST_F(EngineTest, ProvesBothKingMovesLoseWithinTheLiveBudget) {
    Board board;
    board.set(
        "r3k2B/pppbrp1p/8/1P4b1/8/PPP1nP2/4NPnP/1N1Q2KR[QRRBPppp] b q - 4 32"
        "|"
        "1n6/4qP1p/ppkb2pN/3B1b2/2P5/3N4/PP2pPpP/3B2K1[RPPqrrnpp] b - - 2 37");

    std::vector<RootLossProof> proofs;
    const auto start = std::chrono::steady_clock::now();
    // What a 1000ms move actually hands the reverse scan.
    const bool proven = Agent::find_root_loss_proofs(
        board, Stockfish::WHITE, false, proofs, 2000000,
        start + std::chrono::milliseconds(800));

    EXPECT_TRUE(proven);
    ASSERT_EQ(proofs.size(), 2u);
    for (const std::string defense : {"c6d7", "c6c7"}) {
        EXPECT_TRUE(std::any_of(
            proofs.begin(), proofs.end(), [&](const RootLossProof& proof) {
                return proof.action.moveA == Stockfish::MOVE_NONE
                    && proof.action.moveB != Stockfish::MOVE_NONE
                    && board.uci_move(BOARD_B, proof.action.moveB) == defense;
            })) << defense;
    }
}

TEST_F(EngineTest, RootLossScanRejectsQueenPromotionBeforePartnerMate) {
    Board board;
    board.set(
        "rn1q4/ppp1k1Pp/4p2P/3p2N1/2qP1B1P/2N1P3/PP1K1PP1/R6R[PBNrnbpppp] w - - 0 1"
        "|"
        "3r2k1/pPNbBpp1/4pn1r/8/3Pb1n1/4P2b/PP3Q1P/2R2BK1[RQpp] w - - 0 1");

    for (bool teamHasTimeAdvantage : {false, true}) {
        std::vector<RootLossProof> proofs;
        Agent::find_root_loss_proofs(
            board, Stockfish::BLACK, teamHasTimeAdvantage,
            proofs, 100000);

        EXPECT_TRUE(std::any_of(
            proofs.begin(), proofs.end(), [&](const RootLossProof& proof) {
                return proof.action.moveA == Stockfish::MOVE_NONE
                    && proof.action.moveB != Stockfish::MOVE_NONE
                    && board.uci_move(BOARD_B, proof.action.moveB) == "b7b8q";
            }));
    }
}

TEST_F(EngineTest, RootMateScanFindsDownTimeCaptureFeedMateInOne) {
    const std::string targetFen =
        "7k/8/8/8/8/8/2PPB3/2BKR3[] b - - 0 1";

    Board board;
    board.set(
        "r2q1r2/p1p2pkp/3n1bp1/7n/3P2Qn/7P/PPPp1PP1/4R1K1[QRBNr] w - - 0 1"
        "|" + targetFen);
    JointActionCandidate mateAction;
    int matePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::WHITE, false, mateAction, matePly, 2000));
    ASSERT_NE(mateAction.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(mateAction.moveB, Stockfish::MOVE_NONE);
    const std::string feedMove = board.uci_move(BOARD_A, mateAction.moveA);
    EXPECT_TRUE(feedMove == "g4h4" || feedMove == "g4h5") << feedMove;
    EXPECT_EQ(matePly, 3);

    Board swapped;
    swapped.set(
        targetFen + "|"
        "r2q1r2/p1p2pkp/3n1bp1/7n/3P2Qn/7P/PPPp1PP1/4R1K1[QRBNr] w - - 0 1");
    JointActionCandidate swappedMate;
    int swappedMatePly = 0;
    ASSERT_TRUE(Agent::find_root_mate(
        swapped, Stockfish::BLACK, false,
        swappedMate, swappedMatePly, 2000));
    EXPECT_EQ(swappedMate.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(swappedMate.moveB, Stockfish::MOVE_NONE);
    const std::string swappedFeed =
        swapped.uci_move(BOARD_B, swappedMate.moveB);
    EXPECT_TRUE(swappedFeed == "g4h4" || swappedFeed == "g4h5")
        << swappedFeed;
    EXPECT_EQ(swappedMatePly, 3);

    // The same knight feed is not a forced win when the time-ahead opponent
    // can answer by mating the board on which the capture was made.
    Board losingCapture;
    losingCapture.set(
        "3qk3/8/8/8/8/5P2/n2PP2P/R2BKB2[] w - - 0 1"
        "|" + targetFen);
    JointActionCandidate rejectedAction;
    int rejectedPly = 0;
    EXPECT_FALSE(Agent::find_root_mate(
        losingCapture, Stockfish::WHITE, false,
        rejectedAction, rejectedPly, 2000));
}

// Regression: our own team being mated on Board A must never be reported as a
// forced mate for us just because our partner has a checking move on Board B.
TEST_F(EngineTest, RootMateScanDoesNotReportOurOwnLossAsAMate) {
    Board board;
    // Board A: White is in check with no legal move, saved only by the partner's
    // capture on Board B under the time-advantage rule. Board B: Black (our
    // partner) has checking moves but no mate.
    board.set(
        "4k3/8/8/8/8/8/5PPP/4r1K1[] w - - 0 1"
        "|"
        "1r2k3/8/8/3q4/8/8/6N1/R6K[] b - - 0 1");

    ASSERT_TRUE(board.is_in_check(BOARD_A));
    ASSERT_EQ(board.legal_moves(BOARD_A).size(), 0u);
    ASSERT_FALSE(board.is_checkmate(Stockfish::WHITE, true));

    JointActionCandidate mateAction;
    int matePly = 0;
    EXPECT_FALSE(Agent::find_root_mate(board, Stockfish::WHITE, true, mateAction, matePly));
}

// Bughouse scores a team with no legal action as a loss, and a quiet move can
// create that state, so the root scan must not be limited to checking moves.
TEST_F(EngineTest, RootMateScanFindsQuietStalemateWin) {
    Board board;
    // Board A: 1.Kf7 leaves Black without a legal move (h7 is blocked by h6).
    board.set(
        "7k/7p/5K1P/8/8/8/8/8[] w - - 0 1"
        "|"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");

    JointActionCandidate mateAction;
    int matePly = 0;
    bool found = Agent::find_root_mate(board, Stockfish::WHITE, true, mateAction, matePly);
    EXPECT_TRUE(found);
    EXPECT_EQ(board.uci_move(BOARD_A, mateAction.moveA), "f6f7");
    EXPECT_EQ(matePly, 1);

    // The scan reported a terminal position, so verify it really is one.
    board.push_move(BOARD_A, mateAction.moveA);
    EXPECT_EQ(board.legal_moves(BOARD_A).size(), 0u);
    EXPECT_TRUE(board.is_checkmate(Stockfish::BLACK, false));
    board.pop_move(BOARD_A);
}

// The root scan runs on the calling CPU thread alongside MCTS, so it must stay
// bounded even with an exposed king and a full hand on both boards.
TEST_F(EngineTest, RootMateScanStaysBounded) {
    Board board;
    board.set(
        "6k1/5ppp/8/8/8/8/5PPP/6K1[QRRBBNNPqrrbbnnp] w - - 0 1"
        "|"
        "6k1/5ppp/8/8/8/8/5PPP/6K1[QRRBBNNPqrrbbnnp] b - - 0 1");

    JointActionCandidate mateAction;
    int matePly = 0;
    auto start = std::chrono::steady_clock::now();
    bool found = Agent::find_root_mate(board, Stockfish::WHITE, true, mateAction, matePly);
    double elapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "Bounded mate scan: found=" << found << " ply=" << matePly
              << " time=" << elapsedMs << " ms" << std::endl;
    EXPECT_LT(elapsedMs, 1000.0);
    if (found) {
        // Deepening reports the shortest proof it can find, not the first one.
        EXPECT_LE(matePly, 9);
        EXPECT_TRUE(mateAction.moveA != Stockfish::MOVE_NONE
                    || mateAction.moveB != Stockfish::MOVE_NONE);
    }
}

// The pre-pass runs inside the move time, so a node budget is not enough on its
// own: joint proof nodes cost two orders of magnitude more than single-board
// ones. This position keeps the joint scan busy for most of a second on its
// full node budget; the deadline has to cut it short regardless.
TEST_F(EngineTest, RootMateScanStopsAtItsDeadline) {
    Board board;
    board.set(
        "4rk2/1pp2ppp/1pp2b2/8/1PP3B1/7P/P1P2PPP/4R1K1[] b - - 0 1"
        "|"
        "r2qnrk1/pp3ppp/2np2Bb/3NpPb1/3n1p2/3BpN1P/PPPB1PPP/R2Q1RK1"
        "[QRNNqrbn] b - - 0 1");

    JointActionCandidate mateAction;
    int matePly = 0;
    const auto start = std::chrono::steady_clock::now();
    const bool found = Agent::find_root_mate(
        board, Stockfish::BLACK, false, mateAction, matePly,
        SearchParams::MATE_SEARCH_NODE_BUDGET,
        start + std::chrono::milliseconds(20));
    const double elapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();

    EXPECT_FALSE(found);
    EXPECT_LT(elapsedMs, 200.0);
}

// The probe runs beside the workers for the whole move, so a caller must hear
// about a mate on the second board as soon as it lands rather than when the
// first board's share of the budget has also been spent.
TEST_F(EngineTest, RootProbePublishesEachBoardAsItLands) {
    Board board;
    board.set(
        // No mate here, so this board spends its whole share of the budget.
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] b KQkq - 0 1"
        "|"
        // B@f7 mates, and it needs a quiet preparing move, so only the probe
        // sees it. Being ahead on time is what lets board A sit through it.
        "r1bq1b1r/ppp1p1pp/2n2nk1/3p2N1/3P4/8/PPP1PPPP/RNBQKB1R[Bb] w KQ - 2 2");

    JointActionCandidate probedAction;
    int probedPly = 0;
    std::string probedPv;
    int publishes = 0;
    Stockfish::Move publishedMove = Stockfish::MOVE_NONE;
    int publishedPly = 0;

    ASSERT_TRUE(Agent::probe_root_mate(
        board, Stockfish::BLACK, true,
        SearchParams::MATE_PROBE_ROOT_NODE_BUDGET, 1200, {},
        probedAction, probedPly, probedPv,
        [&] {
            ++publishes;
            publishedMove = probedAction.moveB;
            publishedPly = probedPly;
        }));

    EXPECT_EQ(probedAction.moveA, Stockfish::MOVE_NONE);
    ASSERT_NE(probedAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, probedAction.moveB), "B@f7");
    EXPECT_GT(probedPly, 1);
    EXPECT_FALSE(probedPv.empty());
    // One accepted board, and the caller saw the same answer the return did.
    EXPECT_EQ(publishes, 1);
    EXPECT_EQ(publishedMove, probedAction.moveB);
    EXPECT_EQ(publishedPly, probedPly);
}

// A bounded probe reports the same mate after a move that returns the board to
// a position already played, so it will name a shuffle as the mating move. The
// third occurrence draws the game the mate was meant to win, which is what a
// reported mate distance growing move by move looks like from outside.
TEST_F(EngineTest, DetectsAMoveThatCompletesAThreefold) {
    Board board;
    board.set_fen(BOARD_A, board.startingFen);

    const auto move_named = [&](const std::string& uci) {
        for (const Stockfish::Move move : board.legal_moves(BOARD_A)) {
            if (board.uci_move(BOARD_A, move) == uci) {
                return move;
            }
        }
        return Stockfish::MOVE_NONE;
    };

    // Both sides shuffle a knight out and back. After 4 plies the starting
    // position has been seen twice, so the second lap's closing move is the
    // one that makes it three.
    for (const std::string& uci : {"g1f3", "b8c6", "f3g1", "c6b8", "g1f3",
                                   "b8c6", "f3g1"}) {
        const Stockfish::Move move = move_named(uci);
        ASSERT_NE(move, Stockfish::MOVE_NONE) << uci;
        board.push_move(BOARD_A, move);
    }

    const std::string beforeFen = board.fen(BOARD_A);
    const Stockfish::Move closing = move_named("c6b8");
    ASSERT_NE(closing, Stockfish::MOVE_NONE);
    EXPECT_TRUE(Agent::move_completes_repetition(board, BOARD_A, closing));

    // A move that leaves the shuffle does not.
    const Stockfish::Move leaving = move_named("e7e5");
    ASSERT_NE(leaving, Stockfish::MOVE_NONE);
    EXPECT_FALSE(Agent::move_completes_repetition(board, BOARD_A, leaving));
    EXPECT_FALSE(
        Agent::move_completes_repetition(board, BOARD_A, Stockfish::MOVE_NONE));

    // The probe asks this question on the board it is searching, so every
    // answer has to leave that board exactly as it found it.
    EXPECT_EQ(board.fen(BOARD_A), beforeFen);
}

// The guard rejects shuffles, not mates: a mating move reaches a position the
// game has never been in, so asking for repetition avoidance must not cost the
// probe the mate it would otherwise have found.
TEST_F(EngineTest, RootProbeStillFindsAMateWhenAvoidingRepetitions) {
    Board board;
    board.set(
        // Not this team's turn, so the whole budget goes to the mate below.
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
        "|"
        // Ra8 mates at once, and reaches a position the game has not held.
        "6k1/5ppp/8/8/8/8/8/R5K1[] w - - 0 1");

    JointActionCandidate probedAction;
    int probedPly = 0;
    std::string probedPv;

    ASSERT_TRUE(Agent::probe_root_mate(
        board, Stockfish::BLACK, true,
        SearchParams::MATE_PROBE_ROOT_NODE_BUDGET, 500, {},
        probedAction, probedPly, probedPv, {}, /*avoidRepetition=*/true));

    ASSERT_NE(probedAction.moveB, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, probedAction.moveB), "a1a8");
    EXPECT_FALSE(
        Agent::move_completes_repetition(board, BOARD_B, probedAction.moveB));
}

// A probe that finds nothing publishes nothing, so a concurrent caller is
// never handed a move to play on the strength of an empty search.
TEST_F(EngineTest, RootProbePublishesNothingWithoutAMate) {
    Board board;
    board.set(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
        "|"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] b KQkq - 0 1");

    JointActionCandidate probedAction;
    int probedPly = 0;
    std::string probedPv;
    int publishes = 0;

    EXPECT_FALSE(Agent::probe_root_mate(
        board, Stockfish::WHITE, true,
        SearchParams::MATE_PROBE_ROOT_NODE_BUDGET, 60, {},
        probedAction, probedPly, probedPv, [&] { ++publishes; }));
    EXPECT_EQ(publishes, 0);
}

TEST(MateSearchBudgetTest, StopsAtCancellationPollingBoundary) {
    std::atomic<bool> cancelled{true};
    Agent::MateSearchBudget budget;
    budget.cancelled = &cancelled;

    for (uint32_t probe = 1;
         probe < SearchParams::MATE_SEARCH_TIME_CHECK_INTERVAL;
         ++probe) {
        EXPECT_TRUE(budget.consume());
    }
    EXPECT_FALSE(budget.consume());
    EXPECT_TRUE(budget.exhausted);
}

// The capture-feed allowance is derived from the caller's budget instead of a
// fixed floor, so a caller that scaled its budget down to a short search is not
// billed for the worst case of a long one.
TEST_F(EngineTest, RootMateScanFeedProbesRespectCallerBudget) {
    Board board;
    board.set(
        "r4r2/1ppbn1pk/p3p2q/3pRn1B/5pP1/1BPP4/P1PB1PPP/1R4K1[QNp] b - - 0 1"
        "|"
        "rnbN1b1r/pppk1Ppp/4pp2/4p3/4B3/8/PPPn1PPP/R3K1NR[QNPqb] w - - 0 1");

    JointActionCandidate mateAction;
    int matePly = 0;
    const auto start = std::chrono::steady_clock::now();
    const bool found = Agent::find_root_mate(
        board, Stockfish::BLACK, true, mateAction, matePly,
        SearchParams::MATE_SEARCH_MIN_NODE_BUDGET);
    const double elapsedMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();

    // The same position is proven under a full budget by
    // RootMateScanFindsDeepBishopCaptureFeedMate; at the minimum allocation it
    // must give up quickly rather than run the feed scan to a fixed floor.
    EXPECT_FALSE(found);
    EXPECT_LT(elapsedMs, 50.0);
}

// RequireMoveOn exists for clients that drive a single seat: the joint action
// they play must contain a real move on their own board.
TEST(RequiredMoveBoard, RejectsOptionalPassesOnTheRequiredBoard) {
    const Stockfish::Move moveA = Stockfish::make_move(
        Stockfish::SQ_E2, Stockfish::SQ_E4);
    const Stockfish::Move moveB = Stockfish::make_move(
        Stockfish::SQ_E7, Stockfish::SQ_E5);

    // Both boards on turn with a time advantage, so every pass is a choice.
    JointActionRules rules{true, true, true, true, true};
    EXPECT_TRUE(is_joint_action_legal(
        rules, Stockfish::MOVE_NONE, moveB, false, false));

    rules.required = REQUIRE_MOVE_BOARD_A;
    EXPECT_FALSE(is_joint_action_legal(
        rules, Stockfish::MOVE_NONE, moveB, false, false));
    EXPECT_FALSE(is_joint_action_legal(
        rules, Stockfish::MOVE_NONE, Stockfish::MOVE_NONE, false, false));
    EXPECT_TRUE(is_joint_action_legal(
        rules, moveA, Stockfish::MOVE_NONE, false, false));
    EXPECT_TRUE(is_joint_action_legal(rules, moveA, moveB, false, false));

    // A forced pass has to stay legal, or the team is left with no action.
    const JointActionRules boardAStuck{
        false, true, true, false, true, REQUIRE_MOVE_BOTH};
    EXPECT_TRUE(is_joint_action_legal(
        boardAStuck, Stockfish::MOVE_NONE, moveB, false, false));

    rules.required = REQUIRE_MOVE_BOARD_B;
    EXPECT_FALSE(is_joint_action_legal(
        rules, moveA, Stockfish::MOVE_NONE, false, false));
    EXPECT_TRUE(is_joint_action_legal(
        rules, Stockfish::MOVE_NONE, moveB, false, false));

    rules.required = REQUIRE_MOVE_BOTH;
    EXPECT_FALSE(is_joint_action_legal(
        rules, moveA, Stockfish::MOVE_NONE, false, false));
    EXPECT_FALSE(is_joint_action_legal(
        rules, Stockfish::MOVE_NONE, moveB, false, false));
    EXPECT_TRUE(is_joint_action_legal(rules, moveA, moveB, false, false));
}

// The setting binds our own action. Rules that do not ask for it - those of the
// opponents above all, whose sits refute a mate - must not pick it up.
TEST(RequiredMoveBoard, DoesNotBindRulesThatDoNotAskForIt) {
    g_requiredMoveBoard = REQUIRE_MOVE_BOTH;
    const JointActionRules opponents{true, true, true, true, true};
    const Stockfish::Move move = Stockfish::make_move(
        Stockfish::SQ_E2, Stockfish::SQ_E4);
    EXPECT_TRUE(is_joint_action_legal(
        opponents, Stockfish::MOVE_NONE, move, false, false));
    EXPECT_TRUE(is_joint_action_legal(
        opponents, move, Stockfish::MOVE_NONE, false, false));
    g_requiredMoveBoard = REQUIRE_MOVE_NONE;
}

// Issue #78: with a lead, White on board B mates in 5 while Black sits in check
// on board A. That mate is not playable when a move on board A is required.
TEST_F(EngineTest, RootMateKeepsTheRequiredMove) {
    struct ResetRequired {
        ~ResetRequired() { g_requiredMoveBoard = REQUIRE_MOVE_NONE; }
    } reset;
    Board board;
    const TimeState time = TimeState::legacy(Stockfish::BLACK, true);
    const auto find = [&](RequiredMoveBoard required,
                          JointActionCandidate& action) {
        g_requiredMoveBoard = required;
        int ply = 0;
        return Agent::find_root_mate(
            board, Stockfish::BLACK, time, action, ply, 40000, {});
    };

    board.set(
        "r2q1r2/ppp2pkp/3p4/2b1nP1N/2BpP3/8/PPP2PPP/R2Q1RK1[Pb] b - - 1 17|"
        "r1bq3r/ppp2pkp/2n1p1N1/3pP3/3P2n1/2PB4/P1P2QP1/R1B1K2R[PNBppnbN] "
        "w KQ - 0 15");
    for (RequiredMoveBoard allowed : {REQUIRE_MOVE_NONE, REQUIRE_MOVE_BOARD_B}) {
        JointActionCandidate action;
        ASSERT_TRUE(find(allowed, action));
        EXPECT_EQ(action.moveA, Stockfish::MOVE_NONE);
        EXPECT_EQ(board.uci_move(BOARD_B, action.moveB), "f2f6");
    }
    JointActionCandidate action;
    if (find(REQUIRE_MOVE_BOARD_A, action)) {
        EXPECT_NE(action.moveA, Stockfish::MOVE_NONE);
    }

    // After ...Nxf6 the mate is shorter than the lead but the lead is short of
    // the scan's horizon, which leaves the joint search's sat-board attempt to
    // keep the requirement.
    board.set(
        "r2q1r2/ppp2pkp/3p4/2b1nP1N/2BpP3/8/PPP2PPP/R2Q1RK1[QPb] b - - 1 17|"
        "r1bq3r/ppp2pkp/2n1pnN1/3pP3/3P4/2PB4/P1P3P1/R1B1K2R[PNNBppnb] "
        "w KQ - 0 16");
    const TimeState shortLead = TimeState::clocked(
        Stockfish::BLACK, 7000, 900, 2127);
    int ply = 0;
    g_requiredMoveBoard = REQUIRE_MOVE_NONE;
    ASSERT_TRUE(Agent::find_root_mate(
        board, Stockfish::BLACK, shortLead, action, ply, 40000, {}));
    EXPECT_EQ(action.moveA, Stockfish::MOVE_NONE);
    g_requiredMoveBoard = REQUIRE_MOVE_BOARD_A;
    if (Agent::find_root_mate(
            board, Stockfish::BLACK, shortLead, action, ply, 40000, {})) {
        EXPECT_NE(action.moveA, Stockfish::MOVE_NONE);
    }

    // A mate in one on board B stays playable: it is paired with a move on A.
    board.set(
        "4k3/8/8/8/8/8/8/4K3[] b - - 0 1|"
        "6k1/5ppp/8/8/8/8/8/R3K3[] w - - 0 1");
    ASSERT_TRUE(find(REQUIRE_MOVE_BOARD_A, action));
    EXPECT_NE(action.moveA, Stockfish::MOVE_NONE);
    EXPECT_EQ(board.uci_move(BOARD_B, action.moveB), "a1a8");
}


TEST_F(EngineTest, AdjudicationPreservesMateUntilARescueIsPlayed) {
    Board board;
    board.set("4k3/8/8/8/8/8/5PPP/4r1K1[] w - - 0 1|"
              "r3k3/8/8/8/8/8/N7/4K3[] b - - 0 1");
    EXPECT_EQ(adjudicate_game(board, Stockfish::WHITE, false), GameStatus::ONGOING);
    const auto shuffle = find_move(board, BOARD_B, "a8b8");
    ASSERT_NE(shuffle, Stockfish::MOVE_NONE);
    board.push_move(BOARD_B, shuffle);
    EXPECT_EQ(adjudicate_game(board, Stockfish::BLACK, true), GameStatus::WIN);
    EXPECT_EQ(adjudicated_winner(GameStatus::WIN, Stockfish::BLACK), 1);
    Agent agent;
    agent.run_search(board, {}, Stockfish::BLACK, true, SearchOptions{});
    EXPECT_EQ(agent.search_status(), GameStatus::WIN);
    EXPECT_TRUE(agent.root_edge_stats().empty());

    board.set("4k3/8/8/8/8/8/5PPP/4r1K1[] w - - 0 1|"
              "r3k3/8/8/8/8/8/N7/4K3[] b - - 0 1");
    const auto rescue = find_move(board, BOARD_B, "a8a2");
    ASSERT_NE(rescue, Stockfish::MOVE_NONE);
    board.push_move(BOARD_B, rescue);
    EXPECT_EQ(adjudicate_game(board, Stockfish::BLACK, true), GameStatus::ONGOING);
}

TEST_F(EngineTest, SelfplayPoliciesRespectSolverAndCertifiedChoices) {
    Board board;
    JointActionCandidate quiet, win, loss;
    quiet.moveA = find_move(board, BOARD_A, "e2e4");
    win.moveA = find_move(board, BOARD_A, "d2d4");
    loss.moveA = find_move(board, BOARD_A, "a2a3");
    std::vector<RootEdgeStats> edges = {
        {quiet, 600, 0.0f, NodeType::UNSOLVED},
        {win, 12, 1.0f, NodeType::LOSS},
        {loss, 900, -1.0f, NodeType::WIN}};
    auto eligible = selfplay_policy_edges(edges, NodeType::WIN, win, false);
    ASSERT_EQ(eligible.size(), 1U);
    EXPECT_EQ(eligible[0].action.moveA, win.moveA);
    EXPECT_EQ(eligible[0].visits, 12);
    eligible = selfplay_policy_edges(edges, NodeType::UNSOLVED, quiet, false);
    ASSERT_EQ(eligible.size(), 2U);
    EXPECT_EQ(eligible[0].action.moveA, quiet.moveA);
    EXPECT_EQ(eligible[1].action.moveA, win.moveA);
    eligible = selfplay_policy_edges(edges, NodeType::UNSOLVED, quiet, true);
    ASSERT_EQ(eligible.size(), 1U);
    EXPECT_EQ(eligible[0].action.moveA, quiet.moveA);
    eligible = selfplay_policy_edges(edges, NodeType::LOSS, loss, false);
    ASSERT_EQ(eligible.size(), 1U);
    EXPECT_EQ(eligible[0].action.moveA, loss.moveA);
    edges = {{loss, 0, -1.0f, NodeType::WIN}};
    eligible = selfplay_policy_edges(edges, NodeType::UNSOLVED, loss, false);
    EXPECT_EQ(eligible[0].visits, 1);
}

TEST(SelfplayTest, RejectsMissingOrSharedParallelEnginesBeforeWriting) {
    SelfPlayConfig config;
    config.parallelGames = 2;
    auto* engine = reinterpret_cast<Engine*>(uintptr_t{1});
    EXPECT_THROW(run_selfplay({engine}, config), std::invalid_argument);
    EXPECT_THROW(run_selfplay({engine, engine}, config), std::invalid_argument);
    EXPECT_THROW(run_selfplay({engine, nullptr}, config), std::invalid_argument);
}

TEST(SelfplayTest, GameSeedsDoNotDependOnWorkerAssignment) {
    std::map<size_t, uint64_t> serial, reordered;
    for (size_t game = 0; game < 6; ++game) {
        std::mt19937_64 random(selfplay_seed(31, game));
        serial[game] = random();
    }
    for (size_t game : {4U, 1U, 5U, 0U, 3U, 2U}) {
        std::mt19937_64 random(selfplay_seed(31, game));
        reordered[game] = random();
    }
    EXPECT_EQ(serial, reordered);
    EXPECT_NE(serial[0], serial[1]);
    EXPECT_NE(selfplay_seed(31, 0), selfplay_seed(32, 0));
}

TEST(SelfplayTest, DistillationWriterRejectsAnExistingRunPrefix) {
    const auto path = std::filesystem::temp_directory_path()
        / ("hivemind-distill-test-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    {
        distill::ChunkWriter writer(path, "search_31", 1);
        writer.append(distill::Record{});
    }
    EXPECT_THROW(distill::ChunkWriter(path, "search_31", 1), std::runtime_error);
    EXPECT_NO_THROW(distill::ChunkWriter(path, "search_32", 1));
    std::filesystem::remove_all(path);
}

TEST(SelfplayTest, DistillationChunksReadBackAsWritten) {
    const auto path = std::filesystem::temp_directory_path()
        / ("hivemind-distill-read-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    std::vector<distill::Record> records(3);
    for (size_t index = 0; index < records.size(); ++index) {
        distill::Record& record = records[index];
        record.planeBits[index] = 0x8000000000000001ULL << index;
        record.planeValues[NB_INPUT_CHANNELS - 1] = static_cast<uint16_t>(0x3C00 + index);
        record.value = -0.25f * static_cast<float>(index);
        record.wdl = {0.0f, 0.0f, 0.0f};
        record.wdl[index] = 1.0f;
        record.movesLeft = index == 2 ? distill::MOVES_LEFT_UNKNOWN : static_cast<uint16_t>(0x2000 + index);
        record.ply = static_cast<uint16_t>(7 + index);
        record.outcome = static_cast<int8_t>(static_cast<int>(index) - 1);
        record.policy[0] = {{static_cast<uint16_t>(index), 0x3800}, {99, 0x3400}};
        if (index != 1) {
            record.policy[1] = {{static_cast<uint16_t>(500 + index), 0x3C00}};
        }
    }
    distill::write_chunk(path / "games.dst", records);
    const std::vector<distill::Record> read = distill::read_chunk(path / "games.dst");
    ASSERT_EQ(read.size(), records.size());
    for (size_t index = 0; index < records.size(); ++index) {
        EXPECT_EQ(read[index].planeBits, records[index].planeBits);
        EXPECT_EQ(read[index].planeValues, records[index].planeValues);
        EXPECT_EQ(read[index].value, records[index].value);
        EXPECT_EQ(read[index].wdl, records[index].wdl);
        EXPECT_EQ(read[index].movesLeft, records[index].movesLeft);
        EXPECT_EQ(read[index].ply, records[index].ply);
        EXPECT_EQ(read[index].outcome, records[index].outcome);
        for (int board = 0; board < 2; ++board) {
            ASSERT_EQ(read[index].policy[board].size(), records[index].policy[board].size());
            for (size_t entry = 0; entry < records[index].policy[board].size(); ++entry) {
                EXPECT_EQ(read[index].policy[board][entry].index,
                          records[index].policy[board][entry].index);
                EXPECT_EQ(read[index].policy[board][entry].probability,
                          records[index].policy[board][entry].probability);
            }
        }
    }
    std::filesystem::remove_all(path);
}

TEST(SelfplayTest, DistillationWriterResumesAfterItsChunks) {
    const auto path = std::filesystem::temp_directory_path()
        / ("hivemind-distill-resume-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(path);
    {
        distill::ChunkWriter writer(path, "search_31", 1);
        writer.append(distill::Record{});
        writer.append(distill::Record{});
    }
    distill::ChunkWriter resumed(path, "search_31", 2, true);
    EXPECT_EQ(resumed.chunks_written(), 2u);
    resumed.append_unflushed(distill::Record{});
    resumed.append_unflushed(distill::Record{});
    resumed.append_unflushed(distill::Record{});
    EXPECT_TRUE(resumed.full());
    resumed.flush();
    EXPECT_EQ(distill::read_chunk(path / "search_31_00002.dst").size(), 3u);
    std::filesystem::remove_all(path);
}

TEST(JointCandidateGeneratorTest, RootNoiseKeepsExpandedActionsAndReordersTheRest) {
    // Moves are opaque here: legality only tells sits from moves and captures.
    std::vector<Stockfish::Move> actionsA, actionsB;
    std::vector<float> priorsA = {0.40f, 0.25f, 0.15f, 0.10f, 0.06f, 0.04f};
    std::vector<float> priorsB = {0.50f, 0.30f, 0.15f, 0.05f};
    for (size_t index = 0; index < priorsA.size(); ++index) {
        actionsA.push_back(static_cast<Stockfish::Move>(100 + index));
    }
    for (size_t index = 0; index < priorsB.size(); ++index) {
        actionsB.push_back(static_cast<Stockfish::Move>(200 + index));
    }
    JointCandidateGenerator generator;
    generator.initialize(actionsA, actionsB, priorsA, priorsB, true, true, true);
    std::set<std::pair<int, int>> expanded;
    for (int count = 0; count < 5; ++count) {
        ASSERT_TRUE(generator.hasNext());
        const JointActionCandidate candidate = generator.getNext();
        expanded.insert({static_cast<int>(candidate.moveA), static_cast<int>(candidate.moveB)});
    }

    generator.applyRootNoise(0.3f, 0.5f, 11, 22);
    const std::vector<float> expandedPriors = generator.reprepareJointPolicyPool(0, 1.0f);
    ASSERT_EQ(expandedPriors.size(), expanded.size());
    float expandedMass = 0.0f;
    for (float prior : expandedPriors) {
        EXPECT_GT(prior, 0.0f);
        expandedMass += prior;
    }

    // The rest come out once each, none of them expanded already, best first.
    std::set<std::pair<int, int>> seen = expanded;
    float previous = std::numeric_limits<float>::infinity();
    float remainingMass = 0.0f;
    while (generator.hasNext()) {
        const JointActionCandidate candidate = generator.getNext();
        EXPECT_TRUE(seen.insert({static_cast<int>(candidate.moveA),
                                 static_cast<int>(candidate.moveB)}).second);
        EXPECT_LE(candidate.jointPrior, previous + 1e-6f);
        EXPECT_FLOAT_EQ(candidate.jointPrior, candidate.priorA * candidate.priorB);
        previous = candidate.jointPrior;
        remainingMass += candidate.jointPrior;
    }
    EXPECT_EQ(seen.size(), priorsA.size() * priorsB.size());
    // The noisy priors still sum to one on each board, so the joint ones do.
    EXPECT_NEAR(expandedMass + remainingMass, 1.0f, 1e-4f);
}
