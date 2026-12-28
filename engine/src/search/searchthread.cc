#include "search/searchthread.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>

#include "nn/backend_compat.h"

#include "environment/joint_action.h"
#include "search/agent.h"
#include "common/utils.h"
#include "common/globals.h"

using namespace std;

namespace {

std::vector<Stockfish::Move> immediate_mates_on_board(
    Board& board,
    int boardNum,
    Stockfish::Color victimTeam,
    bool victimTeamHasTimeAdvantage) {
    std::vector<Stockfish::Move> mates;
    for (Stockfish::Move move : board.checking_moves(boardNum)) {
        board.push_move(boardNum, move);
        const bool isMate = board.is_checkmate(
            victimTeam, victimTeamHasTimeAdvantage);
        board.pop_move(boardNum);
        if (isMate) {
            mates.push_back(move);
        }
    }
    return mates;
}

/**
 * @param time The clock at this position. The defenders, on turn on one board
 *        only, reply without charge; the opponents' mating move is then made
 *        on turn on both boards after a real reply, and charged, so the mate
 *        is judged under the clock it would actually be played on.
 */
bool has_unavoidable_waiting_board_mate(Board& board,
                                        Stockfish::Color teamToPlay,
                                        const TimeState& time,
                                        bool waitingMateWinsRace,
                                        const std::array<int, 2>& boardSearchPlies,
                                        WaitingMateContinuation* continuation) {
    if (continuation) {
        *continuation = {};
    }
    const bool boardAOnTurn = board.side_to_move(BOARD_A) == teamToPlay;
    const bool boardBOnTurn = board.side_to_move(BOARD_B) == ~teamToPlay;
    if (boardAOnTurn == boardBOnTurn) {
        return false;
    }
    const bool teamToPlayHasTimeAdvantage = time.can_sit(teamToPlay);
    // On turn on one board, the defenders' reply costs nothing. A real reply
    // leaves the opponents on turn on both boards, so their mating move is
    // charged; after a sit the defenders keep the reply board, and it is not.
    const TimeState afterReply = time.after(teamToPlay, false);
    const TimeState afterMateFollowingMove = afterReply.after(~teamToPlay, true);
    const TimeState afterMateFollowingSit = afterReply.after(~teamToPlay, false);
    const bool opponentHasTimeAdvantage = afterReply.can_sit(~teamToPlay);

    const int activeBoard = boardAOnTurn ? BOARD_A : BOARD_B;
    const int waitingBoard = 1 - activeBoard;
    // Candidates are the moves that mate under the weakest right the
    // defenders could hold when they land; each is checked below under the
    // clock of the reply it follows. Under a fixed flag these are one.
    const bool weakestDefenderRight = teamToPlayHasTimeAdvantage
        && afterMateFollowingMove.can_sit(teamToPlay)
        && afterMateFollowingSit.can_sit(teamToPlay);
    const std::vector<Stockfish::Move> matingMoves = immediate_mates_on_board(
        board, waitingBoard, teamToPlay, weakestDefenderRight);
    if (matingMoves.empty()) {
        return false;
    }

    std::vector<Stockfish::Move> replies = board.legal_moves(activeBoard);
    if (teamToPlayHasTimeAdvantage) {
        replies.push_back(Stockfish::MOVE_NONE);
    }
    if (replies.empty()) {
        return false;
    }

    WaitingMateContinuation representative;
    bool hasRepresentative = false;
    for (Stockfish::Move reply : replies) {
        if (reply != Stockfish::MOVE_NONE) {
            board.push_move(activeBoard, reply);
        }

        bool matePersists = false;
        Stockfish::Move persistentMate = Stockfish::MOVE_NONE;
        const TimeState& afterMate = reply != Stockfish::MOVE_NONE
            ? afterMateFollowingMove : afterMateFollowingSit;
        if ((waitingMateWinsRace
             || !board.is_checkmate(
                 ~teamToPlay, opponentHasTimeAdvantage))
            && !board.is_draw()) {
            for (Stockfish::Move matingMove : matingMoves) {
                if (!board.is_legal_move(waitingBoard, matingMove)) {
                    continue;
                }
                board.push_move(waitingBoard, matingMove);
                matePersists = board.is_checkmate(
                    teamToPlay, afterMate.can_sit(teamToPlay));
                board.pop_move(waitingBoard);
                if (matePersists) {
                    persistentMate = matingMove;
                    break;
                }
            }
        }

        if (reply != Stockfish::MOVE_NONE) {
            board.pop_move(activeBoard);
        }
        if (!matePersists) {
            return false;
        }
        if (!hasRepresentative) {
            representative = {
                activeBoard, reply, waitingBoard, persistentMate};
            hasRepresentative = true;
        }
    }
    if (continuation && hasRepresentative) {
        *continuation = representative;
    }
    return true;
}

}  // namespace

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             bool rootTeamHasTimeAdvantage,
                                             const std::array<int, 2>& boardSearchPlies,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    return classify_terminal_position(
        board, teamToPlay, rootTeam,
        TimeState::legacy(rootTeam, rootTeamHasTimeAdvantage),
        boardSearchPlies, endInPly, partnerBoardAgnostic,
        allowMatedTeamToMove, waitingMate);
}

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             const TimeState& time,
                                             const std::array<int, 2>& boardSearchPlies,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    if (waitingMate) {
        *waitingMate = {};
    }
    if (endInPly) {
        *endInPly = 0;
    }
    const bool teamToPlayHasTimeAdvantage = time.can_sit(teamToPlay);
    const bool opponentHasTimeAdvantage = time.can_sit(~teamToPlay);
    Board::LegalMoveCache legalMoveCache;

    if (board.is_checkmate(
            ~teamToPlay, opponentHasTimeAdvantage, &legalMoveCache,
            partnerBoardAgnostic)) {
        if (endInPly) {
            *endInPly = 1;
        }
        return TerminalOutcome::WIN;
    }
    const bool teamToPlayIsMated = board.is_checkmate(
        teamToPlay, teamToPlayHasTimeAdvantage, &legalMoveCache,
        partnerBoardAgnostic);
    bool matedTeamCanStillMove = false;
    if (teamToPlayIsMated && allowMatedTeamToMove) {
        matedTeamCanStillMove =
            (board.side_to_move(BOARD_A) == teamToPlay
             && board.has_any_legal_move(BOARD_A))
            || (board.side_to_move(BOARD_B) == ~teamToPlay
                && board.has_any_legal_move(BOARD_B));
    }
    if (teamToPlayIsMated && !matedTeamCanStillMove) {
        if (endInPly) {
            *endInPly = 1;
        }
        return TerminalOutcome::LOSS;
    }
    // Only the game's own draws end a line: a threefold repetition on
    // either board, or the fifty-move rule. A position seen once before -
    // in the game or earlier in the search - is not one: the side to move
    // there may play differently this time, and in bughouse a repetition on
    // one board leaves the other free to decide the game. It also keeps a
    // node's verdict independent of where the search started, which tree
    // reuse relies on.
    if (board.is_draw()) {
        return TerminalOutcome::DRAW;
    }
    if (!partnerBoardAgnostic
        && (boardSearchPlies[BOARD_A] > 0 || boardSearchPlies[BOARD_B] > 0)
        && has_unavoidable_waiting_board_mate(
            board, teamToPlay, time, teamToPlay == rootTeam,
            boardSearchPlies, waitingMate)) {
        if (endInPly) {
            // One forced reply, then the opponent's mating move. Terminal
            // nodes use distance 1, so this position is three solver plies out.
            *endInPly = 3;
        }
        return TerminalOutcome::LOSS;
    }
    return TerminalOutcome::NONE;
}

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             bool rootTeamHasTimeAdvantage,
                                             int searchPly,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    return classify_terminal_position(
        board, teamToPlay, rootTeam, rootTeamHasTimeAdvantage,
        {searchPly, searchPly}, endInPly, partnerBoardAgnostic,
        allowMatedTeamToMove, waitingMate);
}

bool board_is_frozen(Board& board, int boardNum, Stockfish::Color team) {
    if (board.is_single_board()) {
        return false;
    }
    const Stockfish::Color side = boardNum == BOARD_A ? team : ~team;
    const Stockfish::Position& position = *board.pos[boardNum];
    if (position.side_to_move() != side || !position.checkers()) {
        return false;
    }
    // A check with an empty square between king and checker could be blocked
    // by a piece the partner has yet to capture, so only a check no drop can
    // meet - double, contact or a leaper's - fixes the team's moves here for
    // good, whatever the other board does.
    const Stockfish::Bitboard checkers = position.checkers();
    if (!Stockfish::more_than_one(checkers)) {
        const Stockfish::Square king = position.square<Stockfish::KING>(side);
        if (Stockfish::between_bb(king, Stockfish::lsb(checkers))
            & ~position.pieces()) {
            return false;
        }
    }
    const std::vector<Stockfish::Move> moves = board.legal_moves(boardNum);
    if (moves.empty()) {
        return false;
    }
    for (Stockfish::Move move : moves) {
        board.push_move(boardNum, move);
        // A move that draws - the fifty-move rule, a threefold - ends the game
        // before any mate can answer it.
        if (board.is_draw()) {
            board.pop_move(boardNum);
            return false;
        }
        // The mate must hold however the partner board stands, as if the
        // partner could always supply a blocker: it is played straight after
        // this move, and nothing on the other board can come between them.
        bool answered = false;
        for (Stockfish::Move mate : board.checking_moves(boardNum)) {
            board.push_move(boardNum, mate);
            answered = board.is_checkmate(team, true, nullptr, true);
            board.pop_move(boardNum);
            if (answered) {
                break;
            }
        }
        board.pop_move(boardNum);
        if (!answered) {
            return false;
        }
    }
    return true;
}

Stockfish::Move freezing_move(Board& board, int boardNum, Stockfish::Color team) {
    if (board.is_single_board()) {
        return Stockfish::MOVE_NONE;
    }
    const Stockfish::Color side = boardNum == BOARD_A ? team : ~team;
    if (board.side_to_move(boardNum) != side) {
        return Stockfish::MOVE_NONE;
    }
    for (Stockfish::Move move : board.checking_moves(boardNum)) {
        board.push_move(boardNum, move);
        const bool frozen = !board.is_draw()
            && board_is_frozen(board, boardNum, ~team);
        board.pop_move(boardNum);
        if (frozen) {
            return move;
        }
    }
    return Stockfish::MOVE_NONE;
}

int frozen_race_board(Board& board, Stockfish::Color& outAttackers,
                      const std::function<bool()>& abort) {
    if (board.is_single_board()) {
        return -1;
    }
    for (int raceBoard : {BOARD_A, BOARD_B}) {
        const Stockfish::Color side = board.side_to_move(raceBoard);
        const Stockfish::Color onTurn = raceBoard == BOARD_A ? side : ~side;
        if (board_is_frozen(board, raceBoard, onTurn)) {
            outAttackers = ~onTurn;
            return raceBoard;
        }
        if (freezing_move(board, raceBoard, onTurn) != Stockfish::MOVE_NONE) {
            outAttackers = onTurn;
            return raceBoard;
        }
        // The freezing piece may still be on the other board, to be captured
        // there and handed across. The capture is made for real, so a
        // promoted piece arrives as the pawn it was.
        const int other = 1 - raceBoard;
        const Stockfish::Color otherSide = other == BOARD_A ? onTurn : ~onTurn;
        if (board.side_to_move(other) != otherSide) {
            continue;
        }
        for (Stockfish::Move capture : board.legal_moves(other)) {
            if (!board.is_capture(other, capture)) {
                continue;
            }
            if (abort && abort()) {
                return -1;
            }
            board.push_move(other, capture);
            const bool freezes = freezing_move(board, raceBoard, onTurn)
                != Stockfish::MOVE_NONE;
            board.pop_move(other);
            if (freezes) {
                outAttackers = onTurn;
                return raceBoard;
            }
        }
    }
    return -1;
}

bool frozen_board_loss(Board& board,
                       Stockfish::Color teamToPlay,
                       const TimeState& time) {
    if (board.is_single_board()) {
        return false;
    }
    const bool onTurn[2] = {board.side_to_move(BOARD_A) == teamToPlay,
                            board.side_to_move(BOARD_B) == ~teamToPlay};
    for (int frozen : {BOARD_A, BOARD_B}) {
        if (!onTurn[frozen] || !board_is_frozen(board, frozen, teamToPlay)) {
            continue;
        }
        // Every legal action, as the tree would generate it.
        std::vector<Stockfish::Move> moves[2];
        for (int boardNum : {BOARD_A, BOARD_B}) {
            if (onTurn[boardNum]) {
                moves[boardNum] = board.legal_moves(boardNum);
            }
        }
        const JointActionRules rules{
            onTurn[BOARD_A], onTurn[BOARD_B], time.can_sit(teamToPlay),
            !moves[BOARD_A].empty(), !moves[BOARD_B].empty()};
        for (std::vector<Stockfish::Move>& boardMoves : moves) {
            boardMoves.push_back(Stockfish::MOVE_NONE);
        }
        const TimeState afterAction =
            time.after(teamToPlay, onTurn[BOARD_A] && onTurn[BOARD_B]);
        const int other = 1 - frozen;
        bool sawAction = false;
        for (Stockfish::Move moveA : moves[BOARD_A]) {
            for (Stockfish::Move moveB : moves[BOARD_B]) {
                const bool captureA = moveA != Stockfish::MOVE_NONE
                    && board.is_capture(BOARD_A, moveA);
                const bool captureB = moveB != Stockfish::MOVE_NONE
                    && board.is_capture(BOARD_B, moveB);
                if (!is_joint_action_legal(rules, moveA, moveB,
                                           captureA, captureB)) {
                    continue;
                }
                sawAction = true;
                // An action that stays off the frozen board - a sit, or a
                // pass bought with a capture - leaves the race to be played.
                if ((frozen == BOARD_A ? moveA : moveB) == Stockfish::MOVE_NONE) {
                    return false;
                }
                board.make_moves(moveA, moveB);
                // The mate on the frozen board answers this action, unless
                // the action itself ends the game: a draw, a win for the team,
                // or a capture whose piece hands the partner an immediate
                // mate, which the partner plays before the answer lands. The
                // opponents also need an action holding the mate.
                const bool escapes = board.is_draw()
                    || board.is_checkmate(
                        ~teamToPlay, afterAction.can_sit(~teamToPlay))
                    || ((captureA || captureB)
                        && Agent::has_immediate_mate(
                            board, teamToPlay, afterAction))
                    || !(afterAction.can_sit(~teamToPlay)
                         || board.has_any_legal_move(other));
                board.unmake_moves(moveA, moveB);
                if (escapes) {
                    return false;
                }
            }
        }
        return sawAction;
    }
    return false;
}

SearchThread::SearchThread()
        : transpositionTable(nullptr), mateCandidateTable(nullptr),
            currentBatchSize(0) {
    // Buffers are allocated lazily in ensureBufferSize() when run_iteration is called
}

SearchThread::~SearchThread() {
    for (SearchBatch& batch : batches) {
        if (batch.observations) {
            hm::free_pinned(batch.observations);
        }
    }
}

void SearchThread::ensureBufferSize(int batchSize) {
    if (batchSize == currentBatchSize) return;
    if (pendingBatchIndex >= 0) {
        throw std::logic_error("Cannot resize search buffers with inference pending");
    }

    for (SearchBatch& batch : batches) {
        if (batch.observations) {
            hm::free_pinned(batch.observations);
            batch.observations = nullptr;
        }
        const bool result = hm::alloc_pinned(
            reinterpret_cast<void**>(&batch.observations),
            batchSize * NB_INPUT_VALUES() * sizeof(__half));
        if (!result) {
            throw std::runtime_error(
                std::string("observation buffer allocation failed: ") + hm::alloc_error());
        }
        batch.contexts.reserve(batchSize);
    }
    currentBatchSize = batchSize;
}

void SearchThread::set_search_info(SearchInfo* info) {
    searchInfo = info;
}

void SearchThread::release_tree_references() {
    if (pendingBatchIndex >= 0) {
        throw std::logic_error("Cannot release tree references with inference pending");
    }
    trajectoryBuffer.clear();
    for (SearchBatch& batch : batches) {
        batch.contexts.clear();
    }
}

void SearchThread::set_root_node(const std::shared_ptr<Node>& node) {
    root = node.get();
    rootOwner = node;
    // Verdicts are the root team's unless the search says otherwise.
    if (node) {
        verdictTeam = node->get_team_to_play();
    }
}

void SearchThread::set_inference_worker_index(size_t workerIndex) {
    inferenceWorkerIndex = workerIndex;
}

void SearchThread::set_transposition_table(TranspositionTable* table) {
    transpositionTable = table;
}

void SearchThread::set_mate_candidate_table(MateCandidateTable* table) {
    mateCandidateTable = table;
}

void SearchThread::set_runtime_config(const SearchParams::RuntimeConfig& config) {
    runtimeConfig = config;
}

void SearchThread::set_verdict_team(Stockfish::Color team) {
    verdictTeam = team;
}

void SearchThread::backup(vector<TrajectoryEntry>& trajectory,
                          float valueToBackup) {
    // Process nodes in reverse order (from leaf to root)
    NodeType childType = trajectory.empty()
        ? NodeType::UNSOLVED
        : trajectory.back().node->get_node_type();
    if (childType == NodeType::WIN) {
        valueToBackup = 1.0f;
    } else if (childType == NodeType::LOSS) {
        valueToBackup = -1.0f;
    } else if (childType == NodeType::DRAW) {
        const Stockfish::Color leafTeam = trajectory.back().node->get_team_to_play();
        valueToBackup = leafTeam == verdictTeam.value_or(
                trajectory.front().node->get_team_to_play())
            ? -runtimeConfig.drawContempt
            : runtimeConfig.drawContempt;
    }
    
    for (auto it = trajectory.rbegin(); it != trajectory.rend(); ++it) {
        Node* node = it->node;
        int childIdx = it->selectedChildIdx;

        if (childIdx >= 0) {
            // Internal node - use the stored child index
            node->update_and_remove_virtual_loss(
                childIdx, valueToBackup, runtimeConfig.exactEdgeBackup);
            
            // MCTS Solver: propagate terminal states
            if (SearchParams::ENABLE_MCTS_SOLVER && childType != NodeType::UNSOLVED) {
                node->init_child_node_types();
                node->update_child_node_type(childIdx, childType);
                childType = node->get_node_type();
            } else {
                childType = NodeType::UNSOLVED;
            }
        } else {
            // Root or leaf without child selection
            node->update_terminal(valueToBackup);
        }
        valueToBackup = -valueToBackup;
    }
    
    // Note: moves are already undone during batch collection, no need to undo here
}

void SearchThread::cancel_virtual_losses(const vector<TrajectoryEntry>& trajectory) {
    for (const TrajectoryEntry& entry : trajectory) {
        if (entry.selectedChildIdx >= 0) {
            entry.node->remove_virtual_loss(entry.selectedChildIdx);
        }
    }
}

/**
 * @brief Runs a minibatch of MCTS iterations.
 * 
 * This collects leaves based on the engine's batch size, runs batched neural network inference,
 * then expands and backs up all leaves. This better utilizes GPU parallelism.
 */
/**
 * @brief Blocks on another worker's in-flight evaluation, bounded by the clock.
 *
 * A shared tree makes these waits common - and far more so once several GPUs
 * feed one tree, where workers meet on the same frontier constantly. The loop
 * that checks the move time sits one level above this call, so an unbounded
 * wait here runs straight through the end of the move: the wait carries the
 * deadline itself. A timed-out wait is reported as false and abandons the
 * batch; the worker then re-checks the clock and stops.
 *
 * @return true if the evaluation completed, false if the move time ran out.
 */
bool SearchThread::wait_for_pending_evaluation(Node& node) {
    const int moveTime = searchInfo ? searchInfo->get_move_time() : 0;
    if (moveTime <= 0) {
        // Node-limited and pondering searches have no deadline to enforce.
        node.wait_for_evaluation_completion();
        return true;
    }
    return node.wait_for_evaluation_completion_until([this] {
        return searchInfo->elapsed()
            >= searchInfo->get_effective_move_time();
    });
}

void SearchThread::collect_batch(SearchBatch& batch, Board& board,
                                 const TimeState& rootTime,
                                 bool allowReservationWait) {
    const int batchSize = currentBatchSize;
    vector<LeafContext>& batchContexts = batch.contexts;
    __half* obs = batch.observations;
    batchContexts.clear();
    int& validInferenceCount = batch.validInferenceCount;
    int& sameBatchCollisions = batch.sameBatchCollisions;
    int& reservationCollisions = batch.reservationCollisions;
    validInferenceCount = 0;
    sameBatchCollisions = 0;
    reservationCollisions = 0;

    // Leaves already accepted by this batch, or still in flight in the other
    // half of the inference pipeline, must not be selected again. As exhausted
    // subtrees are discovered they are added too, allowing the blocked frontier
    // to bubble toward the root instead of replaying the same collision path.
    std::unordered_set<const Node*> blockedNodes;
    blockedNodes.reserve(static_cast<size_t>(batchSize) * 4);
    if (pendingBatchIndex >= 0 && &batches[pendingBatchIndex] != &batch) {
        for (const LeafContext& pending : batches[pendingBatchIndex].contexts) {
            if (pending.leaf) {
                blockedNodes.insert(pending.leaf.get());
            }
        }
    }

    auto restore_selection = [&]() {
        cancel_virtual_losses(trajectoryBuffer);
        for (auto it = trajectoryBuffer.rbegin();
             it != trajectoryBuffer.rend(); ++it) {
            const JointActionCandidate& action = it->action;
            if (action.moveA != Stockfish::MOVE_NONE
                || action.moveB != Stockfish::MOVE_NONE) {
                board.unmake_moves(action.moveA, action.moveB);
            }
        }
    };
    
    // Phase 1: Collect batchSize leaf nodes
    constexpr int MAX_SELECTION_ATTEMPTS_PER_SLOT = 16;
    const int maxSelectionAttempts = batchSize * MAX_SELECTION_ATTEMPTS_PER_SLOT;
    int selectionAttempts = 0;
    std::shared_ptr<Node> pendingToWaitFor;
    while (static_cast<int>(batchContexts.size()) < batchSize &&
           selectionAttempts < maxSelectionAttempts) {
        selectionAttempts++;
        LeafContext ctx;
        trajectoryBuffer.clear();
        
        // Select and expand to get a leaf node (MCGS: with transposition lookup)
        LeafSelection selection = select_and_expand(
            board, rootTime, &blockedNodes);
        if (!selection.leaf) {
            if (selection.pendingEvaluation) {
                reservationCollisions++;
                pendingToWaitFor = selection.pendingEvaluation;
            } else {
                sameBatchCollisions++;
            }
            if (selection.exhaustedSubtree) {
                blockedNodes.insert(selection.exhaustedSubtree.get());
            }
            restore_selection();

            const bool rootExhausted = selection.exhaustedSubtree
                && selection.exhaustedSubtree.get() == root;
            if (rootExhausted && batchContexts.empty() && allowReservationWait
                && pendingToWaitFor) {
                if (!wait_for_pending_evaluation(*pendingToWaitFor)) {
                    break;
                }
                blockedNodes.clear();
                selectionAttempts = 0;
                pendingToWaitFor.reset();
                continue;
            }
            if (rootExhausted) {
                break;
            }
            if (batchContexts.empty()
                && selectionAttempts == maxSelectionAttempts
                && allowReservationWait && pendingToWaitFor) {
                if (!wait_for_pending_evaluation(*pendingToWaitFor)) {
                    break;
                }
                blockedNodes.clear();
                selectionAttempts = 0;
                pendingToWaitFor.reset();
            }
            continue;
        }
        const std::shared_ptr<Node>& leaf = selection.leaf;
        
        // A repeated leaf is not an independent simulation. Revert its
        // temporary selection state and leave the first trajectory responsible
        // for evaluating and backing up this position.
        bool isCollision = std::any_of(
            batchContexts.begin(), batchContexts.end(),
            [leaf](const LeafContext& previous) { return previous.leaf == leaf; });
        if (isCollision) {
            sameBatchCollisions++;
            blockedNodes.insert(leaf.get());
            if (selection.hasEvaluationReservation) {
                leaf->release_evaluation_reservation();
            }
            restore_selection();
            continue;
        }
        blockedNodes.insert(leaf.get());
        
        // Store trajectory
        ctx.trajectory = trajectoryBuffer;
        ctx.leaf = leaf;
        ctx.hasEvaluationReservation = selection.hasEvaluationReservation;
        ctx.teamToPlay = leaf->get_team_to_play();
        ctx.time = selection.time;
        
        // Check for terminal states
        // Track search moves independently per board. A combined tree depth is
        // insufficient in bughouse: one board can move while the other waits,
        // and an existing twofold on the waiting board is not thereby repeated.
        int searchPly = static_cast<int>(trajectoryBuffer.size()) - 1;
        std::array<int, 2> boardSearchPlies = {0, 0};
        for (const TrajectoryEntry& entry : trajectoryBuffer) {
            if (entry.action.moveA != Stockfish::MOVE_NONE) {
                ++boardSearchPlies[BOARD_A];
            }
            if (entry.action.moveB != Stockfish::MOVE_NONE) {
                ++boardSearchPlies[BOARD_B];
            }
        }
        searchInfo->set_max_depth(searchPly);
        const NodeType solvedType = SearchParams::ENABLE_MCTS_SOLVER
            ? ctx.leaf->get_node_type()
            : NodeType::UNSOLVED;
        if (solvedType != NodeType::UNSOLVED) {
            ctx.isTerminal = true;
            if (solvedType == NodeType::WIN) {
                ctx.terminalValue = 1.0f;
            } else if (solvedType == NodeType::LOSS) {
                ctx.terminalValue = -1.0f;
            } else {
                ctx.terminalValue = ctx.teamToPlay == verdictTeam.value_or(root->get_team_to_play())
                    ? -runtimeConfig.drawContempt
                    : runtimeConfig.drawContempt;
            }

            batchContexts.push_back(std::move(ctx));
            for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
                const JointActionCandidate& action = it->action;
                if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                    board.unmake_moves(action.moveA, action.moveB);
                }
            }
            continue;
        }

        int terminalEndInPly = 0;
        const TerminalOutcome terminalOutcome = classify_terminal_position(
            board, ctx.teamToPlay, verdictTeam.value_or(root->get_team_to_play()),
            ctx.time, boardSearchPlies, &terminalEndInPly,
            false, searchPly == 0 && !ctx.time.can_sit(ctx.teamToPlay));
        // Only the tree adopts the frozen-board loss. The mate provers share
        // classify_terminal_position() and report shortest lines, which a
        // loss three plies out would lengthen.
        TerminalOutcome treeOutcome = terminalOutcome;
        if (treeOutcome == TerminalOutcome::NONE && searchPly > 0
            && frozen_board_loss(board, ctx.teamToPlay, ctx.time)) {
            // The forced move on the frozen board, then the mate there.
            treeOutcome = TerminalOutcome::LOSS;
            terminalEndInPly = 3;
        }
        if (treeOutcome != TerminalOutcome::NONE) {
            ctx.isTerminal = true;
            if (treeOutcome == TerminalOutcome::WIN) {
                ctx.terminalValue = 1.0f;
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_win(terminalEndInPly);
                }
            } else if (treeOutcome == TerminalOutcome::LOSS) {
                ctx.terminalValue = -1.0f;
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_loss(terminalEndInPly);
                }
            } else {
                ctx.terminalValue = ctx.teamToPlay == verdictTeam.value_or(root->get_team_to_play())
                    ? -runtimeConfig.drawContempt
                    : runtimeConfig.drawContempt;
                // The node key contains the complete clamped repetition map,
                // so a repetition terminal now holds for every path sharing
                // this node and can safely participate in solver propagation.
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_draw(1);
                }
            }

            batchContexts.push_back(std::move(ctx));
            for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
                const JointActionCandidate& action = it->action;
                if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                    board.unmake_moves(action.moveA, action.moveB);
                }
            }
            continue;
        }
        
        // This leaf needs neural network inference
        ctx.isTerminal = false;
        if (!ctx.hasEvaluationReservation) {
            reservationCollisions++;
            restore_selection();
            continue;
        }
        ctx.leafHash = board.search_hash_key(ctx.teamToPlay, ctx.time);

        ctx.boardAOnTurn = board.side_to_move(BOARD_A) == ctx.teamToPlay;
        ctx.boardBOnTurn = board.side_to_move(BOARD_B) == ~ctx.teamToPlay;
        auto prepare_actions = [&](int boardNumber, bool onTurn,
                                   vector<Stockfish::Move>& actions,
                                   vector<uint8_t>& captures,
                                   vector<int>& policyIndices) {
            if (onTurn) {
                actions = board.legal_moves(boardNumber);
                std::erase_if(actions, [&](Stockfish::Move move) {
                    return !is_policy_move_representable(
                        board, boardNumber, move);
                });
            }
            actions.push_back(Stockfish::MOVE_NONE);
            captures.reserve(actions.size());
            policyIndices.reserve(actions.size());
            const Stockfish::Color side = board.side_to_move(boardNumber);
            for (Stockfish::Move move : actions) {
                captures.push_back(move != Stockfish::MOVE_NONE
                    && board.is_capture(boardNumber, move) ? 1 : 0);
                policyIndices.push_back(get_fast_policy_index(move, side));
            }
        };
        prepare_actions(BOARD_A, ctx.boardAOnTurn, ctx.actionsA,
                        ctx.capturesA, ctx.policyIndicesA);
        prepare_actions(BOARD_B, ctx.boardBOnTurn, ctx.actionsB,
                        ctx.capturesB, ctx.policyIndicesB);

        // Convert board to planes for this batch slot
        board_to_planes(board, obs + validInferenceCount * NB_INPUT_VALUES(),
                        ctx.teamToPlay, ctx.time);
        validInferenceCount++;
        
        batchContexts.push_back(std::move(ctx));
        
        // Undo moves to restore board for next selection
        for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
            const JointActionCandidate& action = it->action;
            if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                board.unmake_moves(action.moveA, action.moveB);
            }
        }
    }
    
    // TensorRT is built for a fixed batch. Duplicate the last valid row so
    // underfilled batches never upload stale or uninitialized host memory.
    if (validInferenceCount > 0) {
        const __half* paddingSource = obs
            + static_cast<size_t>(validInferenceCount - 1) * NB_INPUT_VALUES();
        for (int batchIndex = validInferenceCount; batchIndex < batchSize; ++batchIndex) {
            std::copy_n(
                paddingSource, NB_INPUT_VALUES(),
                obs + static_cast<size_t>(batchIndex) * NB_INPUT_VALUES());
        }
    }
}

void SearchThread::process_batch(
    SearchBatch& batch,
    const Engine::HalfInferenceOutputs& inferenceOutputs) {
    vector<LeafContext>& batchContexts = batch.contexts;
    int inferenceIdx = 0;
    for (auto& ctx : batchContexts) {
        if (ctx.isTerminal) {
            if (ctx.hasEvaluationReservation) {
                ctx.leaf->release_evaluation_reservation();
            }
            backup(ctx.trajectory, ctx.terminalValue);
        } else {
            if (SearchParams::ENABLE_MCTS_SOLVER
                && ctx.leaf->get_node_type() != NodeType::UNSOLVED) {
                ctx.leaf->release_evaluation_reservation();
                backup(ctx.trajectory, 0.0f);
                inferenceIdx++;
                continue;
            }

            // Non-terminal node - process NN output and expand
            const __half* batchValue = inferenceOutputs.value + inferenceIdx;
            const __half* batchPiA = inferenceOutputs.policyA
                + inferenceIdx * NB_POLICY_VALUES();
            const __half* batchPiB = inferenceOutputs.policyB
                + inferenceIdx * NB_POLICY_VALUES();
            const __half* batchWdl = inferenceOutputs.wdl
                ? inferenceOutputs.wdl + inferenceIdx * 3
                : nullptr;
            const __half* batchMovesLeft = inferenceOutputs.movesLeft
                ? inferenceOutputs.movesLeft + inferenceIdx
                : nullptr;
            const size_t jointFactorRank = inferenceOutputs.jointFactorRank;
            const size_t jointVocabularySize = NB_POLICY_VALUES() + 1;
            const __half* batchJointFactorsA = inferenceOutputs.jointFactorsA
                ? inferenceOutputs.jointFactorsA
                    + inferenceIdx * jointFactorRank * jointVocabularySize
                : nullptr;
            const __half* batchJointFactorsB = inferenceOutputs.jointFactorsB
                ? inferenceOutputs.jointFactorsB
                    + inferenceIdx * jointFactorRank * jointVocabularySize
                : nullptr;

            // Whether the team at this leaf may sit, from the clock state its
            // path reached it with.
            const bool leafTeamHasTimeAdvantage = ctx.time.can_sit(ctx.teamToPlay);
            
            vector<float> priorsA;
            vector<float> priorsB;
            
            // MOVE_NONE is always a valid option because it doesn't change the board state.
            // Even if in check, a team can "pass" on a board - the check persists until dealt with.
            // Double-pass requires time advantage and is invalid when both boards are on turn.
            // Without a time advantage and with both boards on turn, a pass on one
            // board is only legal when the other board captures.
            
            if (ctx.actionsA.size() == 1) {
                // Not on turn or no legal moves - MOVE_NONE is only option
                priorsA.push_back(1.0f);
            } else {
                // On turn with legal moves - can also pass (MOVE_NONE)
                priorsA = get_normalized_probability(
                    batchPiA, ctx.policyIndicesA, runtimeConfig.policyTemperature);
            }
            
            if (ctx.actionsB.size() == 1) {
                // Not on turn or no legal moves - MOVE_NONE is only option
                priorsB.push_back(1.0f);
            } else {
                // On turn with legal moves - can also pass (MOVE_NONE)
                priorsB = get_normalized_probability(
                    batchPiB, ctx.policyIndicesB, runtimeConfig.policyTemperature);
            }

            auto action_factors = [jointFactorRank, jointVocabularySize](
                const vector<Stockfish::Move>& actions,
                const vector<int>& policyIndices,
                const __half* factors) {
                vector<float> result;
                if (!factors || jointFactorRank == 0) {
                    return result;
                }
                result.reserve(actions.size() * jointFactorRank);
                for (size_t index = 0; index < actions.size(); ++index) {
                    const size_t policyIndex = actions[index] == Stockfish::MOVE_NONE
                        ? NB_POLICY_VALUES()
                        : static_cast<size_t>(policyIndices[index]);
                    for (size_t factor = 0; factor < jointFactorRank; ++factor) {
                        result.push_back(__half2float(
                            factors[factor * jointVocabularySize + policyIndex]));
                    }
                }
                return result;
            };
            const vector<float> jointFactorsA = action_factors(
                ctx.actionsA, ctx.policyIndicesA, batchJointFactorsA);
            const vector<float> jointFactorsB = action_factors(
                ctx.actionsB, ctx.policyIndicesB, batchJointFactorsB);

            // Expand leaf node and register in transposition table (MCGS)
            // Use leafTeamHasTimeAdvantage for the team making the move at this leaf.
            // The generator creates joint actions that THIS team will play.
            expand_leaf_node(ctx.leaf.get(), ctx.actionsA, ctx.actionsB,
                             priorsA, priorsB, leafTeamHasTimeAdvantage,
                             ctx.boardAOnTurn, ctx.boardBOnTurn,
                             ctx.capturesA, ctx.capturesB,
                             jointFactorsA, jointFactorsB,
                             jointFactorRank, ctx.leafHash);
            ctx.leaf->release_evaluation_reservation();
                
            // Backup value with WDL and moves-left shaping
            const float batchValueFloat = __half2float(*batchValue);
            float scalarValue = std::isfinite(batchValueFloat)
                ? std::clamp(batchValueFloat, -1.0f, 1.0f)
                : 0.0f;

            float neuralValue = scalarValue;
            if (runtimeConfig.enableWdlEval && batchWdl) {
                const float lossLogit = __half2float(batchWdl[0]);
                const float drawLogit = __half2float(batchWdl[1]);
                const float winLogit  = __half2float(batchWdl[2]);

                if (std::isfinite(lossLogit) &&
                    std::isfinite(drawLogit) &&
                    std::isfinite(winLogit)) {
                    const float maxLogit =
                        std::max({lossLogit, drawLogit, winLogit});

                    const float expLoss = std::exp(lossLogit - maxLogit);
                    const float expDraw = std::exp(drawLogit - maxLogit);
                    const float expWin  = std::exp(winLogit - maxLogit);
                    const float sumExp  = expLoss + expDraw + expWin;

                    if (std::isfinite(sumExp) && sumExp > 0.0f) {
                        const float pLoss = expLoss / sumExp;
                        const float pDraw = expDraw / sumExp;
                        const float pWin  = expWin / sumExp;

                        const float wdlValue =
                            pWin - pLoss - runtimeConfig.drawContempt * pDraw;

                        const float wdlWeight =
                            std::clamp(runtimeConfig.wdlValueWeight, 0.0f, 1.0f);

                        neuralValue =
                            (1.0f - wdlWeight) * scalarValue +
                            wdlWeight * wdlValue;
                    }
                }
            }

            if (batchMovesLeft && runtimeConfig.movesLeftDiscount > 0.0f) {
                // Assuming the network predicts plies/100 in [0,1].
                const float normalizedPlies = std::clamp(
                    __half2float(*batchMovesLeft), 0.0f, 1.0f);

                const float discount = std::clamp(
                    runtimeConfig.movesLeftDiscount, 0.0f, 1.0f);

                neuralValue *= 1.0f - discount * normalizedPlies;
            }
            neuralValue = std::clamp(neuralValue, -1.0f, 1.0f);

            backup(ctx.trajectory, neuralValue);

            inferenceIdx++;
        }
    }
    
    searchInfo->increment_nodes(static_cast<int>(batchContexts.size()));
    searchInfo->increment_same_batch_collisions(batch.sameBatchCollisions);
    searchInfo->increment_reservation_collisions(batch.reservationCollisions);
    batchContexts.clear();
    batch.validInferenceCount = 0;
}

void SearchThread::abort_batch(SearchBatch& batch) {
    int completedTerminals = 0;
    for (LeafContext& ctx : batch.contexts) {
        if (ctx.hasEvaluationReservation) {
            ctx.leaf->release_evaluation_reservation();
        }
        if (ctx.isTerminal) {
            backup(ctx.trajectory, ctx.terminalValue);
            completedTerminals++;
        } else {
            cancel_virtual_losses(ctx.trajectory);
        }
    }
    searchInfo->increment_nodes(completedTerminals);
    searchInfo->increment_same_batch_collisions(batch.sameBatchCollisions);
    searchInfo->increment_reservation_collisions(batch.reservationCollisions);
    batch.contexts.clear();
    batch.validInferenceCount = 0;
}

void SearchThread::run_iteration(Board& board, Engine* engine,
                                 const TimeState& rootTime,
                                 const std::atomic<bool>* keepRunning) {
    ensureBufferSize(engine->getBatchSize());

    if (pendingBatchIndex < 0) {
        SearchBatch& initialBatch = batches[0];
        collect_batch(initialBatch, board, rootTime, true);
        if (initialBatch.validInferenceCount == 0) {
            process_batch(initialBatch, {});
            return;
        }
        if (keepRunning && !keepRunning->load(std::memory_order_acquire)) {
            abort_batch(initialBatch);
            return;
        }
        if (!engine->enqueueInferenceHalf(
                initialBatch.observations, inferenceWorkerIndex)) {
            abort_batch(initialBatch);
            throw std::runtime_error("Batch inference submission failed");
        }
        pendingBatchIndex = 0;
    }

    const int completedBatchIndex = pendingBatchIndex;
    const int lookaheadBatchIndex = 1 - completedBatchIndex;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    SearchBatch& lookaheadBatch = batches[lookaheadBatchIndex];

    collect_batch(lookaheadBatch, board, rootTime, false);

    Engine::HalfInferenceOutputs inferenceOutputs;
    if (!engine->synchronizeInferenceHalf(
            inferenceOutputs, inferenceWorkerIndex)) {
        pendingBatchIndex = -1;
        abort_batch(completedBatch);
        abort_batch(lookaheadBatch);
        throw std::runtime_error("Batch inference completion failed");
    }
    pendingBatchIndex = -1;

    // A mate or stop may land while inference is in flight. Release the
    // lookahead reservations instead of submitting another batch afterward.
    const auto stopRequested = [keepRunning] {
        return keepRunning && !keepRunning->load(std::memory_order_acquire);
    };
    if (runtimeConfig.submitBeforeBackup && !stopRequested()
        && lookaheadBatch.validInferenceCount > 0) {
        // The GPU computes the lookahead while this thread backs up. The
        // engine double-buffers its host outputs, so this enqueue does not
        // overwrite the outputs process_batch is about to read.
        if (!engine->enqueueInferenceHalf(
                lookaheadBatch.observations, inferenceWorkerIndex)) {
            process_batch(completedBatch, inferenceOutputs);
            abort_batch(lookaheadBatch);
            throw std::runtime_error("Batch inference submission failed");
        }
        pendingBatchIndex = lookaheadBatchIndex;
        try {
            process_batch(completedBatch, inferenceOutputs);
        } catch (...) {
            // The worker's caller skips the pending-batch cleanup when a
            // search throws, so drain the lookahead here: no request may
            // outlive this search.
            pendingBatchIndex = -1;
            Engine::HalfInferenceOutputs discarded;
            engine->synchronizeInferenceHalf(discarded, inferenceWorkerIndex);
            abort_batch(lookaheadBatch);
            throw;
        }
        return;
    }
    process_batch(completedBatch, inferenceOutputs);

    if (stopRequested()) {
        abort_batch(lookaheadBatch);
        return;
    }
    if (lookaheadBatch.validInferenceCount == 0) {
        process_batch(lookaheadBatch, {});
        return;
    }
    if (!engine->enqueueInferenceHalf(
            lookaheadBatch.observations, inferenceWorkerIndex)) {
        abort_batch(lookaheadBatch);
        throw std::runtime_error("Batch inference submission failed");
    }
    pendingBatchIndex = lookaheadBatchIndex;
}

void SearchThread::finish_pending_iteration(Board& board, Engine* engine,
                                            const TimeState& rootTime) {
    if (pendingBatchIndex < 0) {
        return;
    }

    const int completedBatchIndex = pendingBatchIndex;
    pendingBatchIndex = -1;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    Engine::HalfInferenceOutputs inferenceOutputs;
    if (!engine->synchronizeInferenceHalf(
            inferenceOutputs, inferenceWorkerIndex)) {
        abort_batch(completedBatch);
        throw std::runtime_error("Batch inference completion failed");
    }
    process_batch(completedBatch, inferenceOutputs);
}

void SearchThread::discard_pending_iteration(Board& board, Engine* engine) {
    if (pendingBatchIndex < 0) {
        return;
    }

    const int completedBatchIndex = pendingBatchIndex;
    pendingBatchIndex = -1;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    Engine::HalfInferenceOutputs dummyOutputs;
    engine->synchronizeInferenceHalf(dummyOutputs, inferenceWorkerIndex);
    abort_batch(completedBatch);
}

SearchThread::CanonicalChildResult SearchThread::canonicalize_child(
    Board& board,
    Node* parent,
    int childIdx,
    const JointActionCandidate& action,
    shared_ptr<Node>& child,
    bool& hasEvaluationReservation,
    const TimeState& childTime) {
    if (!runtimeConfig.enableMCGS || !runtimeConfig.enableTranspositions
        || !transpositionTable) {
        return {child->is_expanded(), nullptr};
    }
    if (child->get_hash() != 0) {
        return {child->is_expanded(), nullptr};
    }

    const uint64_t childHash = board.search_hash_key(
        child->get_team_to_play(), childTime);
    child->set_hash(childHash);

    shared_ptr<Node> canonicalNode = transpositionTable->insertOrGet(
        childHash, child);
    // The overwhelmingly common case is a new node. Avoid scanning the whole
    // trajectory unless the table actually supplied a different candidate.
    if (canonicalNode == child) {
        return {child->is_expanded(), nullptr};
    }
    const bool isAncestor = std::any_of(
        trajectoryBuffer.begin(), trajectoryBuffer.end(),
        [&canonicalNode](const TrajectoryEntry& entry) {
            return entry.node == canonicalNode.get();
        });
    // Retain the guard as corruption/collision defence even though team is now
    // encoded in the search hash.
    const bool teamMismatch =
        canonicalNode->get_team_to_play() != child->get_team_to_play();
    if (isAncestor || teamMismatch) {
        return {child->is_expanded(), nullptr};
    }

    if (hasEvaluationReservation) {
        child->release_evaluation_reservation();
        hasEvaluationReservation = false;
    }
    parent->replace_child(childIdx, canonicalNode);
    child = std::move(canonicalNode);

    if (child->is_expanded()) {
        return {true, nullptr};
    }
    if (child->get_node_type() != NodeType::UNSOLVED) {
        return {false, nullptr};
    }
    if (!child->try_reserve_evaluation()) {
        parent->remove_virtual_loss(childIdx);
        board.unmake_moves(action.moveA, action.moveB);
        return {false, child};
    }
    if (child->is_expanded()
        || child->get_node_type() != NodeType::UNSOLVED) {
        child->release_evaluation_reservation();
        return {child->is_expanded(), nullptr};
    }

    hasEvaluationReservation = true;
    return {false, nullptr};
}

/**
 * @brief Selects a leaf node and expands all actions in policy order with MCGS.
 * 
 * MCGS Enhancement: When expanding a new child, checks the transposition table
 * first. If the resulting position already exists, reuses that node instead of
 * creating a new one. This transforms the tree into a DAG for better convergence.
 * 
 * @param board The current board state (will be modified during selection)
 * @param rootTime Clock state at the root. Each action on the way down is
 *        charged to the team playing it, so every node is judged - who may
 *        sit, its hash, its terminal status - by the clock its path reached.
 */
LeafSelection SearchThread::select_and_expand(
    Board& board,
    bool teamHasTimeAdvantage,
    const std::unordered_set<const Node*>* blockedNodes) {
    const Stockfish::Color rootTeam = root
        ? root->get_team_to_play() : Stockfish::WHITE;
    return select_and_expand(
        board, TimeState::legacy(rootTeam, teamHasTimeAdvantage), blockedNodes);
}

LeafSelection SearchThread::select_and_expand(
    Board& board,
    const TimeState& rootTime,
    const std::unordered_set<const Node*>* blockedNodes) {
    shared_ptr<Node> currentNode = rootOwner.lock();
    if (!currentNode) {
        return {};
    }
    shared_ptr<Node> nextNode;
    int childIdx;
    bool hasEvaluationReservation = false;
    TimeState pathTime = rootTime;
    // The clock state after the current node's team plays its action, read
    // from the position before that action is made.
    auto time_after_action = [&](Node& node) {
        TimeState next = pathTime;
        const Stockfish::Color actingTeam = node.get_team_to_play();
        next.advance(actingTeam, board.on_turn_on_both_boards(actingTeam));
        return next;
    };

    // Root node has no incoming action, -1 means no child selected yet
    trajectoryBuffer.emplace_back(currentNode, JointActionCandidate(), -1);

    while (true) {
        if (blockedNodes && blockedNodes->contains(currentNode.get())) {
            return {
                nullptr,
                false,
                currentNode->is_evaluation_pending() ? currentNode : nullptr,
                currentNode};
        }

        if (SearchParams::ENABLE_MCTS_SOLVER
            && currentNode->get_node_type() != NodeType::UNSOLVED) {
            break;
        }

        // If not expanded, this is a leaf node
        if (!currentNode->is_expanded()) {
            if (!hasEvaluationReservation) {
                if (!currentNode->try_reserve_evaluation()) {
                    return {nullptr, false, currentNode, currentNode};
                }
                if (currentNode->is_expanded()
                    || currentNode->get_node_type() != NodeType::UNSOLVED) {
                    currentNode->release_evaluation_reservation();
                    continue;
                }
                hasEvaluationReservation = true;
            }
            break;
        }

        std::optional<MateCandidateHint> mateHint;
        if (SearchParams::internal_mate_probe_bias_enabled(
                runtimeConfig.internalMateProbeMode)
            && mateCandidateTable) {
            const uint64_t positionHash = currentNode->get_hash();
            if (positionHash != 0) {
                mateHint = mateCandidateTable->lookup(positionHash);
            }
        }

        // Grow the large Cartesian joint-action space as the node earns visits.
        const JointActionCandidate* hintAction =
            mateHint ? &mateHint->action : nullptr;
        if (currentNode->should_expand_new_child(runtimeConfig, hintAction)) {
            // Expand first to atomically get the action
            JointActionCandidate expandedAction;
            bool expandedChildReserved = false;
            nextNode = currentNode->expand_next_joint_child(
                nullptr, 0, expandedAction, runtimeConfig, &childIdx, true,
                &expandedChildReserved, true, hintAction);
            
            if (nextNode) {
                const TimeState childTime = time_after_action(*currentNode);
                // Make moves with the actual expanded action
                board.make_moves(expandedAction.moveA, expandedAction.moveB);

                const CanonicalChildResult canonicalResult = canonicalize_child(
                    board, currentNode.get(), childIdx, expandedAction, nextNode,
                    expandedChildReserved, childTime);
                if (canonicalResult.pendingEvaluation) {
                    return {
                        nullptr, false, canonicalResult.pendingEvaluation,
                        canonicalResult.pendingEvaluation};
                }
                if (blockedNodes && blockedNodes->contains(nextNode.get())) {
                    if (expandedChildReserved) {
                        nextNode->release_evaluation_reservation();
                    }
                    currentNode->remove_virtual_loss(childIdx);
                    board.unmake_moves(
                        expandedAction.moveA, expandedAction.moveB);
                    return {nullptr, false, nullptr, nextNode};
                }

                // Update the parent trajectory entry with the selected child index
                trajectoryBuffer.back().selectedChildIdx = childIdx;
                
                trajectoryBuffer.emplace_back(nextNode, expandedAction, -1);
                pathTime = childTime;

                if (canonicalResult.expanded) {
                    currentNode = nextNode;
                    hasEvaluationReservation = false;
                    continue;
                }
                
                // Return the newly expanded leaf
                LeafSelection expandedLeaf{nextNode, expandedChildReserved};
                expandedLeaf.time = pathTime;
                return expandedLeaf;
            }
        }

        // Standard PUCT selection among expanded children
        Node::ChildSelection selection =
            currentNode->select_child_and_apply_virtual_loss(
                runtimeConfig, blockedNodes, hintAction);
        if (!selection.child || selection.childIdx < 0) {
            if (!selection.pendingEvaluation
                && currentNode->should_expand_new_child(runtimeConfig, hintAction)) {
                continue;
            }
            return {
                nullptr, false, selection.pendingEvaluation, currentNode};
        }
        nextNode = selection.child;
        childIdx = selection.childIdx;
        hasEvaluationReservation = selection.hasEvaluationReservation;

        JointActionCandidate action = currentNode->get_joint_action(childIdx);
        const TimeState childTime = time_after_action(*currentNode);
        board.make_moves(action.moveA, action.moveB);

        const CanonicalChildResult canonicalResult = canonicalize_child(
            board, currentNode.get(), childIdx, action, nextNode,
            hasEvaluationReservation, childTime);
        if (canonicalResult.pendingEvaluation) {
            return {
                nullptr, false, canonicalResult.pendingEvaluation,
                canonicalResult.pendingEvaluation};
        }
        if (blockedNodes && blockedNodes->contains(nextNode.get())) {
            if (hasEvaluationReservation) {
                nextNode->release_evaluation_reservation();
            }
            currentNode->remove_virtual_loss(childIdx);
            board.unmake_moves(action.moveA, action.moveB);
            return {nullptr, false, nullptr, nextNode};
        }

        // Update the parent trajectory entry with the selected child index
        trajectoryBuffer.back().selectedChildIdx = childIdx;
        trajectoryBuffer.emplace_back(nextNode, action, -1);
        currentNode = nextNode;
        pathTime = childTime;
    }

    LeafSelection selected{currentNode, hasEvaluationReservation};
    selected.time = pathTime;
    return selected;
}

/**
 * @brief Expands a leaf node with joint action candidates using lazy priority queue.
 * Thread-safe: Uses atomic try_init_and_expand to prevent race conditions.
 * 
 * MCGS Enhancement: After initializing the leaf node, we register the first child
 * in the transposition table. Note that during leaf expansion, the first child's
 * position hash is not known yet (would require making moves), so we only register
 * the leaf node itself. Child transpositions are handled during select_and_expand.
 * 
 * @param teamHasTimeAdvantage If true, team is up on time and can sit when on turn
 * @param boardAOnTurn True if it's this team's turn on board A
 * @param boardBOnTurn True if it's this team's turn on board B
 * @param positionHash Zobrist hash of the leaf position for transposition table
 */
void SearchThread::expand_leaf_node(Node* leaf,
                                    const vector<Stockfish::Move>& actionsA,
                                    const vector<Stockfish::Move>& actionsB,
                                    const vector<float>& priorsA,
                                    const vector<float>& priorsB,
                                    bool teamHasTimeAdvantage,
                                    bool boardAOnTurn,
                                    bool boardBOnTurn,
                                    const vector<uint8_t>& capturesA,
                                    const vector<uint8_t>& capturesB,
                                    const vector<float>& jointFactorsA,
                                    const vector<float>& jointFactorsB,
                                    size_t jointFactorRank,
                                    uint64_t positionHash) {
    // Store the position hash in the node for MCGS
    if (positionHash != 0) {
        leaf->set_hash(positionHash);
    }
    
    // Atomically try to initialize and expand if not already done
    // This is safe for concurrent access from multiple threads
    leaf->try_init_and_expand(actionsA, actionsB, priorsA, priorsB,
                              teamHasTimeAdvantage, boardAOnTurn, boardBOnTurn,
                              runtimeConfig, capturesA, capturesB,
                              jointFactorsA, jointFactorsB, jointFactorRank,
                              leaf->get_team_to_play()
                                      == verdictTeam.value_or(root->get_team_to_play())
                                  ? g_requiredMoveBoard : REQUIRE_MOVE_NONE);
    
    // Note: The first child created during try_init_and_expand doesn't have its
    // hash computed yet (would require board access). However, when that child
    // is later traversed through select_and_expand, if it's unexpanded, the
    // transposition lookup will happen at that time based on the board state.
    // This is slightly less efficient than computing the hash during expansion,
    // but avoids complexity of passing the board to try_init_and_expand.
}
