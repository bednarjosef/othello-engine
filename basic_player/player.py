from typing import Literal, Optional, Tuple

from player_skeleton import PlayerSkeleton
from bit_operations import Bit
from time_manager import Timeout, calculate_deadline, check_time
from zobrist import Zobrist

from constants import INF, FLAT_WEIGHTS

CORNERS_BITS = (
    Bit.position_to_bit(0, 0) | Bit.position_to_bit(0, 7) |
    Bit.position_to_bit(7, 0) | Bit.position_to_bit(7, 7)
)

class MyPlayer(PlayerSkeleton):
    '''GG. A/B negamax with iterative deepening, bitboards, zobrist hashing.'''
    def __init__(self, my_color, opponent_color):  # initiated in the game loop using 0 and 1 or 1 and 0
        super().__init__(my_color, opponent_color)
        self.zobrist = Zobrist()
        self.max_depth = 64
        self.timeout_s = 1.0
        self.buffer_s = 0.1

    # This method gets called by the game loop
    def select_move(self, board):
        '''Select a move using iterative deepening'''
        self.deadline, self.node_count = calculate_deadline(self.timeout_s), 0
        move = self.iterative_deepening(board, verbose=True)
        return move

    def iterative_deepening(self, board, verbose=False) -> Tuple[int, int]:
        my_bitboard, opp_bitboard = Bit.from_array(board, self.my_color)
        last_move, last_depth = None, None

        for depth in range(1, self.max_depth + 1):
            try:
                _score, move = self.search(depth, self.my_color, my_bitboard, opp_bitboard, -INF, INF, previous_move=last_move)
                last_move, last_depth = move, depth
            # Time ran out
            except Timeout:
                break
        
        if verbose:
            print(f'VX searched {self.node_count} nodes - completed depth {last_depth}.')

        if not last_move:
            return None  # TODO: fist try to pick a backup move
        
        return Bit.bit_to_position(last_move)

    def order_moves(self, moves_bits: int, prev_best_bit: Optional[int]) -> list[int]:  # TODO: UNDERSTAND, IMPROVE
        corners = moves_bits & CORNERS_BITS
        others = moves_bits & ~CORNERS_BITS

        ordered = []
        # PV move first if it’s in the current legal set
        if prev_best_bit is not None and (moves_bits & prev_best_bit):
            ordered.append(prev_best_bit)
            # remove from buckets if present
            if corners & prev_best_bit:
                corners ^= prev_best_bit
            if others & prev_best_bit:
                others ^= prev_best_bit

        # then all corners
        cb = corners
        while cb:
            lsb = cb & -cb
            ordered.append(lsb)
            cb ^= lsb

        # then the rest
        ob = others
        while ob:
            lsb = ob & -ob
            ordered.append(lsb)
            ob ^= lsb

        return ordered
    
    def query_zobrist(self, current_depth: int, zobrist_key: int, alpha: int, beta: int):
        saved = self.zobrist[zobrist_key]
        if saved:
            evaluation, depth, flag, move = saved
            if depth >= current_depth:
                if flag == self.zobrist._LOWER:
                    alpha = max(alpha, evaluation)
                if flag == self.zobrist._UPPER:
                    beta = min(beta, evaluation)
                if flag == self.zobrist._EXACT or alpha >= beta:
                    return evaluation, move, alpha, beta
                
        return None, None, alpha, beta
    
    def handle_cutoff(self, depth: int, player: int, my_bitboard: int, opp_bitboard: int, alpha: int, beta: int, my_moves: int) -> Tuple[bool, int]:
        # check for game end
        opp_moves = Bit.moves(opp_bitboard, my_bitboard)
        if my_moves == 0 and opp_moves == 0:
            should_cutoff = True
            evaluation = self.final_eval(my_bitboard, opp_bitboard)
            return should_cutoff, evaluation

        # check for depth reached
        if depth == 0:
            should_cutoff = True
            evaluation = self.heuristic(my_bitboard, opp_bitboard, my_moves, opp_moves)
            return should_cutoff, evaluation

        # check for pass - no moves but depth != 0
        if my_moves == 0:
            should_cutoff = True
            opp_score, _ = self.search(depth - 1, 1 - player, opp_bitboard, my_bitboard, alpha=-beta, beta=-alpha)
            evaluation = -opp_score 
            return should_cutoff, evaluation

        return False, None

    def search(self, depth: int, player: Literal[0, 1], my_bitboard: int, opp_bitboard: int, alpha: int, beta: int, previous_move: int = None) -> Tuple[int, int]:
        '''Execute a negamax A/B search to the specified depth.'''
        # Initialize variables, setup
        check_time(self.deadline, self.buffer_s)
        opponent = 1 - player
        self.node_count += 1
        start_alpha, start_beta = alpha, beta
        best_score, best_move = -INF, None

        # Hash the board position and check whether it has already been evaluated, update alfa & beta accordingly
        board_hash = self.zobrist.hash(my_bitboard, opp_bitboard, player)
        saved_evaluation, saved_move, alpha, beta = self.query_zobrist(depth, board_hash, alpha, beta)
        if saved_evaluation is not None:
            return saved_evaluation, saved_move

        # Check if the search should cutoff here (either depth == 0 or moves == 0)
        moves = Bit.moves(my_bitboard, opp_bitboard)
        should_cutoff, evaluation = self.handle_cutoff(depth, player, my_bitboard, opp_bitboard, alpha, beta, moves)
        if should_cutoff:
            self.zobrist.save(key=board_hash, evaluation=evaluation, depth=depth, flag=self.zobrist._EXACT, move=None)
            return evaluation, None
        
        # Order moves for A/B and recursively search each one with depth = depth - 1
        moves = self.order_moves(moves, previous_move)
        for move in moves:
            next_my_bitboard, next_opp_bitboard = Bit.next_board(my_bitboard, opp_bitboard, move)
            opp_score, _ = self.search(depth - 1, opponent, next_opp_bitboard, next_my_bitboard, alpha=-beta, beta=-alpha)
            my_score = -opp_score

            if my_score > best_score:
                best_score, best_move = my_score, move
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:  # prune
                break
        
        if best_score <= start_alpha:
            flag = self.zobrist._UPPER
        elif best_score >= start_beta:
            flag = self.zobrist._LOWER
        else:
            flag = self.zobrist._EXACT
        self.zobrist.save(key=board_hash, evaluation=best_score, depth=depth, flag=flag, move=best_move)
        return best_score, best_move
    
    def final_eval(self, my_bitboard: int, opp_bitboard: int) -> int:
        '''Board evaluation for game end - pure difference of the amount of stones owned.'''
        return Bit.count_difference(my_bitboard, opp_bitboard)

    def heuristic(self, my_bitboard: int, opp_bitboard: int, my_moves: int, opp_moves: int) -> int:
        score = 0
        full_bitboard = my_bitboard | opp_bitboard
        taken_count = full_bitboard.bit_count()
        empty_count = 64 - taken_count
        rounds_played = taken_count - 4

        # add & subtract scores weighted scores
        bb = my_bitboard
        while bb:  # loop through all stones
            b = bb & -bb
            score += FLAT_WEIGHTS[b.bit_length() - 1]
            bb ^= b
        bb = opp_bitboard
        while bb:
            b = bb & -bb
            score -= FLAT_WEIGHTS[b.bit_length() - 1]
            bb ^= b

        # if rounds_played <= 40:
        #     score -= Bit.count_difference(my_bitboard, opp_bitboard) * 3

        # if 20 <= rounds_played <= 40:
        #     score += (Bit.count_difference(my_moves, opp_moves)) * 5  # TODO: adjust higher?

        # TODO: parity - of the number of empty regions, we want as many of them as possible to have an odd amount of empties
        # if empty_count <= 20:
        #     odd = empty_count % 2 != 0
        #     parity_score = round(50 * 20 / max(1, empty_count))
        #     if odd:
        #         score += parity_score
        #     if not odd:
        #         score -= parity_score

        score += (Bit.count_difference(my_moves, opp_moves)) * 5  # TODO: adjust higher?

        if empty_count <= 14:  # TODO: probably better to lower this?
            score += (self.final_eval(my_bitboard, opp_bitboard)) * 10  # TODO: lower this constant?
        return score


if __name__ == '__main__':
    player = MyPlayer(0, 1)
    
    board = [
        [ 0,  0,  0,  0,  0,  0,  0,  0],
        [-1, -1,  1,  0,  1,  0,  1,  1],
        [-1, -1,  1,  1,  0,  1,  0,  1],
        [-1,  1,  1,  0,  1,  0,  1,  1],
        [-1,  1,  1,  0,  1,  1, -1,  1],
        [-1,  1,  0,  1,  1, -1, -1, -1],
        [ 1,  1,  1,  1, -1, -1, -1, -1],
        [ 0, -1, -1, -1, -1, -1, -1, -1]
    ]

    move = player.select_move(board)
    print(move)
