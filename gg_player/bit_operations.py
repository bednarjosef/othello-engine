import time
from typing import Literal


# functions to create test boards
def get_longest_in_col(board: list[list]):
    cols = len(board[0])
    col_lengths = [0] * cols
    for col in range(cols):
        longest_v = 0
        for row in board:
            value = row[col]
            longest_v = max(longest_v, len(str(value)))
        col_lengths[col] = longest_v
    return col_lengths


def print_board(board: list[list]):
    col_lengths = get_longest_in_col(board)
    for row in board:
        row_str = ''
        for idx, value in enumerate(row):
            length = len(str(value))
            max_len = col_lengths[idx]
            diff = max_len - length
            row_str = row_str + ' ' * max(1, diff + 1) + str(value)
        print(row_str)


def generate_board(n_rows, n_cols) -> list[list[int]]:
    data = []
    for row_idx in range(n_rows):
        row = [0] * n_cols
        for col_idx in range(n_cols):
            row[col_idx] = -1
            if col_idx == n_cols / 2 - 1 and row_idx == n_rows / 2 - 1:
                row[col_idx] = 0
            if col_idx == n_cols / 2 - 1 and row_idx == n_rows / 2:
                row[col_idx] = 1
            if col_idx == n_cols / 2 and row_idx == n_rows / 2 - 1:
                row[col_idx] = 1
            if col_idx == n_cols / 2 and row_idx == n_rows / 2:
                row[col_idx] = 0
        data.append(row)
    return data


FULL_MASK = (1 << 64) - 1  # make sure hashes are in n bits
NOT_LEFT_COL_MASK = 0xfefefefefefefefe  # everything 1s but left-most column 0s
NOT_RIGHT_COL_MASK = 0x7f7f7f7f7f7f7f7f  # everything 1s but right-most column 0s

directions = [
    (1, 'L', NOT_RIGHT_COL_MASK),  # masks so that when a bit travels from the left column instantly to the right, it gets masked out on the right
    (1, 'R', NOT_LEFT_COL_MASK),
    (8, 'L', FULL_MASK),
    (8, 'R', FULL_MASK),
    (9, 'L', NOT_RIGHT_COL_MASK),
    (7, 'L', NOT_LEFT_COL_MASK),
    (7, 'R', NOT_RIGHT_COL_MASK),
    (9, 'R', NOT_LEFT_COL_MASK)
]


def mask(bits: int):
    return bits & FULL_MASK


def print_bits(bits: int):
    bit_string = format(bits & FULL_MASK, f"0{64}b")
    # value = int(bit_string, 2)
    print(bit_string)


# A 'static' class to make it clear when bit operations are being used in the main search code.
class Bit():
    @staticmethod
    def count_difference(my_bitboard: int, opp_bitboard: int) -> int:
        '''Get the difference of bit counts of the players bitboards (= the final score)'''
        return my_bitboard.bit_count() - opp_bitboard.bit_count()

    @staticmethod
    def position_to_bit(row: int, column: int):
        bit_index = 8 * row + column  # position on the board from top-left and index of the bit from the right
        return mask(1 << bit_index)  # shift the 0...01 bit left by bit_index positions

    @staticmethod
    def bit_to_position(bit: int):
        bit_index = bit.bit_length() - 1  # 0...01 -> (0, 0), 0..010 -> (0, 1)
        row_index = bit_index // 8
        col_index = bit_index % 8
        return row_index, col_index  # from top-left
    
    @staticmethod
    def count_empties(my_bitboard: int, opp_bitboard: int) -> int:
        return 64 - (my_bitboard | opp_bitboard).bit_count()
    
    @staticmethod
    def lowest_bit(bitboard: int) -> int:
        return bitboard & -bitboard

    @staticmethod
    def color_at(my_bitboard: int, opp_bitboard: int, position_bit: int) -> Literal[0, 1, 2]:
        # current player
        if my_bitboard & position_bit:
            return 0
        # opponent
        if opp_bitboard & position_bit:
            return 1
        # empty
        return 2

    @staticmethod
    def from_array(board: list[list[int]], player: int) -> tuple[int, int]:
        bits_player = 0
        bits_opponent = 0
        for r in range(len(board)):
            for c in range(len(board[r])):
                value = board[r][c]
                if value == -1:
                    continue

                position_bit = Bit.position_to_bit(r, c)
                if value == player:
                    bits_player |= position_bit  # set the bits of bitboard0 to bitboard0 OR position_bit
                else:
                    bits_opponent |= position_bit
                    
        return mask(bits_player), mask(bits_opponent)
    
    @staticmethod
    def to_array(bitboard0: int, bitboard1: int, to_play=None):
        board = [[(0 if to_play is not None else -1) for _ in range(8)] for _ in range(8)]
        while bitboard0:  # loop through all stones
            b = bitboard0 & -bitboard0
            bitboard0 ^= b
            r, c = Bit.bit_to_position(b)
            board[r][c] = 1 if to_play == 0 else -1 if to_play == 1 else 0

        while bitboard1:  # loop through all stones
            b = bitboard1 & -bitboard1
            bitboard1 ^= b
            r, c = Bit.bit_to_position(b)
            board[r][c] = -1 if to_play == 0 else 1 if to_play == 1 else 1
        return board

    @staticmethod
    def shift(bits: int, direction: tuple[int, Literal['L', 'R'], int]):
        distance, direc, edge_mask = direction
        bits &= edge_mask
        if direc == 'L':
            return (bits << distance) & FULL_MASK
        if direc == 'R':
            return (bits >> distance) & FULL_MASK

    @staticmethod
    def moves(bits0: int, bits1: int):
        taken = bits0 | bits1
        free = ~taken & FULL_MASK
        moves0 = 0

        for direction in directions:
            x = Bit.shift(bits0, direction) & bits1  # all of opponent bits that are next to my bit in this direction
            for _ in range(5):  # can check a maximum of 7 positions in a direction (we are on the 8th)
                x |= Bit.shift(x, direction) & bits1  # creates a line of n opponent bits in a row next to my original bit it in this direction
            moves0 |= Bit.shift(x, direction) & free  # take all of the opponent bits that are in lines from my bits and get the empty bit that closes the line off
        return moves0

    @staticmethod
    def next_board(bits0: int, bits1: int, move: int):  # assumes move is a legal move
        flipped_stones = 0  # store all of the flipped bits here
        for direction in directions:
            bits_in_line = 0  # store all of the potentially flipped bits in the current direction
            position = Bit.shift(move, direction)  # first check if the bit next to the bit of the move in the current direction is the opponent's
            while position & bits1:  # continue checking following bits in the direction until they are not the opponent's
                bits_in_line |= position  # if the bit belongs to the opponent 'add' it to the line
                position = Bit.shift(position, direction)  # continue checking next bit in the direction
                
            if position & bits0:  # confirm that the line is bounded by bits from bits0
                flipped_stones |= bits_in_line  # line in the current direction will be flipped, 'add' to buffer
        
        # Add the move and the flipped stones to the player's bitboard
        bits0 |= move
        bits0 |= flipped_stones

        # Remove the flipped stones from the opponent's bitboard
        bits1 ^= flipped_stones

        return bits0, bits1  # return both players' new bitboards


if __name__ == '__main__':
    board = generate_board(8, 8)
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
    bits0, bits1 = Bit.from_array(board)

    m = Bit.moves(bits0, bits1)
    m_count = m.bit_count()
    lsb = m & -m
    print_bits(lsb)
    print(m_count)

    f0, f1 = Bit.next_board(bits0, bits1, lsb)
    print_bits(f0)
    print_bits(f1)
