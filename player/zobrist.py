## Inspired by https://en.wikipedia.org/wiki/Zobrist_hashing

import random
from typing import Literal, Optional

class Zobrist():
    def __init__(self):
        generator = random.Random(42)  # constant seed
        self.keys = [[generator.getrandbits(64) for _ in range(64)] for _ in range(2)]  # assign each location on the board a random value for each player
        self.turn_key = generator.getrandbits(64)  # a random value XOR'd when it's player 0's turn to play
        self.mask = (1 << 64) - 1  # make sure hashes are in 64 bits
        self.table: dict[int, tuple[int, int, int, Optional[int]]] = {}  # transposition table: dict[key, (evaluation, depth, flag, move)]
        self._EXACT, self._LOWER, self._UPPER = 0, 1, 2  # flags  # TODO

    def save(self, key, evaluation, depth, flag, move):
        self.table[key] = (evaluation, depth, flag, move)

    def hash(self, my_bitboard: int, opp_bitboard: int, player: Literal[0, 1]):  # TODO
        if player == 0:
            player_0_bitboard = my_bitboard
            player_1_bitboard = opp_bitboard
        else:
            player_1_bitboard = my_bitboard
            player_0_bitboard = opp_bitboard

        h = 0
        bb = player_0_bitboard
        while bb:
            b = bb & -bb
            h ^= self.keys[0][b.bit_length() - 1]
            bb ^= b
        bb = player_1_bitboard
        while bb:
            b = bb & -bb
            h ^= self.keys[1][b.bit_length() - 1]
            bb ^= b
        if player == 0:
            h ^= self.turn_key
        return h & self.mask
    
    def __len__(self):
        return len(self.table)

    def __getitem__(self, key):
        return self.table.get(key, None)
    