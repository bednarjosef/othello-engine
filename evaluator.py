"""Load Edax evaluation weights and reproduce the evaluator in Python."""

from __future__ import annotations

from array import array
import struct
from pathlib import Path
import time
from typing import Sequence

from generated_tables import EVAL_N_FEATURE, EVAL_N_PLY, EVAL_N_WEIGHT, EVAL_PACKED_SIZE, EVAL_SIZE, FEATURE_COORDS, FEATURE_OFFSET, WEIGHT_OFFSET

SCORE_MIN = -64
SCORE_MAX = 64

_EDAX = 0x45444158
_EVAL = 0x4556414C
_XADE = 0x58414445
_LAVE = 0x4C415645

_POWER3 = tuple(3**i for i in range(10))
_OPPONENT_DIGIT = (1, 0, 2)
_PACKED_LENGTH = sum(EVAL_PACKED_SIZE)
_MASK_64 = (1 << 64) - 1


def _div_trunc(value: int, divisor: int) -> int:
    if value >= 0:
        return value // divisor
    return -((-value) // divisor)


def color_at(player_bits: int, opponent_bits: int, position_index: int) -> int:
    return 2 - 2 * ((player_bits >> position_index) & 1) - ((opponent_bits >> position_index) & 1)


def _compute_features(player_bits: int, opponent_bits: int) -> list[int]:
    features = [0] * (EVAL_N_FEATURE + 1)
    for feautre_idx, coords in enumerate(FEATURE_COORDS):  # loop through each of the 47 features coordinates
        value = 0
        for position in coords:  # loop through each disc of this feature (predefined order)
            value = value * 3 + color_at(player_bits, opponent_bits, position)
        features[feautre_idx] = value + FEATURE_OFFSET[feautre_idx]

    # return indices showing which variation of that feature to find weights for 
    return features


def scale_score(raw_score: int) -> int:
    '''Scale raw score to range from -64 to 64'''
    adjusted = raw_score + 64 if raw_score > 0 else raw_score - 64
    scaled = _div_trunc(adjusted, 128)
    if scaled <= SCORE_MIN:
        return SCORE_MIN + 1
    if scaled >= SCORE_MAX:
        return SCORE_MAX - 1
    return scaled


def get_ply(player_bits: int, opponent_bits: int) -> int:
    '''Get the "ply" - the index of the current round move.'''
    empties = 64 - (player_bits | opponent_bits).bit_count()
    ply = 60 - empties
    return ply  # max(0, min(EVAL_N_PLY - 1, ply))


def _player_feature(sym: Sequence[int], length: int, pattern: int) -> int:
    total = 0
    for i in range(length):
        digit = (pattern // _POWER3[sym[i]]) % 3
        total += digit * _POWER3[i]
    return total


def _opponent_feature(pattern: int, length: int) -> int:
    result = 0
    multiplier = 1
    for _ in range(length):
        result += _OPPONENT_DIGIT[pattern % 3] * multiplier
        pattern //= 3
        multiplier *= 3
    return result


def _unpack_symmetry(length: int, size: int, sym: Sequence[int]) -> tuple[list[int], list[int]]:
    pack_player = [0] * size
    pack_opponent = [0] * size
    count = 0
    for idx in range(size):
        j = _player_feature(sym, length, idx)
        if j < idx:
            pack_player[idx] = pack_player[j]
        else:
            pack_player[idx] = count
            count += 1
        pack_opponent[_opponent_feature(idx, length)] = pack_player[idx]
    return pack_player, pack_opponent


def _build_packers() -> tuple[tuple[list[int], list[int]], ...]:
    sym_s10 = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
    sym_c10 = [9, 8, 7, 6, 4, 5, 3, 2, 1, 0]
    sym_c9 = [0, 2, 1, 4, 3, 5, 7, 6, 8]

    pack_c9 = _unpack_symmetry(9, 19683, sym_c9)
    pack_c10 = _unpack_symmetry(10, 59049, sym_c10)
    pack_s10 = _unpack_symmetry(10, 59049, sym_s10)
    pack_s8 = _unpack_symmetry(8, 6561, sym_s10[2:])
    pack_s7 = _unpack_symmetry(7, 2187, sym_s10[3:])
    pack_s6 = _unpack_symmetry(6, 729, sym_s10[4:])
    pack_s5 = _unpack_symmetry(5, 243, sym_s10[5:])
    pack_s4 = _unpack_symmetry(4, 81, sym_s10[6:])

    return (
        pack_c9,
        pack_c10,
        pack_s10,
        pack_s10,
        pack_s8,
        pack_s8,
        pack_s8,
        pack_s8,
        pack_s7,
        pack_s6,
        pack_s5,
        pack_s4,
    )


_PACKERS = _build_packers()


def _read_u32(handle) -> int:
    data = handle.read(4)
    if len(data) != 4:
        raise IOError("Unexpected EOF while reading eval.dat header")
    return struct.unpack('<I', data)[0]


def _read_double(handle) -> float:
    data = handle.read(8)
    if len(data) != 8:
        raise IOError("Unexpected EOF while reading eval.dat header")
    return struct.unpack('<d', data)[0]


def _swap32(value: int) -> int:
    return struct.unpack('<I', struct.pack('>I', value))[0]


def _load_weights(eval_path: Path) -> tuple[list[list[array]]]:
    eval_path = eval_path.expanduser()
    if not eval_path.is_file():
        raise FileNotFoundError(f"Cannot find eval.dat at {eval_path}")

    weights = [
        [array('h', [0] * (EVAL_N_WEIGHT + 2)) for _ in range(2)]
        for _ in range(EVAL_N_PLY)
    ]

    with eval_path.open('rb') as handle:
        edax_header = _read_u32(handle)
        eval_header = _read_u32(handle)
        valid = (edax_header == _EDAX and eval_header == _EVAL) or (
            edax_header == _XADE and eval_header == _LAVE
        )
        if not valid:
            raise ValueError(f"{eval_path} is not a valid Edax evaluation file")

        version = (_read_u32(handle), _read_u32(handle), _read_u32(handle))
        build_date = _read_double(handle)
        need_swap = edax_header == _XADE
        if need_swap:
            version = tuple(_swap32(v) for v in version)

        packed = array('h')
        for ply in range(EVAL_N_PLY):
            packed = array('h')
            packed.frombytes(handle.read(2 * _PACKED_LENGTH))
            if len(packed) != _PACKED_LENGTH:
                raise ValueError("eval.dat is truncated")
            if need_swap:
                packed.byteswap()
            _unpack_weights(packed, weights[ply])

    return weights


def _unpack_weights(packed: array, dest: list[array]) -> None:
    offset = 0
    pos = 0
    w_player, w_opponent = dest
    for idx, (pack_player, pack_opponent) in enumerate(_PACKERS):
        size = EVAL_SIZE[idx]
        for k in range(size):
            w_player[pos] = packed[pack_player[k] + offset]
            w_opponent[pos] = packed[pack_opponent[k] + offset]
            pos += 1
        offset += EVAL_PACKED_SIZE[idx]

    w_player[pos] = packed[offset]
    w_opponent[pos] = packed[offset]
    w_player[pos + 1] = 0
    w_opponent[pos + 1] = 0


def _accumulate(weight_array: array, features: Sequence[int]) -> int:
    total = (
        weight_array[features[0]]
        + weight_array[features[1]]
        + weight_array[features[2]]
        + weight_array[features[3]]
    )
    offset = WEIGHT_OFFSET[1]
    total += (
        weight_array[offset + features[4]]
        + weight_array[offset + features[5]]
        + weight_array[offset + features[6]]
        + weight_array[offset + features[7]]
    )
    offset = WEIGHT_OFFSET[2]
    total += (
        weight_array[offset + features[8]]
        + weight_array[offset + features[9]]
        + weight_array[offset + features[10]]
        + weight_array[offset + features[11]]
    )
    offset = WEIGHT_OFFSET[3]
    total += (
        weight_array[offset + features[12]]
        + weight_array[offset + features[13]]
        + weight_array[offset + features[14]]
        + weight_array[offset + features[15]]
    )
    offset = WEIGHT_OFFSET[4]
    for idx in range(16, len(features)):
        total += weight_array[offset + features[idx]]
    return total


class EdaxEvaluator:
    def __init__(self, eval_file: str | Path | None = None) -> None:
        self.eval_file = Path(eval_file)
        self.weights = _load_weights(self.eval_file)

    def evaluate(self, player_bits: int, opponent_bits: int) -> int:
        player_bits &= _MASK_64
        opponent_bits &= _MASK_64
        if player_bits & opponent_bits:
            raise ValueError("Player and opponent bitboards overlap")

        features = _compute_features(player_bits, opponent_bits)
        ply = get_ply(player_bits, opponent_bits)
        raw = _accumulate(self.weights[ply][0], features)

        return scale_score(raw)

    def evaluate_opponent(self, player_bits: int, opponent_bits: int) -> int:
        """Evaluate the position from the opponent point of view without swapping bits."""

        player_bits &= _MASK_64
        opponent_bits &= _MASK_64
        if player_bits & opponent_bits:
            raise ValueError("Player and opponent bitboards overlap")

        features = _compute_features(player_bits, opponent_bits)
        ply = get_ply(player_bits, opponent_bits)
        raw = _accumulate(self.weights[ply][1], features)

        return scale_score(raw)


if __name__ == '__main__':
    evaluator = EdaxEvaluator(eval_file='eval.dat')
    for i in range(10):
        ts = time.time()
        score = evaluator.evaluate(8638174237531539200, 585197799323228280)
        te = time.time()
        print(f'{score}, {round(1000 * (te-ts), 3)} ms')
