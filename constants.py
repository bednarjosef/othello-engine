
INF = 10 ** 9

FULL = (1 << 64) - 1
NOT_A_FILE = 0xfefefefefefefefe  # mask to zero out A-file (col 0) after an eastward shift
NOT_H_FILE = 0x7f7f7f7f7f7f7f7f  # mask to zero out H-file (col 7) after a westward shift

# Directional shifts (mask-after-shift style)
def E(x):  return (x << 1) & NOT_A_FILE
def W(x):  return (x >> 1) & NOT_H_FILE
def N(x):  return (x << 8) & FULL
def S(x):  return (x >> 8) & FULL
def NE(x): return (x << 9) & NOT_A_FILE
def NW(x): return (x << 7) & NOT_H_FILE
def SE(x): return (x >> 7) & NOT_A_FILE
def SW(x): return (x >> 9) & NOT_H_FILE

DIRECTIONS = (E, W, N, S, NE, NW, SE, SW)

WEIGHTS = (
    (120, -20,  20,   5,   5,  20, -20, 120),
    (-20, -40,  -5,  -5,  -5,  -5, -40, -20),
    ( 20,  -5,  15,   3,   3,  15,  -5,  20),
    (  5,  -5,   3,   3,   3,   3,  -5,   5),
    (  5,  -5,   3,   3,   3,   3,  -5,   5),
    ( 20,  -5,  15,   3,   3,  15,  -5,  20),
    (-20, -40,  -5,  -5,  -5,  -5, -40, -20),
    (120, -20,  20,   5,   5,  20, -20, 120),
)
WEIGHTS_LIST = [WEIGHTS[r][c] for r in range(8) for c in range(8)]