import struct
import numpy as np
from array import array
from original_edax_code import EdaxEvaluator, _PACKERS, EVAL_SIZE, EVAL_PACKED_SIZE, EVAL_N_WEIGHT

# Calculate total packed size once
TOTAL_PACKED_LEN = sum(EVAL_PACKED_SIZE)

def pack_weights_array(unpacked_weights):
    """
    Reverses the Edax _unpack_weights logic.
    Takes a full Player Weight array (226k) and compresses it to Packed (114k).
    """
    packed = [0] * TOTAL_PACKED_LEN
    offset = 0
    pos = 0
    
    # Iterate through the 13 patterns
    for idx, (pack_map, _) in enumerate(_PACKERS):
        size = EVAL_SIZE[idx]
        # The pack_map tells us: "The weight at 'pos' belongs to packed_index 'k'"
        for k in range(size):
            packed_idx = pack_map[k] + offset
            packed[packed_idx] = unpacked_weights[pos]
            pos += 1
        offset += EVAL_PACKED_SIZE[idx]
        
    # Handle the final bias weight (usually stored at the very end)
    packed[offset] = unpacked_weights[pos]
    
    return array('h', packed)

def create_packed_competition_file():
    print("Loading original Edax weights...")
    original = EdaxEvaluator(eval_file='eval.dat')
    
    # 6 Stages (Groups of 10 Plies) - Safe accuracy, tiny size
    buckets = [
        (0, 10), (11, 20),  # Opening
        (21, 30), (31, 40), # Midgame
        (41, 50), (51, 60)  # Endgame
    ]
    
    print(f"Compressing into {len(buckets)} Packed Stages...")
    
    with open('weights_packed_6.bin', 'wb') as f:
        # Header: Number of stages
        f.write(struct.pack('<I', len(buckets)))
        
        for start, end in buckets:
            print(f"  Averaging & Packing Plies {start}-{end}...")
            
            # 1. Average the Weights (Player 0 Only)
            accumulated = np.zeros(EVAL_N_WEIGHT + 2, dtype=np.float64) # +2 for bias/padding
            count = 0
            for ply in range(start, end + 1):
                w = np.frombuffer(original.weights[ply][0], dtype=np.int16)
                # Ensure shape match (handle potential padding differences)
                if len(w) > len(accumulated): w = w[:len(accumulated)]
                else: accumulated[:len(w)] += w
                accumulated += w
                count += 1
            
            avg_unpacked = np.round(accumulated / count).astype(np.int16)
            
            # 2. Pack them (Compress 4x)
            packed_array = pack_weights_array(avg_unpacked)
            
            # 3. Write to file
            packed_array.tofile(f)
            
    print("Done! Created 'weights_packed_6.bin' (~1.3 MB)")

if __name__ == '__main__':
    create_packed_competition_file()
    