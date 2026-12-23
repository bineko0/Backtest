"""Case 2: rolling optimization (walk-forward)

    chunks = make_chunks(prices.index, 10000)     # [(first time, last time), ...] count backward
    rounds = make_rounds(len(chunks))             # [{"round": 1, "is": 1, "oos": 2, "live": 3}, ...]
"""


def make_chunks(index, size):
    n = len(index) // size              # number of full chunks         23 // 5 = 4
    first = len(index) - n * size       # index of first used bar       23 - 20 = 3
    return [(index[first + k*size], index[first + (k+1)*size -1]) for k in range(n)]        # [(3,7),(8,12),(13,17)(18,22)]


def make_rounds(n_chunks):                  
    return [{"round": k, "is": k, "oos": k+1, "live": k+2} for k in range(1, n_chunks-1)]   # for n_chunks = 5 => 3 rounds
