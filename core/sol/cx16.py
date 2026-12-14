"""Token streams used by both trainer entry points."""
import numpy as np

def load_tok(name=None):
    raise ValueError("Supply the data54 path to the evaluation NPZ.")

def streams_of(tok, split):
    return [(np.concatenate([p, s]), len(p)) for p, s in zip(tok[split + '_prefix'], tok[split + '_scored'])]

def nchar_scored(tok, split):
    return sum(int(tok['toklen'][a[pl:]].sum()) for a, pl in streams_of(tok, split))
