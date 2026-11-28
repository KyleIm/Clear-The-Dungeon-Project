def phase(completed, span, budget=None, final_exploitation=0):
    block = completed // span
    if block == 0:
        return 'warmup'
    if budget is not None and completed >= budget - final_exploitation:
        return 'exploit'
    return 'explore' if block % 2 else 'exploit'
