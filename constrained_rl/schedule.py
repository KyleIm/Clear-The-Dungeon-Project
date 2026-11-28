def phase(completed, span):
    block = completed // span
    return 'warmup' if block == 0 else 'explore' if block % 2 else 'exploit'
