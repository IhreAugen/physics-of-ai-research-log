"""Deterministic numerical replay of the one-head additive threshold fixture, not an LLM test."""
from math import exp, isclose

def evaluate(n, gap=3.0, write=2.0, prior=1.2):
    """Return positive-logit margin of the context answer and target mass."""
    attention = exp(gap) / (exp(gap) + n)
    return -prior + attention * write, attention

def main():
    margin8, a8 = evaluate(8)
    margin16, a16 = evaluate(16)
    cutoff = exp(3) * (2 / 1.2 - 1)
    assert a8 > a16 > 0.5
    assert margin8 > 0 > margin16
    assert isclose(margin8, 0.23031176353298566)
    assert isclose(margin16, -0.08678187241929591)
    for n in range(301):
        assert (evaluate(n)[0] > 0) == (n < cutoff)
        assert evaluate(n, write=1.1)[0] < 0
    for n in (8, 16):
        margin, attention = evaluate(n)
        print(f"N={n}: attention={attention:.9f}, margin={margin:+.9f}")
    print(f"Strict context override for N < {cutoff:.9f}; checks passed.")

if __name__ == "__main__":
    main()
