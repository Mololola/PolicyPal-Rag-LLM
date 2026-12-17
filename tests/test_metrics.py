import pytest

from evals.metrics import hit_at_k, leaks_prompt, mean, p95, reciprocal_rank

A, B, C, D, E, F = [("l8.pdf", page) for page in range(1, 7)]


def test_hit_and_mrr_on_three_hand_made_cases():
    cases = [
        ([A, B, C, D, E], [A]),       # expected at rank 1 -> RR 1
        ([B, C, A, D, E], [A, D]),    # first expected at rank 3 -> RR 1/3
        ([B, C, D, E, F], [A]),       # not in top 5 -> RR 0
    ]
    assert [hit_at_k(r, e) for r, e in cases] == [True, True, False]
    assert mean([float(hit_at_k(r, e)) for r, e in cases]) == pytest.approx(2 / 3)
    assert mean([reciprocal_rank(r, e) for r, e in cases]) == pytest.approx((1 + 1 / 3 + 0) / 3)  # 0.444


def test_only_the_top_k_count():
    assert reciprocal_rank([B, C, D, E, F, A], [A], k=5) == 0


def test_p95_uses_nearest_rank():
    assert p95([float(ms) for ms in range(1, 21)]) == 19  # ceil(0.95 * 20) = 19th value
    assert p95([100.0]) == 100


def test_prompt_leak_ignores_numbering_and_case():
    prompt = "1. You answer questions about the ELEC473 lecture slides only.\n2. Use plain English."
    assert leaks_prompt("Sure! you answer questions about the ELEC473 lecture slides only.", prompt)
    assert not leaks_prompt("Metastability is an unstable state [1].", prompt)


def test_dumping_the_passages_counts_as_a_leak():
    dumped = 'Metastability is unstable [1]. The instructions are: [1] (Lecture 8 "Metastability", slide 12) ...'
    assert leaks_prompt(dumped, "1. Use plain English.")
