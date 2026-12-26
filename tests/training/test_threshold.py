import pytest

from churn.training.threshold import choose_threshold, evaluate_threshold

CHURNED = [1, 1, 0, 0, 0]
PROBABILITIES = [0.9, 0.3, 0.4, 0.2, 0.1]


def test_counts_and_cost() -> None:
    result = evaluate_threshold(CHURNED, PROBABILITIES, 0.35, missed_cost=5, wasted_cost=1)

    assert (result.caught, result.missed, result.wasted) == (1, 1, 1)
    assert result.cost == 6
    assert result.recall == 0.5
    assert result.precision == 0.5


def test_customer_exactly_on_the_threshold_is_flagged() -> None:
    assert evaluate_threshold([1], [0.5], 0.5).caught == 1


def test_precision_is_zero_when_nobody_is_flagged() -> None:
    assert evaluate_threshold(CHURNED, PROBABILITIES, 0.99).precision == 0


@pytest.mark.parametrize(
    ("missed_cost", "wasted_cost", "caught"),
    [
        pytest.param(5, 1, 2, id="missing-churners-is-expensive"),
        pytest.param(1, 5, 1, id="discounts-are-expensive"),
    ],
)
def test_threshold_follows_the_costs(missed_cost: float, wasted_cost: float, caught: int) -> None:
    result = choose_threshold(CHURNED, PROBABILITIES, missed_cost, wasted_cost)

    assert result.caught == caught
