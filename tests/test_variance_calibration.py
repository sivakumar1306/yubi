"""Print-pair calibration of the latent fair-value variance."""
import numpy as np
import pytest

from prism.calibration.variance import PairVarianceCalibrator


def _simulate_days(cal, rng, true_kappa, days=200, bonds=60, v_model=4e-4, noise="t3", step=5e-5):
    for d in range(days):
        b = np.repeat(np.arange(bonds), rng.integers(1, 4, bonds))  # 1-3 prints per bond-day
        fair_err = rng.normal(0, np.sqrt(true_kappa * v_model), bonds)[b]
        diff = rng.normal(0, np.sqrt(step), bonds)[b]
        sd_n = 0.03
        if noise == "t3":  # heavy-tailed, *not* what any model assumes
            n = sd_n * rng.standard_t(3, len(b)) / np.sqrt(3.0)
        else:
            n = rng.choice([-1.0, 1.0], len(b)) * sd_n  # two-point bid/ask bounce
        e = fair_err + diff + n
        var_noise = np.full(len(b), sd_n ** 2)
        sd = np.sqrt(v_model + step + var_noise)
        cal.update(d, b, e, np.full(len(b), v_model), var_noise, step, e / sd)


@pytest.mark.parametrize("true_kappa", [0.7, 1.0, 1.6, 2.5])
@pytest.mark.parametrize("noise", ["t3", "bounce"])
def test_recovers_true_variance_scale_whatever_the_noise(true_kappa, noise):
    rng = np.random.default_rng(int(true_kappa * 10) + len(noise))
    cal = PairVarianceCalibrator(halflife_days=1e9, prior_pairs=0.0)
    _simulate_days(cal, rng, true_kappa, noise=noise)
    assert cal.kappa == pytest.approx(true_kappa, rel=0.12)


def test_no_pairs_means_no_change_and_prior_shrinks():
    cal = PairVarianceCalibrator()
    assert cal.kappa == 1.0
    cal.update(0, np.arange(5), np.ones(5), np.full(5, 1e-4), np.full(5, 1e-4), 0.0, np.zeros(5))
    assert cal.kappa == 1.0  # singletons carry no cross-product
    rng = np.random.default_rng(0)
    weak = PairVarianceCalibrator(prior_pairs=150.0, halflife_days=1e9)
    _simulate_days(weak, rng, 2.5, days=3)
    strong = PairVarianceCalibrator(prior_pairs=0.0, halflife_days=1e9)
    _simulate_days(strong, np.random.default_rng(0), 2.5, days=3)
    assert 1.0 < weak.kappa < strong.kappa  # few pairs: pulled toward 1


def test_noisy_and_outlier_prints_are_excluded():
    cal = PairVarianceCalibrator(prior_pairs=0.0)
    b = np.array([0, 0, 1, 1])
    e = np.array([0.5, 0.5, 0.02, 0.02])
    z = np.array([10.0, 10.0, 0.5, 0.5])  # bond 0 = fat-finger pair, trimmed
    cal.update(0, b, e, np.full(4, 4e-4), np.full(4, 1e-4), 0.0, z)
    assert cal.kappa == pytest.approx(0.02 * 0.02 / 4e-4)
    cal2 = PairVarianceCalibrator(prior_pairs=0.0)
    cal2.update(0, b, e, np.full(4, 4e-4), np.array([1.0, 1.0, 1e-4, 1e-4]), 0.0, np.zeros(4))
    assert cal2.kappa == pytest.approx(1.0)  # bond 0 too noisy (Jensen bias), bond 1 alone


def test_kappa_is_bounded_and_forgets_old_regimes():
    rng = np.random.default_rng(3)
    cal = PairVarianceCalibrator(halflife_days=20, prior_pairs=0.0)
    _simulate_days(cal, rng, 1.0, days=150)
    k_before = cal.kappa
    _simulate_days(cal, rng, 3.0, days=150)  # regime change: model becomes 3x overconfident
    assert k_before == pytest.approx(1.0, rel=0.15) and cal.kappa == pytest.approx(3.0, rel=0.2)
    hi = PairVarianceCalibrator(prior_pairs=0.0, bounds=(0.5, 4.0))
    _simulate_days(hi, rng, 9.0, days=30)
    assert hi.kappa == 4.0
