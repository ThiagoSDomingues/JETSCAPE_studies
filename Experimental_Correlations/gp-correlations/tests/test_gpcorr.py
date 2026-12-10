import warnings

import numpy as np
import pytest

import gpcorr

warnings.simplefilter("ignore")


def make_data(r, n=25, shape="full", seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 70, n)
    truth = 1000 * np.exp(-x / 25) + 50
    sigma = 0.06 * truth
    y = gpcorr.simulate(truth, sigma, r, shape=shape, u=x / 70, length=0.4, rng=rng)
    return x, y, sigma, truth


def test_recovers_independent_errors():
    est = [gpcorr.infer_r(*make_data(1.0, seed=s)[:3]).rhat for s in range(6)]
    assert 0.75 < np.median(est) < 1.25


def test_recovers_mostly_correlated_errors():
    est = [gpcorr.infer_r(*make_data(0.2, seed=s)[:3]).rhat for s in range(6)]
    assert np.median(est) < 0.45


def test_interval_contains_rhat_and_is_ordered():
    res = gpcorr.infer_r(*make_data(0.4)[:3])
    lo, hi = res.interval68
    lo95, hi95 = res.interval95
    assert lo95 <= lo <= res.rhat <= hi <= hi95
    assert res.profile_dlnL.max() == pytest.approx(0.0, abs=1e-9)


def test_sigma_known_branch():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 30)
    truth = np.sin(3 * x)
    sys = np.full(30, 0.05)
    stat = np.full(30, 0.01)
    y = truth + 0.05 * rng.standard_normal() + stat * rng.standard_normal(30)   # sys fully correlated
    res = gpcorr.infer_r(x, y, sys, sigma_known=stat)
    assert res.rhat < 0.3
    assert res.delta_lnL(0.0) >= 0


def test_transforms_and_kernels_run():
    x, y, s, _ = make_data(0.3)
    x = x + 1
    for k in ("rbf", "matern52", "matern32"):
        for t in ("identity", "sqrt", "log"):
            r = gpcorr.infer_r(x, y, s, kernel=k, x_transform=t)
            assert np.isfinite(r.rhat)
    r = gpcorr.infer_r(x, y, s, log_y=True)
    assert np.all(r.smooth() > 0)


def test_covariances_are_psd_and_have_right_diagonal():
    res = gpcorr.infer_r(*make_data(0.3)[:3])
    for name, C in gpcorr.covariance_variants(res).items():
        assert np.allclose(np.diag(C), res.sigma ** 2), name
        assert np.linalg.eigvalsh(C).min() > -1e-8 * np.abs(C).max(), name


def test_block_covariance():
    res1 = gpcorr.infer_r(*make_data(0.3, seed=1)[:3])
    res2 = gpcorr.infer_r(*make_data(0.3, seed=2)[:3])
    C = gpcorr.block_covariance([res1, res2], cross=[[1, 0.5], [0.5, 1]])
    n = res1.n
    assert C.shape == (2 * n, 2 * n)
    assert np.abs(C[:n, n:]).sum() > 0
    assert np.linalg.eigvalsh(C).min() > -1e-8 * np.abs(C).max()


def test_closure_and_calibration_small():
    res = gpcorr.infer_r(*make_data(0.3)[:3])
    est = gpcorr.closure_test(res, 0.3, n_rep=5)
    assert est.shape == (5,) and np.all(est > 0)
    cal = gpcorr.calibrate(res, r_true=(0.1, 0.5, 1.0), shapes=("full",), n_rep=5)
    assert cal.quantiles["full"].shape == (3, 3)
    assert "calibration" in cal.summary()


def test_input_validation():
    with pytest.raises(ValueError):
        gpcorr.infer_r([1, 2, 3], [1, 2, 3], [1, 1, 1])
    with pytest.raises(ValueError):
        gpcorr.infer_r(np.arange(5), np.arange(5), -np.ones(5))
    with pytest.raises(ValueError):
        gpcorr.infer_r(np.arange(5), np.arange(5), np.ones(5), x_transform="log")   # log(0)


def test_hepdata_reader(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("#: name: test\nX,X LOW,X HIGH,Y,stat +,stat -,sys +,sys -\n"
                 "1,0.5,1.5,10.12,0.1,-0.1,0.5,-0.3\n2,1.5,2.5,11.5,0.2,-0.2,0.4,-0.4\n")
    d = gpcorr.read_hepdata_csv(p)
    assert np.allclose(d["y"], [10.12, 11.5])
    assert np.allclose(d["sys"], [0.4, 0.4])
    assert np.allclose(d["stat"], [0.1, 0.2])
    assert np.allclose(d["rounding"], [0.01 / np.sqrt(12), 0.1 / np.sqrt(12)])
