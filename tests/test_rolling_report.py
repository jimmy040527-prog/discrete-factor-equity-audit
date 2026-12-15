import numpy as np
from scripts.report_rolling_audit import stratified_block_interval


def test_constant_paired_daily_advantage_has_known_annualized_interval():
    result=stratified_block_interval({2021:np.full(40,.001),2022:np.full(60,.001)},block=20,draws=50)
    assert abs(result['annualized_mean_daily_difference']-.252)<1e-12
    np.testing.assert_allclose(result['percentile95'],[.252,.252],atol=1e-12)


def test_opposing_equal_year_strata_do_not_create_false_advantage():
    result=stratified_block_interval({2021:np.full(40,.001),2022:np.full(40,-.001)},block=20,draws=50)
    assert abs(result['annualized_mean_daily_difference'])<1e-12
    np.testing.assert_allclose(result['percentile95'],[0.,0.],atol=1e-12)
