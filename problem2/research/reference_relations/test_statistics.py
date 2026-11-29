import numpy as np
from .statistics import increments,block_indices,bootstrap,aligned_points


def test_irregular_timestamp_linear_integral_increments():
    t=np.array([0,.4,1.7,3.1,7.6,10.,15.8,20.3,25.])
    centers,dx,dy=increments(t,3*t+2,7*t-4,10)
    np.testing.assert_allclose(centers,[5,15])
    np.testing.assert_allclose(dx,[30,30]);np.testing.assert_allclose(dy,[70,70])


def test_circular_blocks_preserve_within_block_order():
    ix=block_indices(20,5,100,np.random.default_rng(1)).reshape(100,4,5)
    np.testing.assert_array_equal(np.diff(ix,axis=-1)%20,np.ones((100,4,4),int))


def test_paired_bootstrap_preserves_exact_negative_relation():
    t=np.arange(400)*.5;x=.02*t+np.sin(t/3);y=5-2*x
    cfg=dict(bootstrap_replicates=100,minimum_record_blocks=8)
    result,meta=bootstrap(t,x,y,10,cfg,np.random.default_rng(2))
    assert meta['ci_status']=='conditional_CI'
    for r in result.values():
        np.testing.assert_allclose([r['pearson'],r['pearson_low'],r['pearson_high']],[-1,-1,-1],atol=1e-10)


def test_long_blocks_do_not_produce_unsupported_intervals():
    t=np.arange(40)*.5;x=np.sin(t)
    result,meta=bootstrap(t,x,x,10,dict(bootstrap_replicates=100,minimum_record_blocks=8),np.random.default_rng(0))
    assert meta['ci_status']=='insufficient_time_blocks'
    assert result['level']['pearson_low'] is None


def test_alignment_does_not_interpolate_invalid_lags():
    d={'time':np.arange(10)*.5,'delay_co_center_index':np.array([1,3,5]),'delay_co_valid_mask':np.array([True,False,True]),'delay_co_observed':np.array([1.,np.nan,1.])}
    c,delay,target=aligned_points(d,'co')
    np.testing.assert_array_equal(c,[1,5]);np.testing.assert_allclose(target,[1.5,3.5])
    assert 3 not in c
