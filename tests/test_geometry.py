import pytest
from desklens.config import PlaneCalibration
from desklens.geometry import locate
from desklens.schema import Instance


def test_station_plane_and_degenerate_fallback():
    cfg = PlaneCalibration(version='v1', unit='cm', bounds=(0, 0, 100, 50),
        max_reprojection_error=.1, image_points=[(0,0),(1,0),(1,1),(0,1)],
        plane_points=[(0,0),(100,0),(100,50),(0,50)])
    instance = Instance(id='cup', label='cup', bbox=(.2,.2,.4,.5))
    result = locate([instance], cfg)
    assert result['points']['cup'] == pytest.approx((30,25))
    assert result['unit'] == 'cm'
    invalid = cfg.model_copy(update={'image_points':[(0,0),(.1,0),(.2,0),(.3,0)]})
    assert locate([instance], invalid)['mode'] == 'normalized_image'
    assert 'CALIBRATION_DEGENERATE' in locate([instance], invalid)['warnings']


def test_measured_reference_drift_disables_station_projection():
    cfg = PlaneCalibration(version='v1', bounds=(0,0,1,1), max_reprojection_error=.01,
        image_points=[(0,0),(1,0),(1,1),(0,1)],
        plane_points=[(0,0),(1,0),(1,1),(0,1)])
    result = locate([],cfg,[(.1,0),(1,0),(1,1),(0,1)])
    assert result['mode']=='normalized_image'
    assert result['warnings']==['CAMERA_DRIFT_DETECTED']
