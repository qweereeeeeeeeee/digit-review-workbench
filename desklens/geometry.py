"""Station-plane projection from normalized image reference points."""
import math
import numpy as np

from .config import PlaneCalibration


def _condition(points):
    center = points.mean(axis=0)
    distance = np.linalg.norm(points-center, axis=1).mean()
    if distance <= 0:
        raise ValueError('CALIBRATION_DEGENERATE')
    scale = math.sqrt(2) / distance
    transform = np.array([[scale, 0, -scale*center[0]],
                          [0, scale, -scale*center[1]],
                          [0, 0, 1]])
    return (points-center)*scale, transform


def _project(matrix, point):
    x, y, scale = matrix @ [*point, 1]
    if abs(scale) < 1e-12:
        raise ValueError('PROJECTION_AT_INFINITY')
    return float(x/scale), float(y/scale)


def solve(calibration: PlaneCalibration):
    """Fit a conditioned DLT homography and check in-sample reprojection error."""
    source, src_transform = _condition(np.array(calibration.image_points))
    target, dst_transform = _condition(np.array(calibration.plane_points))
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([[x, y, 1, 0, 0, 0, -u*x, -u*y, -u],
                     [0, 0, 0, x, y, 1, -v*x, -v*y, -v]])
    if np.linalg.matrix_rank(rows) < 8:
        raise ValueError('CALIBRATION_DEGENERATE')
    _, _, vectors = np.linalg.svd(rows, full_matrices=True)
    matrix = np.linalg.inv(dst_transform) @ vectors[-1].reshape(3, 3) @ src_transform
    projected = np.array([_project(matrix, point) for point in calibration.image_points])
    rms = float(np.sqrt(np.mean(np.sum((projected-calibration.plane_points)**2, axis=1))))
    if rms > calibration.max_reprojection_error:
        raise ValueError('CALIBRATION_REPROJECTION_ERROR')
    return matrix, rms


def locate(instances, calibration=None, observed_reference_points=None):
    """Map box bottom-center estimates into the configured station plane."""
    warnings = []
    if calibration is None:
        warnings.append('CALIBRATION_MISSING')
    matrix = None
    rms = None
    if calibration is not None:
        try:
            matrix, rms = solve(calibration)
            if observed_reference_points is None:
                warnings.append('CAMERA_DRIFT_UNCHECKED')
            else:
                observed = np.asarray(observed_reference_points,dtype=float)
                reference = np.asarray(calibration.image_points)
                if observed.shape != reference.shape or not np.isfinite(observed).all() or ((observed<0)|(observed>1)).any():
                    raise ValueError('INVALID_OBSERVED_REFERENCE_POINTS')
                displacement = np.linalg.norm(observed-reference,axis=1)
                if float(displacement.max()) > calibration.max_reference_drift:
                    raise ValueError('CAMERA_DRIFT_DETECTED')
        except ValueError as error:
            warnings.append(str(error))
            matrix, rms = None, None
    coordinates = {}
    for instance in instances:
        if instance.bbox is None:
            continue
        x1, _, x2, y2 = instance.bbox
        point = ((x1+x2)/2, y2)
        if matrix is None:
            coordinates[instance.id] = point
            continue
        try:
            x, y = _project(matrix, point)
            left, top, right, bottom = calibration.bounds
            if not (left <= x <= right and top <= y <= bottom):
                warnings.append('OUTSIDE_WORK_AREA')
                continue
            coordinates[instance.id] = (x, y)
        except ValueError as error:
            warnings.append(str(error))
    return {
        'mode': 'station_plane' if matrix is not None else 'normalized_image',
        'version': calibration.version if matrix is not None else None,
        'unit': calibration.unit if matrix is not None else 'relative_image',
        'bounds': calibration.bounds if matrix is not None else (0, 0, 1, 1),
        'reprojection_rms': rms,
        'observed_reference_points': observed_reference_points,
        'matrix': matrix.tolist() if matrix is not None else None,
        'reference_points': calibration.model_dump() if matrix is not None else None,
        'points': coordinates,
        'warnings': sorted(set(warnings)),
    }
