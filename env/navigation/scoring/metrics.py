"""XY path lengths, spawn-adjusted references and normalized DTW."""
import math

RESAMPLE_SPACING_M = 0.10
NDTW_DISTANCE_SCALE_M = 1.5


def xy_path(points):
    result = []
    for point in points:
        if len(point) < 2 or not all(math.isfinite(float(v)) for v in point[:2]):
            raise ValueError('Routes require finite XY coordinates')
        result.append(tuple(float(v) for v in point[:2]))
    if not result:
        raise ValueError('Route is empty')
    return result


def path_length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def reference_from_spawn(reference, initial_xyz, baseline_xy):
    """Keep the authored route and prepend the validated local start connector.

    This is a reference-route convention, not a newly solved shortest path.
    """
    points = [list(point) for point in reference]
    xy_path(points)
    xy_path([initial_xyz, baseline_xy])
    if math.dist(points[0][:2], baseline_xy[:2]) > 1e-4:
        raise ValueError('Reference must begin at the authored task start for spawn randomization')
    if math.dist(points[0][:2], initial_xyz[:2]) > 1e-9:
        # Ground route height, not the robot pelvis height.
        points.insert(0, [*initial_xyz[:2], *points[0][2:]])
    return points


def resample(points, spacing=RESAMPLE_SPACING_M):
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('Resampling spacing must be positive')
    points = xy_path(points)
    result = [points[0]]
    traversed, next_distance = 0., spacing
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        if length == 0:
            continue
        while next_distance <= traversed+length:
            fraction = (next_distance-traversed)/length
            result.append(tuple(a[k]+fraction*(b[k]-a[k]) for k in range(2)))
            next_distance += spacing
        traversed += length
    if math.dist(result[-1], points[-1]) > 1e-9:
        result.append(points[-1])
    return result


def normalized_dtw(actual, reference, spacing=RESAMPLE_SPACING_M, distance_scale=NDTW_DISTANCE_SCALE_M):
    a, b = resample(actual, spacing), resample(reference, spacing)
    previous = [0.]+[math.inf]*len(b)
    for p in a:
        current = [math.inf]
        for j, q in enumerate(b, 1):
            current.append(math.dist(p, q)+min(previous[j], current[-1], previous[j-1]))
        previous = current
    return math.exp(-previous[-1]/(len(b)*distance_scale))
