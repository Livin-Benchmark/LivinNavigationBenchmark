"""Simulator-side local collision queries; scene geometry stays in the executor."""
import math
import time
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=8)
def _sample_cells(radius, cell, z0, z1):
    """Cache only configuration-dependent arithmetic, never scene query results."""
    half = math.ceil(radius / cell)
    cells = []
    for y in range(2 * half + 1):
        for x in range(2 * half + 1):
            xy = np.array([(x-half)*cell, (y-half)*cell])
            if np.linalg.norm(xy) + cell/math.sqrt(2) > radius:
                continue
            offset = np.array([*xy, (z0+z1)/2])
            offset.flags.writeable = False
            distance = float(np.linalg.norm(np.maximum(np.abs(xy)-cell/2, 0)))
            cells.append((y, x, offset, distance))
    return tuple(cells)


class LocalCollisionGeometry:
    def __init__(self, excluded_paths, query):
        self.excluded = tuple(str(p).rstrip('/') for p in excluded_paths)
        if not self.excluded:
            raise ValueError('Robot collision exclusion paths are required')
        self.query = query

    def is_robot(self, hit):
        return any(str(path)==root or str(path).startswith(root+'/')
                   for path in (hit.rigid_body, hit.collision) for root in self.excluded)

    @staticmethod
    def rotation(yaw):
        c,s=math.cos(yaw),math.sin(yaw)
        return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

    def sample(self, state, floor_z, settings):
        start=time.perf_counter()
        radius,cell=settings.map_radius_m,settings.cell_size_m
        half=math.ceil(radius/cell); size=2*half+1
        occupied=np.zeros((size,size),bool)
        rot=self.rotation(state['yaw']); base=np.array([*state['xyz'][:2],floor_z])
        z0,z1=settings.obstacle_min_height_m,settings.robot_height_m
        orientation=(0.,0.,math.sin(state['yaw']/2),math.cos(state['yaw']/2))
        queries=0
        nearest=None
        def report(hit):
            nonlocal nearest
            if self.is_robot(hit):return True
            occupied[y,x]=True
            if nearest is None or distance<nearest['cell_area_distance_m']:
                nearest=dict(cell_base_xy=offset[:2].tolist(),cell_area_distance_m=distance,
                             first_hit_in_cell=dict(rigid_body=str(hit.rigid_body),
                                                    collision=str(hit.collision)))
            return False
        extent=(cell/2,cell/2,(z1-z0)/2)
        for y,x,offset,distance in _sample_cells(radius,cell,z0,z1):
            center=base+rot@offset
            self.query.overlap_box(extent,tuple(center),orientation,report,False)
            queries+=1
        return dict(occupied=occupied,diagnostics=dict(scene_query_seconds=time.perf_counter()-start,
                    queries=queries,occupied_cells=int(occupied.sum()),source='physx_collision_shapes',
                    query_radius_m=radius,cell_size_m=cell,obstacle_height_band_m=[z0,z1],
                    sample_world_xy=base[:2].tolist(),sample_yaw_rad=float(state['yaw']),
                    start_cell_occupied=bool(occupied[half,half]),nearest_occupied_cell=nearest,
                    distance_semantics='occupied_cell_area_lower_bound_not_exact_surface_distance'))

    def raycast(self,state,floor_z,origin,direction,radius):
        origin=np.asarray(origin,dtype=float);direction=np.asarray(direction,dtype=float)
        if origin.shape!=(3,) or direction.shape!=(3,) or not np.isfinite(np.r_[origin,direction]).all() or np.linalg.norm(direction)<1e-9:
            raise ValueError('Invalid camera ray')
        direction/=np.linalg.norm(direction)
        # Clip at the exit of the horizontal local disk, not a global raycast.
        a=float(direction[:2]@direction[:2]);b=float(origin[:2]@direction[:2]);c=float(origin[:2]@origin[:2]-radius**2)
        if c>=0:return None
        distance=(-b+math.sqrt(b*b-a*c))/a if a>1e-10 else 2*radius
        distance=min(distance,2*radius)
        rot=self.rotation(state['yaw']);base=np.array([*state['xyz'][:2],floor_z]);hits=[]
        def report(hit):
            if not self.is_robot(hit):hits.append(float(hit.distance))
            return True
        self.query.raycast_all(tuple(base+rot@origin),tuple(rot@direction),distance,report)
        return (origin+direction*min(hits)).tolist() if hits else None
