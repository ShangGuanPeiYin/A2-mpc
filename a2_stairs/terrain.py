"""Terrain-provider boundary. All coordinates in the simulation world frame."""
from dataclasses import dataclass, replace

from .model import FOOT_RADIUS


@dataclass(frozen=True)
class Surface:
    id: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    z: float
    thickness: float


@dataclass(frozen=True)
class StairModel:
    surfaces: tuple
    steps: int
    landing_seen: bool = True
    run_m: float | None = None

    @classmethod
    def from_scene(cls, model, data, steps):
        surfaces = []
        names = ['ground', *(f'tread_{i:02d}' for i in range(1, steps+1)), 'top_landing']
        for i, name in enumerate(names):
            geom = model.geom(name)
            x, y, z = data.geom_xpos[geom.id]
            sx, sy, sz = geom.size
            # The under-stair floor is only a valid foothold in the approach.
            xmax = x + sx if i else data.geom_xpos[model.geom(names[1]).id, 0] - model.geom(names[1]).size[0]
            surfaces.append(Surface(i, x-sx, xmax, y-sy, y+sy, z+sz, 2*sz))
        return cls(tuple(surfaces), steps)

    def associate_contacts(self, centers, loaded, radius=.032):
        """Associate measured loaded feet to perceived top surfaces for the planner."""
        ids = []
        for center, has_load in zip(centers, loaded):
            x, y, z = center
            nearest = -1
            best = .015  # allow contact compliance / state estimation error
            if has_load:
                for surface in self.surfaces:
                    dz = abs(z - radius - surface.z)
                    if (dz < best and surface.xmin <= x <= surface.xmax
                            and surface.ymin <= y <= surface.ymax):
                        nearest, best = surface.id, dz
            ids.append(nearest)
        return ids


class TouchdownHeightFilter:
    """Refine a perceived tread from stable contact near a planned landing.

    The signal is measured foot centre and load, never a simulator surface ID.
    Outliers near edges, transient hits and implausible height jumps cannot
    rewrite the map. The landing itself still needs normal contact confirmation.
    """

    def __init__(self):
        self.candidate = None
        self.since = 0.
        self.initial_z = 0.
        self.corrected = set()

    def observe(self, time, stairs, leg, sid, target, center, load):
        surface = stairs.surfaces[sid]
        x, y, z = center
        measured = float(z - FOOT_RADIUS)
        margin = min(x - surface.xmin, surface.xmax - x, y - surface.ymin, surface.ymax - y)
        valid = (0 < sid <= stairs.steps and sid not in self.corrected and load >= 1.
                 and margin >= FOOT_RADIUS and abs(x-target[0]) < .025 and abs(y-target[1]) < .025
                 and .006 < abs(measured-surface.z) < .025)
        if not valid:
            self.candidate = None
            return stairs
        if self.candidate != (leg, sid) or abs(measured-self.initial_z) > .0015:
            self.candidate = (leg, sid)
            self.since, self.initial_z = time, measured
        if time-self.since < .012:
            return stairs
        surfaces = list(stairs.surfaces)
        surfaces[sid] = replace(surface, z=measured)
        self.corrected.add(sid)
        self.candidate = None
        return replace(stairs, surfaces=tuple(surfaces))
