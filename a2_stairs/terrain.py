"""Terrain-provider boundary. All coordinates in the simulation world frame."""
from dataclasses import dataclass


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
