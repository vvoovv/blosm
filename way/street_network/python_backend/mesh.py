"""Compact numerical mesh payloads and independent local geometry guards."""
from dataclasses import dataclass, field
import numpy as np


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def publication_coordinates(values, scale, *, physical=False):
    """Use the same float32 scene coordinates for writing and validation."""
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('Publication needs a finite positive scene scale')
    with np.errstate(over='ignore', invalid='ignore'):
        result = np.asarray(np.asarray(values, dtype=float) / scale, dtype=np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError('Coordinates exceed Blender float32 publication range')
    return result.astype(float) * scale if physical else result


@dataclass
class Mesh:
    xyz: np.ndarray
    quads: np.ndarray
    material: str = 'pavement'
    seams: dict = field(default_factory=dict)
    # Blender UVs belong to face corners: a shared geometric vertex may carry
    # different texture coordinates on either side of a deliberate UV seam.
    uv_layers: dict = field(default_factory=dict)

    def __post_init__(self):
        self.xyz = np.ascontiguousarray(self.xyz, dtype=np.float64)
        self.quads = np.ascontiguousarray(self.quads, dtype=np.int32)
        self._set_uv_layers(self.uv_layers)

    def _set_uv_layers(self, layers, owned=None):
        self.uv_layers = dict(layers)
        owned = {} if owned is None else owned
        for name, values in self.uv_layers.items():
            if (not isinstance(name, str) or not name or '\0' in name
                    or len(name.encode('utf-8')) > 63):
                raise ValueError('UV layer names must contain 1 to 63 UTF-8 bytes without nulls')
            if (name in owned and values is owned[name] and values.dtype == np.float64
                    and values.shape == (len(self.quads), 4, 2)
                    and values.flags.c_contiguous and not values.flags.writeable):
                continue
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (len(self.quads), 4, 2) or not np.isfinite(values).all():
                raise ValueError('UV coordinates must be finite face-corner arrays shaped (quads, 4, 2)')
            # Immutable backing bytes make reuse safe even if a caller tries
            # to re-enable writes on the returned array. External read-only
            # views are not trusted: their original owner may still mutate.
            values = np.frombuffer(values.tobytes(order='C'), dtype=np.float64).reshape(values.shape)
            self.uv_layers[name] = values
        self._owned_uv_layers = dict(self.uv_layers)

    def _with_buffers(self, xyz, layers):
        result = Mesh(xyz, self.quads, self.material, self.seams)
        result._set_uv_layers(layers, self._owned_uv_layers)
        return result

    def with_uv_layer(self, name, values):
        """Return a payload with one replaced/added map and all other maps intact."""
        layers = dict(self.uv_layers)
        layers[name] = values
        return self._with_buffers(self.xyz, layers)

    def with_positions(self, xyz):
        """Replace positions without changing topology, materials, seams or UVs.

        UVs describe the prepared surface and are intentionally unchanged by
        vertical terrain placement or scene-unit conversion. A provider that
        changes topology must explicitly supply coordinates for its new corners.
        """
        xyz = np.asarray(xyz)
        if xyz.shape != self.xyz.shape:
            raise ValueError('Replacing mesh positions must preserve the vertex count')
        return self._with_buffers(xyz, self.uv_layers)

    @property
    def nbytes(self):
        return self.xyz.nbytes + self.quads.nbytes + sum(values.nbytes for values in self.uv_layers.values())

    @property
    def bounds(self):
        return tuple(map(float, self.xyz[:, :2].min(axis=0))), tuple(map(float, self.xyz[:, :2].max(axis=0)))

    def validate(self):
        if (self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not len(self.xyz)
                or not np.all(np.isfinite(self.xyz)) or self.quads.ndim != 2 or self.quads.shape[1] != 4
                or not len(self.quads) or self.quads.min() < 0 or self.quads.max() >= len(self.xyz)):
            raise ValueError('Invalid numerical mesh buffers')
        # The dictionary is extensible for providers, so validate again before
        # publication even though constructor-owned arrays are immutable.
        for name, values in self.uv_layers.items():
            if (not isinstance(name, str) or not name or '\0' in name
                    or len(name.encode('utf-8')) > 63):
                raise ValueError('Invalid UV layer name')
            if np.shape(values) != (len(self.quads), 4, 2) or not np.isfinite(values).all():
                raise ValueError('Invalid face-corner UV coordinates')
        ids = self.quads.T
        x = self.xyz[:, 0][ids]
        y = self.xyz[:, 1][ids]
        following = [1, 2, 3, 0]
        u = x[following]-x
        v = y[following]-y
        jacobians = u*v[following]-v*u[following]
        if np.min(jacobians) <= 1e-10:
            raise ValueError('A generated quad is collapsed, inverted or concave')
        lengths = np.sqrt(u*u+v*v)
        ratio = lengths.max(0)/lengths.min(0)
        return dict(vertices=len(self.xyz), quads=len(self.quads),
                    minimum_corner=float(jacobians.min()), maximum_edge_ratio=float(ratio.max()))

    def validate_published(self, owner):
        """Retain the product identity when an actual stored face fails validation."""
        try:
            return self.validate()
        except ValueError as error:
            raise ValueError(f'{owner.text()}: {error}') from error

    def quad_slopes(self, exaggeration=1.):
        """Independent physical gradients on a 3x3 grid in each bilinear quad.

        These are measured mesh slopes, not a proof about unsampled analytical
        surfaces. Batches bound scratch memory for large imported networks.
        Inspection exaggeration is removed before solving each 2D tangent plane.
        No triangle mesh is produced or used for this diagnostic.
        """
        if exaggeration <= 0.:
            return np.zeros(len(self.quads))
        maxima = np.zeros(len(self.quads))
        # A bilinear patch has three distinct tangents per direction on
        # this grid. Broadcast their nine pairs in smaller scratch batches.
        batch = 1024
        for start in range(0, len(self.quads), batch):
            p = self.xyz[self.quads[start:start + batch]]
            p[:, :, 2] /= exaggeration
            a0, a1 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 3]
            b0, b1 = p[:, 3] - p[:, 0], p[:, 2] - p[:, 1]
            a = np.stack((a0, .5*a0 + .5*a1, a1))[None, :]
            b = np.stack((b0, .5*b0 + .5*b1, b1))[:, None]
            determinant = cross(a, b)
            if np.any(abs(determinant) <= 1e-12):
                raise ValueError('A quad tangent plane is singular during slope measurement')
            gx = (a[..., 2]*b[..., 1] - b[..., 2]*a[..., 1]) / determinant
            gy = (a[..., 0]*b[..., 2] - b[..., 0]*a[..., 2]) / determinant
            maxima[start:start + len(p)] = np.hypot(gx, gy).max(axis=(0, 1))
        return maxima

    def slope_statistics(self, exaggeration=1.):
        maxima = self.quad_slopes(exaggeration)
        return dict(maximum=float(maxima.max()), percentile_99=float(np.quantile(maxima, .99)), samples_per_quad=9)


class Assembler:
    """Weld only declared parametric keys, never coincident unrelated inputs."""
    def __init__(self):
        self.xyz = []
        self.quads = []
        self.lookup = {}

    def add(self, points, faces, keys=None):
        ids = []
        for i, point in enumerate(points):
            key = keys[i] if keys is not None else None
            at = self.lookup.get(key) if key is not None else None
            if at is None:
                at = len(self.xyz)
                self.xyz.append(point)
                if key is not None:
                    self.lookup[key] = at
            elif np.linalg.norm(np.asarray(self.xyz[at]) - point) > 1e-8:
                raise ValueError('Two patches disagree on an explicitly shared seam')
            ids.append(at)
        self.quads.extend(np.asarray(ids, dtype=np.int32)[faces])

    def mesh(self, material='pavement'):
        return Mesh(np.asarray(self.xyz), np.asarray(self.quads), material)
