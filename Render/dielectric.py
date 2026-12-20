"""Camera paths through analytic shells or voxel resin/air interfaces.

At the domain boundary, evaluate the outgoing branch against the light and
follow the remaining branch inside. At internal voxel faces either branch
may encounter more resin, so sample one in proportion to its Fresnel weight.
Coordinates in the medium are local; distances, directions and Snell's law
are in world space. Both path endpoints are in air, so the two radiance
eta-squared factors cancel (including paths with internal reflections).
"""

import drjit as dr
import mitsuba as mi
import numpy as np

from Render.volume_paths import _collision, _material_tables, _scatter, _waves
from Render.voxel_boundary import next_event


def validate_shell(packed, shape, air, kind):
    """Reject an enclosing glass box around an unrelated, mostly-air model."""
    if kind == 'voxel':
        return
    _, ny, nx = shape
    if kind == 'cylinder':
        if air is None:
            raise ValueError('A cylindrical dielectric requires an air material')
        y, x = np.ogrid[:ny, :nx]
        r = np.hypot((2*x + 1)/nx - 1, (2*y + 1)/ny - 1)
        # Allow the voxelled rim to differ by one pixel diagonal.
        tol = min(.25, 2 * np.hypot(1/nx, 1/ny))
        interior, exterior = r < 1 - tol, r > 1 + tol
        empty = np.empty((ny, nx), dtype=bool)
    elif air is None:
        return
    for layer in packed:
        if kind == 'box':
            if np.any((layer & 15) == air) or np.any((layer[:, :nx//2] >> 4) == air):
                raise ValueError('Dielectric box requires a solid volume without air voxels')
        else:
            empty[:, ::2] = (layer & 15) == air
            empty[:, 1::2] = (layer[:, :nx//2] >> 4) == air
            if np.any(empty & interior) or np.any(~empty & exterior):
                raise ValueError('Dielectric cylinder requires a solid, centered Z cylinder filling the grid')


def validate_camera(grid, layout, extent, kind):
    origin = mi.ScalarPoint3f(*(np.asarray(layout.camera_position) * extent))
    x, y, z = grid.to_world.inverse() @ origin
    in_xy = (x-.5)**2 + (y-.5)**2 <= .25 if kind == 'cylinder' else 0 <= x <= 1 and 0 <= y <= 1
    if in_xy and 0 <= z <= 1:
        raise ValueError('Camera must be outside the dielectric boundary')


def interface(d, normal, eta):
    """Unpolarized smooth interface; normal points into the incident medium."""
    cos_i = dr.clip(-dr.dot(d, normal), 0., 1.)
    fresnel, cos_t, _, ratio = mi.fresnel(cos_i, eta)
    return fresnel, mi.reflect(-d, normal), mi.refract(-d, normal, cos_t, ratio)


def _surface(p, v, transform, cylinder, entering):
    # Clip to the unit slab(s) and, for a cylinder, to the inscribed XY disk.
    parallel = v == 0
    inv = dr.rcp(dr.select(parallel, 1., v))
    a, b = -p * inv, (1 - p) * inv
    lo = dr.select(parallel, -dr.inf, dr.minimum(a, b))
    hi = dr.select(parallel, dr.inf, dr.maximum(a, b))
    valid = dr.all(~parallel | ((p >= 0) & (p <= 1)))
    if cylinder:
        x, y = p.x - .5, p.y - .5
        # Half-discriminant of |(x,y) + t*(vx,vy)|^2 = 1/4.
        vv = v.x*v.x + v.y*v.y
        disc = .25*vv - dr.square(x*v.y - y*v.x)
        axial = vv == 0
        valid &= dr.select(axial, x*x + y*y <= .25, disc >= 0)
        center = -(x*v.x + y*v.y)
        s = dr.safe_sqrt(disc)
        den = dr.select(axial, 1., vv)
        near = dr.maximum(lo.z, dr.select(axial, -dr.inf, (center-s)/den))
        far = dr.minimum(hi.z, dr.select(axial, dr.inf, (center+s)/den))
    else:
        near, far = dr.max(lo), dr.min(hi)
    valid &= (near < far) & (far > 0)
    if entering:
        valid &= near >= 0
    # The far root after reflection points across the solid, not back to the
    # current surface. No world-space epsilon or missed thin layers are needed.
    t = dr.select(valid, near if entering else far, 0.)
    q = dr.fma(v, t, p)
    sides = lo if entering else hi
    cap = t == sides.z
    if cylinder:
        n = mi.Normal3f(dr.select(cap, 0., q.x-.5), dr.select(cap, 0., q.y-.5),
                        dr.select(cap, q.z-.5, 0.))
    else:
        on_x = ~cap & (t == sides.x)
        n = mi.Normal3f(dr.select(on_x, q.x-.5, 0.), dr.select(~cap & ~on_x, q.y-.5, 0.),
                        dr.select(cap, q.z-.5, 0.))
    # Inverse transpose, not a vector transform: X, Y, Z have different scales.
    normal = dr.normalize(transform @ dr.select(valid, n, mi.Normal3f(0, 0, 1)))
    return t, normal, valid


def _emitter(layout, extent, d65):
    if layout.light == 'environment':
        return lambda p, d: d65 * layout.environment_d65_scale
    frame = mi.Transform4f(mi.ScalarTransform4f().look_at(
        origin=(np.asarray(layout.area_light_position) * extent).tolist(),
        target=(np.asarray(layout.area_light_target) * extent).tolist(),
        up=list(layout.area_light_up),
    ).inverse())
    x, y = np.asarray(layout.area_light_size) * (extent * .5)

    def rectangle(p, d):
        o, v = frame @ p, frame @ d
        t = -o.z / dr.select(v.z < 0, v.z, -1.)
        hit = ((v.z < 0) & (t > 0) & (dr.abs(o.x + t*v.x) <= float(x))
               & (dr.abs(o.y + t*v.y) <= float(y)))
        return dr.select(hit, d65 * layout.area_light_d65_scale, 0.)
    return rectangle


def trace_dielectric_band(args, grid, layer_scene, materials, band, layout, sensor, extent, d65, g):
    """Trace both types of lighting from the camera through the voxel domain."""
    width, height = args.width, args.height
    ior = args.boundary_ior
    cylinder = args.boundary_shape == 'cylinder'
    voxel = args.boundary_shape == 'voxel'
    sigma, albedos = _material_tables(layer_scene, materials, band)
    majorant = float(sigma.max())
    if voxel:
        # Missing air in the observed palette means a solid volume. Do not
        # mistake transparent resin (also potentially zero extinction) for air.
        air = next((m.index for m in materials if m.name.lower() == 'air'), 16)
        if not majorant:
            # A transparent scene still needs proposals to find interfaces.
            basis = np.asarray(grid.to_world.matrix)[:3, :3]
            majorant = float(np.max([grid.nx, grid.ny, grid.nz] / np.linalg.norm(basis, axis=0)))
    acceptance, albedo = mi.Float(sigma / (majorant or 1.)), mi.Float(albedos)
    transform = mi.Transform4f(grid.to_world)
    inverse = mi.Transform4f(grid.to_world.inverse())
    light = _emitter(layout, extent, d65)
    film = dr.zeros(mi.Float, width * height)

    def step(p, d, weight, value, depth, solid, seen, active, sampler):
        v = inverse @ d
        exit_t, normal, valid = _surface(p, v, transform, cylinder, False)
        active &= valid
        normal = -normal
        eta = 1. / ior
        if voxel:
            t, index, hit, changed, face, sampler = next_event(
                grid, air, p, v, transform, exit_t, solid, sampler, acceptance, majorant, active)
            scatter = dr.gather(mi.Float, albedo, index, hit)
            normal = dr.select(changed, face, normal)
            eta = dr.select(solid, eta, dr.select(changed, ior, 1.))
        elif majorant:
            t, index, hit, sampler = _collision(
                grid, p, v, exit_t, sampler, acceptance, majorant, active)
            scatter = dr.gather(mi.Float, albedo, index, hit)
        else:
            t, hit, scatter = exit_t, mi.Bool(False), mi.Float(0)
        p = mi.Point3f(dr.fma(v, t if voxel else dr.select(hit, t, exit_t), p))
        f, reflected, transmitted = interface(d, normal, eta)
        # At total internal reflection f=1; no contribution through this face.
        escaped = active & ~hit & (f < 1.)
        if voxel:
            # Crossing into air inside the grid is NOT an escape. A ray can
            # strike a different component or the other side of a cavity.
            escaped &= ~changed & seen
            transmit = changed & (sampler.next_1d(changed) >= f)
            solid ^= transmit
            seen |= changed
            reflected = dr.select(transmit, transmitted, reflected)
        value += dr.select(escaped, weight * (1. - f) * light(transform @ p, transmitted), 0.)
        weight *= dr.select(hit, scatter, dr.select(changed, 1., f) if voxel else f)
        depth += mi.UInt32(hit)
        # Same real scattering budget as the null tracer. Roulette also bounds
        # internal reflection chains, even in a lossless TIR orbit.
        q = dr.select((depth > 5) | ~hit, dr.minimum(weight, .99), 1.)
        active &= (weight > 0) & (depth < args.max_depth) & (sampler.next_1d(active) < q)
        weight = dr.select(active, weight / dr.maximum(q, 1e-20), 0.)
        d = dr.select(hit, _scatter(d, g, sampler.next_2d(active & hit)), reflected)
        return p, d, weight, value, depth, solid, seen, active, sampler

    for start, size, sampler in _waves(args, sensor):
        pixel = start + dr.arange(mi.UInt32, size) // args.spp
        xy = mi.Point2f(pixel % width, pixel // width)
        uv = (xy + sampler.next_2d()) / mi.Point2f(width, height)
        ray, response = sensor.sample_ray(0., 0., uv, mi.Point2f(0.5))
        o, v = inverse @ ray.o, inverse @ ray.d
        t, normal, hit = _surface(o, v, transform, cylinder, True)
        p = mi.Point3f(dr.fma(v, t, o))
        f, reflected, d = interface(ray.d, normal, ior)
        solid = mi.Bool(True)
        if voxel:
            # The bounding box is not an optical surface over empty cells.
            solid = grid.lookup_indices(*grid.local_voxel_coordinates(p), hit) != air
            f = dr.select(solid, f, 0.)
            d = dr.select(solid, d, ray.d)
        specular = dr.select(hit, f * light(transform @ p, reflected), 0.)
        _, _, _, total, _, _, _, _, _ = dr.while_loop(
            state=(p, d, 1. - f, specular, mi.UInt32(0), solid, mi.Bool(solid), hit & (f < 1.), sampler),
            cond=lambda p, d, weight, value, depth, solid, seen, active, sampler: active, body=step,
        )
        dr.scatter_add(film, response[0] * total / args.spp, pixel, hit)
        dr.eval(film)
    return np.asarray(film).reshape(height, width)
