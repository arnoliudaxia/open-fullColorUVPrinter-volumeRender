"""Reciprocal camera and light paths in a packed volume with null boundaries.

Both estimators use the same Woodcock tracking, phase function, path depth and
roulette. Locations use unit-box coordinates, directions and distances use
world space. Only real medium interactions contribute (hidden emitters).
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np


def emission_strategy(layout, requested: str | None) -> str:
    """Only forward rectangle lights have a selectable emission distribution."""
    if layout.area_light_position is None:
        return "environment"
    return requested or "box"


def _environment(sampler, axes, lengths, radiance):
    # Uniform area on the six faces, cosine-weighted incident hemisphere.
    # This samples exactly the constant environment flux entering the box.
    x, y, z = map(float, lengths)
    half_area = x * y + y * z + z * x
    face = sampler.next_1d() * half_area
    on_x, on_z = face < y * z, face >= y * z + x * z
    side = mi.Float(sampler.next_1d() < 0.5)
    u, v = sampler.next_2d()
    p = mi.Point3f(dr.select(on_x, side, u),
                   dr.select(on_x, u, dr.select(on_z, v, side)),
                   dr.select(on_z, side, v))
    n = dr.select(on_x, axes[0], dr.select(on_z, axes[2], axes[1])) * (1 - 2 * side)
    d = mi.Frame3f(n).to_world(mi.warp.square_to_cosine_hemisphere(sampler.next_2d()))
    return p, d, mi.Float(2 * math.pi * half_area * radiance)


def _rectangle_point(sampler, layout, extent):
    frame = mi.Transform4f(mi.ScalarTransform4f().look_at(
        origin=(np.asarray(layout.area_light_position) * extent).tolist(),
        target=(np.asarray(layout.area_light_target) * extent).tolist(),
        up=list(layout.area_light_up),
    ))
    w, h = np.asarray(layout.area_light_size) * extent
    u, v = sampler.next_2d() - 0.5
    return frame @ mi.Point3f(u * float(w), v * float(h), 0), frame, float(w * h)


def _enter_box(origin, direction):
    # Slab intersection in unit-box coordinates, including parallel rays.
    a, b = -origin / direction, (1 - origin) / direction
    parallel = direction == 0
    near = dr.maximum(0, dr.max(dr.select(parallel, -dr.inf, dr.minimum(a, b))))
    far = dr.min(dr.select(parallel, dr.inf, dr.maximum(a, b)))
    inside = dr.all(~parallel | ((origin >= 0) & (origin <= 1)))
    return dr.fma(direction, near, origin), inside & (near < far)


def _rectangle(sampler, layout, extent, inverse, radiance):
    # Missed particles have zero contribution but count in the normalization.
    origin, frame, area = _rectangle_point(sampler, layout, extent)
    d = frame @ mi.warp.square_to_cosine_hemisphere(sampler.next_2d())
    p, hit = _enter_box(inverse @ origin, inverse @ d)
    return p, d, dr.select(hit, math.pi * area * radiance, 0.)


def _rectangle_box(sampler, layout, extent, inverse, transform, volume, radiance):
    """Importance sample just the directions subtended by the oriented box."""
    origin, frame, area = _rectangle_point(sampler, layout, extent)
    local = inverse @ origin

    # An external point sees at most one face per axis. For a visible face
    # with area A and perpendicular distance h, A*h = volume * unit_box_gap.
    # Pick faces proportional to A*h, then sample uniformly within a face.
    gap = dr.maximum(dr.maximum(-local, local - 1), 0.)
    total = dr.sum(gap)
    face = sampler.next_1d() * total
    on_x = face < gap.x
    on_z = face >= gap.x + gap.y
    uv = sampler.next_2d()
    target = mi.Point3f(
        dr.select(on_x, mi.Float(local.x > 1), uv.x),
        dr.select(on_x, uv.x, dr.select(on_z, uv.y, mi.Float(local.y > 1))),
        dr.select(on_z, mi.Float(local.z > 1), uv.y),
    )
    delta = mi.Vector3f(transform @ target - origin)
    outside = total > 0
    r = dr.select(outside, dr.norm(delta), 1.)
    d = delta / r
    cosine = dr.maximum(0., dr.dot(d, frame @ mi.Vector3f(0, 0, 1)))

    # dOmega = h/r^3 dA. Dividing the area PDF h/sum(A*h) by that
    # Jacobian gives p_omega = r^3 / sum(A*h). The lamp PDF is 1/area.
    flux = radiance * area * cosine * (volume * total) / (r * r * r)

    # A lamp point inside or on the box has no external entry face.
    # Its conditional distribution falls back to cosine emission.
    fallback = frame @ mi.warp.square_to_cosine_hemisphere(uv)
    return (dr.select(outside, target, local), dr.select(outside, d, fallback),
            dr.select(outside, flux, math.pi * radiance * area))


def _phase(d, outgoing, g):
    denom = 1 + g*g - 2*g*dr.dot(d, outgoing)
    return (1 - g*g) / (4 * math.pi * denom * dr.sqrt(denom))


def _collision(grid, p, direction, limit, sampler, acceptance, majorant, active):
    """Woodcock tracking: first real extinction before box exit or `limit`."""
    distances = (dr.select(direction > 0, 1., 0.) - p) / direction
    exit_t = dr.min(dr.select(direction == 0, dr.inf, distances))
    end = dr.minimum(exit_t, limit)

    def step(t, index, running, sampler):
        t -= dr.log(1 - sampler.next_1d(running)) / majorant
        inside = running & (t < end)
        local = dr.fma(direction, t, p)
        index = grid.lookup_indices(*grid.local_voxel_coordinates(local), inside)
        probability = dr.gather(mi.Float, acceptance, index, inside)
        return t, index, inside & (sampler.next_1d(inside) >= probability), sampler

    t, index, _, sampler = dr.while_loop(
        state=(mi.Float(0), mi.UInt32(0), active, sampler),
        cond=lambda t, index, running, sampler: running, body=step,
    )
    return t, index, active & (t < end), sampler


def _scatter(d, g, sample):
    # Inverse CDF of Henyey-Greenstein, with d pointing along propagation.
    u, v = sample
    if g == 0:
        cosine = 2 * u - 1
    else:
        cosine = (1 + g*g - dr.square((1 - g*g) / (1 - g + 2*g*u))) / (2*g)
    sine = dr.safe_sqrt(1 - dr.square(cosine))
    s, c = dr.sincos(2 * math.pi * v)
    return mi.Frame3f(d).to_world(mi.Vector3f(sine * c, sine * s, cosine))


def trace_band(args, grid, layer_scene, materials, band, layout, sensor, extent, d65, g):
    """Launch width * height * spp paths per wavelength in bounded waves."""
    forward = args.integrator == "forward"
    emission = emission_strategy(layout, args.emission_sampling) if forward else None
    sigma = np.zeros(16, dtype=np.float32)
    albedos = np.zeros_like(sigma)
    for m in materials:
        sigma[m.index] = m.sigma_t_per_layer[band] / layer_scene
        albedos[m.index] = m.albedo[band]
    majorant = float(sigma.max())
    width, height = args.width, args.height
    if not majorant or not np.any(sigma * albedos) or args.max_depth < 2:
        return np.zeros((height, width), dtype=np.float32)
    acceptance, albedo = mi.Float(sigma / majorant), mi.Float(albedos)
    transform = mi.Transform4f(grid.to_world)
    inverse = mi.Transform4f(grid.to_world.inverse())
    basis = np.asarray(grid.to_world.matrix, dtype=np.float64)[:3, :3]
    lengths = np.linalg.norm(basis, axis=0)
    axes = [mi.Vector3f(a.tolist()) for a in (basis / lengths).T]
    film = dr.zeros(mi.Float, width * height)
    sampler = sensor.sampler().clone()
    sampler.set_sample_count(args.spp)
    sampler.set_samples_per_wavefront(args.spp)

    def bounce(p, d, weight, depth, active, sampler):
        local_d = inverse @ d
        t, index, hit, sampler = _collision(
            grid, p, local_d, dr.inf, sampler, acceptance, majorant, active)
        p = dr.fma(local_d, t, p)
        weight *= dr.gather(mi.Float, albedo, index, hit)
        hit &= weight > 0
        if forward:
            it = dr.zeros(mi.Interaction3f)
            it.p = transform @ p
            ds, importance = sensor.sample_direction(it, mi.Point2f(0.5), hit)
            visible = hit & (ds.pdf > 0) & dr.all((ds.uv >= 0) & (ds.uv < mi.Point2f(width, height)))
            pixel = mi.UInt32(ds.uv.y) * width + mi.UInt32(ds.uv.x)
            connection, distance = ds.d, ds.dist
            # Sensor importance is normalized over the entire film.
            endpoint = source * _phase(d, connection, g) * importance[0]
        else:
            pixel = camera_pixel
            if layout.area_light_position is None:
                # Sample the constant environment using the HG density. The
                # phase cancels its PDF; sample the continuation independently.
                connection = _scatter(d, g, sampler.next_2d(hit))
                distance, visible = dr.inf, hit
                endpoint = source * d65 * layout.environment_d65_scale
            else:
                point, frame, area = _rectangle_point(sampler, layout, extent)
                # Dr.Jit can preserve Point3f on subtraction. A connection
                # must not pick up the box translation in inverse @ connection.
                delta = mi.Vector3f(point - (transform @ p))
                distance = dr.norm(delta)
                connection = delta / distance
                cosine = -dr.dot(connection, frame @ mi.Vector3f(0, 0, 1))
                visible = hit & (cosine > 0)
                endpoint = (source * d65 * layout.area_light_d65_scale * area
                            * cosine * _phase(d, connection, g) / dr.square(distance))
        # An independent delta track gives Bernoulli transmittance to the
        # other endpoint. Do not add escaped continuation rays a second time.
        _, _, blocked, sampler = _collision(
            grid, p, inverse @ connection, distance, sampler, acceptance, majorant, visible)
        dr.scatter_add(film, weight * endpoint / args.spp, pixel, visible & ~blocked)
        depth += 1
        q = dr.select(depth > 5, dr.minimum(weight, 0.99), 1.)
        active = hit & (depth < args.max_depth - 1) & (sampler.next_1d(hit) < q)
        d = _scatter(d, g, sampler.next_2d(active))
        return p, d, dr.select(active, weight / q, 0.), depth, active, sampler

    groups = max(1, (1 << 22) // args.spp)
    for start in range(0, width * height, groups):
        size = min(groups, width * height - start) * args.spp
        # Seed by the first pixel so a large path count cannot wrap the offset.
        sampler.seed((args.seed + start) & 0xffffffff, size)
        if not forward:
            camera_pixel = start + dr.arange(mi.UInt32, size) // args.spp
            xy = mi.Point2f(camera_pixel % width, camera_pixel // width)
            uv = (xy + sampler.next_2d()) / mi.Point2f(width, height)
            ray, response = sensor.sample_ray(0., 0., uv, mi.Point2f(0.5))
            d = ray.d
            p, hit = _enter_box(inverse @ ray.o, inverse @ d)
            source = dr.select(hit, response[0], 0.)
        elif emission == "environment":
            p, d, source = _environment(sampler, axes, lengths, d65 * layout.environment_d65_scale)
        elif emission == "box":
            p, d, source = _rectangle_box(
                sampler, layout, extent, inverse, transform, float(np.prod(lengths)),
                d65 * layout.area_light_d65_scale,
            )
        else:
            p, d, source = _rectangle(sampler, layout, extent, inverse, d65 * layout.area_light_d65_scale)
        dr.while_loop(
            state=(p, d, mi.Float(1), mi.UInt32(0), source > 0, sampler),
            cond=lambda p, d, weight, depth, active, sampler: active, body=bounce,
        )
        dr.eval(film)
    return np.asarray(film).reshape(height, width)
