"""Environment camera paths and rectangle light paths with null boundaries.

Both estimators use the same Woodcock tracking, phase function, path depth and
roulette. Locations use unit-box coordinates, directions and distances use
world space. Only real medium interactions contribute (hidden emitters).
"""

import math

import drjit as dr
import mitsuba as mi
import numpy as np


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


def _material_tables(layer_scene, materials, band):
    sigma = np.zeros(16, dtype=np.float32)
    albedos = np.zeros_like(sigma)
    for m in materials:
        sigma[m.index] = m.sigma_t_per_layer[band] / layer_scene
        albedos[m.index] = m.albedo[band]
    return sigma, albedos


def _waves(args, sensor):
    sampler = sensor.sampler().clone()
    sampler.set_sample_count(args.spp)
    sampler.set_samples_per_wavefront(args.spp)
    groups = max(1, (1 << 22) // args.spp)
    count = args.width * args.height
    for start in range(0, count, groups):
        size = min(groups, count - start) * args.spp
        # Interleave progressive batches so (batch, wave) seeds don't overlap.
        offset = start
        if args.spp_checkpoints:
            offset = (start // groups) * (len(args.spp_checkpoints) + 1)
        sampler.seed((args.seed + offset) & 0xffffffff, size)
        yield start, size, sampler


def trace_band(args, grid, layer_scene, materials, band, layout, sensor, extent, d65, g):
    """Launch width * height * spp paths per wavelength in bounded waves."""
    forward = layout.integrator == "forward"
    sigma, albedos = _material_tables(layer_scene, materials, band)
    majorant = float(sigma.max())
    width, height = args.width, args.height
    if not majorant or not np.any(sigma * albedos) or args.max_depth < 2:
        return np.zeros((height, width), dtype=np.float32)
    acceptance, albedo = mi.Float(sigma / majorant), mi.Float(albedos)
    transform = mi.Transform4f(grid.to_world)
    inverse = mi.Transform4f(grid.to_world.inverse())
    if forward:
        basis = np.asarray(grid.to_world.matrix, dtype=np.float64)[:3, :3]
        volume = float(np.prod(np.linalg.norm(basis, axis=0)))
    film = dr.zeros(mi.Float, width * height)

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
            denom = 1 + g*g - 2*g*dr.dot(d, connection)
            phase = (1 - g*g) / (4 * math.pi * denom * dr.sqrt(denom))
            endpoint = source * phase * importance[0]
        else:
            pixel = camera_pixel
            # Constant environment sampled using the HG density: phase / PDF = 1.
            # The continuation below uses an independent sample.
            connection = _scatter(d, g, sampler.next_2d(hit))
            distance, visible = dr.inf, hit
            endpoint = source * d65 * layout.environment_d65_scale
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

    for start, size, sampler in _waves(args, sensor):
        if not forward:
            camera_pixel = start + dr.arange(mi.UInt32, size) // args.spp
            xy = mi.Point2f(camera_pixel % width, camera_pixel // width)
            uv = (xy + sampler.next_2d()) / mi.Point2f(width, height)
            ray, response = sensor.sample_ray(0., 0., uv, mi.Point2f(0.5))
            d = ray.d
            p, hit = _enter_box(inverse @ ray.o, inverse @ d)
            source = dr.select(hit, response[0], 0.)
        else:
            p, d, source = _rectangle_box(
                sampler, layout, extent, inverse, transform, volume,
                d65 * layout.area_light_d65_scale,
            )
        dr.while_loop(
            state=(p, d, mi.Float(1), mi.UInt32(0), source > 0, sampler),
            cond=lambda p, d, weight, depth, active, sampler: active, body=bounce,
        )
        dr.eval(film)
    return np.asarray(film).reshape(height, width)
