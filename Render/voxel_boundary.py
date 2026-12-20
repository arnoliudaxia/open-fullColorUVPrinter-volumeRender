"""Approximate resin/air boundaries using Woodcock proposal endpoints.

The common case needs only the normal material lookup, not a traversal of all
crossed voxels. Only refine a segment when its endpoints disagree on air.
A whole intermediate layer may be missed when the endpoints agree.
"""

import drjit as dr
import mitsuba as mi


def _track(grid, air, p, v, limit, solid, sampler, acceptance, majorant, active):
    """Stop at a medium change, a real collision, or the last cell at box exit."""
    def advance(prev, t, index, running, sampler):
        end = dr.minimum(t - dr.log(1 - sampler.next_1d(running)) / majorant, limit)
        q = dr.fma(v, end, p)
        # local_voxel_coordinates clamps the exit point to the last cell.
        index = grid.lookup_indices(*grid.local_voxel_coordinates(q), running)
        same = (index != air) == solid
        accept = dr.gather(mi.Float, acceptance, index, running)
        null = sampler.next_1d(running) >= accept
        return t, end, index, running & (end < limit) & same & (~solid | null), sampler

    prev, end, index, _, sampler = dr.while_loop(
        state=(mi.Float(0), mi.Float(0), mi.UInt32(0), active, sampler),
        cond=lambda prev, t, index, running, sampler: running, body=advance,
    )
    changed = active & ((index != air) != solid)
    return prev, end, index, changed, sampler


def _face(grid, air, p, v, transform, left, right, solid, changed):
    """Locate an actual crossed face, not necessarily the first if there are several.

    A proposal can skip many cells. The entry face of the *sampled* voxel
    need not separate air from resin. Bisect only opposite-state brackets
    until the cells share a face or the two distances are float neighbours.
    """
    def cell(t):
        return mi.Vector3i(*grid.local_voxel_coordinates(dr.fma(v, t, p)))

    def refine(lo, hi, a, b, running):
        mid = (lo + hi) * .5
        c = cell(mid)
        material = grid.lookup_indices(mi.UInt32(c.x), mi.UInt32(c.y), mi.UInt32(c.z), running)
        same = (material != air) == solid
        running &= (mid > lo) & (mid < hi)
        return (dr.select(same, mid, lo), dr.select(same, hi, mid),
                dr.select(same, c, a), dr.select(same, b, c), running)

    lo, hi, _, dest, _ = dr.while_loop(
        state=(left, right, cell(left), cell(right), changed),
        cond=lambda lo, hi, a, b, running: running & (dr.sum(dr.abs(a-b)) > 1),
        body=refine,
    )
    # Last slab entered determines the face; break edge/corner ties Z, X, Y.
    size = mi.Vector3f(grid.nx, grid.ny, grid.nz)
    plane = (mi.Vector3f(dest) + mi.Vector3f(v < 0)) / size
    times = dr.select(v == 0, -dr.inf, (plane - p) / v)
    t = dr.max(times)
    z = t == times.z
    x = ~z & (t == times.x)
    axis = mi.Vector3f(mi.Float(x), mi.Float(~x & ~z), mi.Float(z))
    # Orient toward the incident side, then use the inverse transpose to
    # account for volume rotation and anisotropic voxel pitch.
    normal = dr.normalize(transform @ mi.Normal3f(-dr.sign(v) * axis))
    return dr.clip(t, lo, hi), normal


def next_event(grid, air, p, v, transform, limit, solid, sampler, acceptance, majorant, active):
    left, t, index, changed, sampler = _track(
        grid, air, p, v, limit, solid, sampler, acceptance, majorant, active)
    face_t, normal = _face(grid, air, p, v, transform, left, t, solid, changed)
    collision = active & ~changed & (t < limit)
    return dr.select(changed, face_t, t), index, collision, changed, normal, sampler
