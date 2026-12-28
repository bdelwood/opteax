"""Integration and footgun tests for opteax."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import opteax

RAY_O = jnp.array([[0.1, -0.2, 9.0]], dtype=jnp.float64)
RAY_D = jnp.array([[0.0, 0.0, -1.0]], dtype=jnp.float64)
SHIFT = jnp.array([0.37, -0.21, 0.5], dtype=jnp.float64)
JIT_INTERSECT = jax.jit(opteax.intersect)
Box = dataclasses.make_dataclass("Box", [("v", object)])


def close(a, b, tol: float = 1e-13) -> None:
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=tol, atol=tol)


def eq(a, b) -> None:
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def probe(sc, o=RAY_O, d=RAY_D):
    return JIT_INTERSECT(sc, o, d)


def paraboloid(nx: int = 12, ny: int = 12, focal: float = 1.0, dtype=jnp.float64):
    """Triangulated paraboloid $z = (x^2 + y^2) / (4 f)$ over $[-1, 1]^2$."""
    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
    verts = np.stack([xx, yy, (xx**2 + yy**2) / (4.0 * focal)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    v = (i * ny + j).ravel()
    t1, t2 = np.stack([v, v + ny, v + ny + 1], -1), np.stack([v, v + ny + 1, v + 1], -1)
    return jnp.asarray(verts, dtype=dtype), jnp.asarray(np.concatenate([t1, t2]), dtype=jnp.int32)


def plane(z: float, w: float = 1.0):
    """Two-triangle horizontal square at height $z$ with $+z$ normal."""
    verts = jnp.array([[-w, -w, z], [w, -w, z], [w, w, z], [-w, w, z]], dtype=jnp.float64)
    return verts, jnp.array([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)


def bruteforce_intersect(verts, faces, origins, directions):
    """Reference Moller-Trumbore intersection over all triangles."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0

    def one(o, d):
        h = jnp.cross(d[None, :], e2)
        det = jnp.sum(e1 * h, -1)
        ok = jnp.abs(det) > 1e-12
        inv = 1.0 / jnp.where(ok, det, 1.0)
        s = o[None, :] - v0
        u, q = jnp.sum(s * h, -1) * inv, jnp.cross(s, e1)
        v, t = jnp.sum(d[None, :] * q, -1) * inv, jnp.sum(e2 * q, -1) * inv
        tm = jnp.where(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 1e-6), t, jnp.inf)
        idx = jnp.argmin(tm)
        hit = jnp.isfinite(tm[idx])
        return hit, jnp.where(hit, idx.astype(jnp.int32), jnp.int32(-1)), tm[idx]

    return jax.vmap(one)(origins, directions)


def test_cpu_normals_and_scene_pytree(monkeypatch):
    """GPU-free checks: vertex_normals AD with degenerate faces, Scene sentinels, cache env."""
    verts, faces = plane(z=0.0, w=1.0)
    close(opteax.vertex_normals(verts, faces), jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), (4, 3)))
    dv = jnp.concatenate([verts, jnp.array([[2.0, 2.0, 0.0]])])
    df = jnp.concatenate([faces, jnp.array([[4, 4, 4]], dtype=jnp.int32)])
    g = jax.jit(jax.grad(lambda v: jnp.sum(opteax.vertex_normals(v, df)[:, 2])))(dv)
    assert bool(jnp.all(jnp.isfinite(g)))
    sc = opteax.Scene(jnp.zeros((1,), jnp.int32), verts, faces)
    assert jax.tree.map(lambda _: None, sc).vertices is None
    eq(jax.tree.map(lambda b: b.v, jax.tree.map(Box, sc)).faces, faces)
    monkeypatch.setenv("OPTEAX_BVH_CACHE", "7")
    assert opteax.cache_capacity() == 7


@pytest.mark.gpu
@pytest.mark.parametrize(("dtype", "tol"), [(jnp.float64, 1e-13), (jnp.float32, 1e-5)])
def test_parity_with_bruteforce_f64_and_f32(dtype, tol):
    """Exact RT-core + JAX polish parity, miss sentinels, non-unit rays, and dtype promotion."""
    verts, faces = paraboloid(20, 20, focal=1.2, dtype=dtype)
    scene, rng, n = opteax.build(verts, faces), np.random.default_rng(42), 256
    o_np = np.stack([rng.uniform(-1.3, 1.3, n), rng.uniform(-1.3, 1.3, n), np.full(n, 2.5)], -1)
    d_np = np.stack([rng.normal(0, 0.05, n), rng.normal(0, 0.05, n), np.full(n, -1.0)], -1)
    d_np /= np.linalg.norm(d_np, axis=-1, keepdims=True)
    orig, direc = jnp.asarray(o_np, dtype=dtype), jnp.asarray(d_np, dtype=dtype)

    hit = probe(scene, orig, direc)
    ref_hit, ref_idx, ref_t = bruteforce_intersect(verts, faces, orig, direc)
    mask, miss = np.asarray(ref_hit), ~np.asarray(ref_hit)
    assert mask.sum() > 100
    assert miss.sum() > 20
    eq(hit.hit, mask)
    eq(hit.face_idx, ref_idx)
    close(hit.t[mask], ref_t[mask], tol)

    assert bool(np.all(np.isinf(np.asarray(hit.t)[miss])))
    eq(hit.face_idx[miss], -1)
    for field in (hit.point, hit.normal, hit.barycentric):
        eq(field[miss], 0.0)

    pts = np.asarray(hit.point)[mask]
    close(pts, o_np[mask] + np.asarray(hit.t)[mask, None] * d_np[mask], tol)
    close(np.linalg.norm(np.asarray(hit.normal)[mask], axis=-1), 1.0, tol)
    fh = np.asarray(faces)[np.asarray(hit.face_idx)[mask]]
    v0, v1, v2 = (np.asarray(verts)[fh[:, k]] for k in range(3))
    uv = np.asarray(hit.barycentric)[mask]
    close(pts, (1 - uv[:, :1] - uv[:, 1:]) * v0 + uv[:, :1] * v1 + uv[:, 1:] * v2, tol)
    eq(jax.jit(opteax.any_hit)(scene, orig, direc), mask)
    scaled = probe(scene, orig, direc * 3.5)
    close(scaled.t[mask] * 3.5, hit.t[mask], tol)
    close(scaled.point[mask], pts, tol)
    if dtype == jnp.float64:
        m = probe(scene, orig.astype(jnp.float32), direc.astype(jnp.float32))
        assert m.t.dtype == jnp.float64


@pytest.mark.gpu
def test_multibounce_differentiable_optics_and_refit_loop():
    """Two-bounce AD (grad and jvp vs FD), custom normals, and multi-step refit optimization."""
    verts, faces = paraboloid(14, 14, focal=1.0)
    det = opteax.build(*plane(z=1.0, w=2.0))
    # Index 2 misses to verify exact zero gradients on misses.
    o0 = jnp.array([[0.21, -0.34, 2.0], [-0.47, 0.52, 2.0], [2.5, 2.5, 2.0], [0.05, 0.13, 2.0]])
    d0 = jnp.array([[0.02, -0.01, -1.0], [-0.03, 0.04, -1.0], [0.0, 0.0, -1.0], [0.01, 0.02, -1.0]])

    def reflect(sc, o, d, normals=None):
        h1 = opteax.intersect(sc, o, d, smooth_normals=True, normals=normals)
        dn = d / jnp.linalg.norm(d, axis=-1, keepdims=True)
        dr = dn - 2.0 * jnp.sum(dn * h1.normal, axis=-1, keepdims=True) * h1.normal
        return h1, opteax.intersect(det, h1.point, dr)

    def loss(v, o, d):
        h1, h2 = reflect(opteax.build(v, faces), o, d)
        spot = h2.point[:, 0] ** 2 + h2.point[:, 1] ** 2
        return jnp.sum(jnp.where(h1.hit & h2.hit, spot + 0.3 * h1.point[:, 2], 0.0))

    grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(verts, o0, d0)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)
    eq(grads[1][2], 0.0)
    eq(grads[2][2], 0.0)

    rng, eps, args = np.random.default_rng(7), 1e-6, (verts, o0, d0)
    tans = tuple(jnp.asarray(rng.normal(size=a.shape), dtype=jnp.float64) for a in args)
    vjp_dot = sum(float(jnp.sum(g * t)) for g, t in zip(grads, tans))
    close(jax.jvp(loss, args, tans)[1], vjp_dot, 1e-12)
    for k, (g, a, dv) in enumerate(zip(grads, args, tans)):
        plus, minus = list(args), list(args)
        plus[k], minus[k] = a + eps * dv, a - eps * dv
        ad = float(jnp.sum(g * dv))
        assert abs(ad) > 1e-3
        close(ad, float((loss(*plus) - loss(*minus)) / (2 * eps)), 1e-6)

    # Custom analytic paraboloid normals focus collimated rays onto (0, 0, f=1).
    an = jnp.stack([-verts[:, 0] / 2.0, -verts[:, 1] / 2.0, jnp.ones(verts.shape[0])], -1)
    an /= jnp.linalg.norm(an, axis=-1, keepdims=True)
    col_o = jnp.array([[0.3, -0.4, 2.0], [-0.5, 0.2, 2.0]])
    mirror = opteax.build(verts, faces, allow_update=True)
    _, h2 = reflect(mirror, col_o, RAY_D, normals=an)
    assert bool(jnp.all(h2.hit))
    close(h2.point[:, :2], 0.0, 5e-3)

    # Multi-step jitted refit optimization moves focal length toward f=1 with zero rebuilds.
    def fl_loss(f_val, sc):
        z = (verts[:, 0] ** 2 + verts[:, 1] ** 2) / (4.0 * f_val)
        sc_new = opteax.refit(sc, verts.at[:, 2].set(z))
        _, dh = reflect(sc_new, col_o, RAY_D)
        return jnp.sum(dh.point[:, 0] ** 2 + dh.point[:, 1] ** 2), sc_new

    step_fn = jax.jit(jax.value_and_grad(fl_loss, has_aux=True))
    before, f_cur, sc_cur, losses = opteax.rebuild_count(), jnp.array(1.3), mirror, []
    for _ in range(3):
        (val, sc_cur), g_f = step_fn(f_cur, sc_cur)
        losses.append(float(val))
        f_cur = f_cur - 0.5 * g_f
    assert losses[-1] < losses[0]
    assert abs(float(f_cur) - 1.0) < 0.3
    assert opteax.rebuild_count() == before


@pytest.mark.gpu
def test_ray_query_edge_cases_and_degenerate_ad():
    """Segment occlusion, back-face culling, empty ray batches, and degenerate-triangle AD."""
    v_t, f_t = plane(z=0.0, w=1.0)
    v_b, f_b = plane(z=1.0, w=0.4)
    scene = opteax.build(jnp.concatenate([v_t, v_b]), jnp.concatenate([f_t, f_b + 4]))

    # Ray 0 hits blocker at t=1; ray 1 clears blocker and hits target at t=2.
    orig = jnp.array([[0.0, 0.0, 2.0], [0.7, 0.0, 2.0]])
    eq(opteax.any_hit(scene, orig, RAY_D, tmin=1e-4, tmax=1.5), [True, False])
    eq(opteax.any_hit(scene, orig, RAY_D, tmin=1e-4, tmax=2.5), [True, True])
    close(probe(scene, orig).t, [1.0, 2.0])
    o_b, d_b = jnp.array([[0.7, 0.0, -1.0]]), jnp.array([[0.0, 0.0, 1.0]])
    assert bool(opteax.intersect(scene, o_b, d_b, cull_back_faces=False).hit[0])
    assert not bool(opteax.intersect(scene, o_b, d_b, cull_back_faces=True).hit[0])
    assert not bool(opteax.any_hit(scene, o_b, d_b, cull_back_faces=True)[0])
    shapes: tuple[tuple[int, ...], ...] = ((0, 3), (2, 0, 3))
    for s in shapes:
        empty = jnp.zeros(s)
        assert opteax.intersect(scene, empty, empty).point.shape == s
        assert opteax.any_hit(scene, empty, empty).shape == s[:-1]

    # Degenerate zero-area triangle must still yield finite AD gradients under smooth intersect.
    dv = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
    df, ro = jnp.array([[0, 1, 2], [3, 3, 3]], dtype=jnp.int32), jnp.array([[0.2, 0.2, 1.0]])

    def dg(v):
        return jnp.sum(opteax.intersect(opteax.build(v, df), ro, RAY_D, smooth_normals=True).normal)

    assert bool(jnp.all(jnp.isfinite(jax.jit(jax.grad(dg))(dv))))


@pytest.mark.gpu
def test_vmap_and_multidim_batching():
    """Multi-D ray broadcasts, nested vmap over rays, and vmap over batched scenes + grad."""
    verts, faces = paraboloid(10, 10)
    xx, yy = jnp.meshgrid(jnp.linspace(-0.8, 0.8, 7), jnp.linspace(-0.8, 0.8, 5), indexing="ij")
    grid_o, scene = jnp.stack([xx, yy, jnp.full_like(xx, 2.0)], -1), opteax.build(verts, faces)

    direct = probe(scene, grid_o, RAY_D[0])
    nested = jax.jit(jax.vmap(jax.vmap(lambda o: opteax.intersect(scene, o, RAY_D[0]))))(grid_o)
    assert direct.t.shape == (7, 5)
    assert bool(jnp.all(direct.hit))
    eq(nested.face_idx, direct.face_idx)
    close(nested.t, direct.t, 1e-14)
    assert bool(jnp.all(jax.jit(jax.vmap(lambda o: opteax.any_hit(scene, o, RAY_D[0])))(grid_o)))

    orig = jnp.array([[0.1, -0.2, 9.0], [0.4, 0.3, 9.0]])
    batch = verts + jnp.array([[0.0, 0.0, 0.0], [0.37, -0.21, 0.5], [-0.2, 0.3, 1.0]])[:, None, :]
    built = [opteax.build(v, faces) for v in batch]
    exp_t = jnp.stack([probe(s, orig).t for s in built])
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *built)
    close(jax.jit(jax.vmap(lambda s: opteax.intersect(s, orig, RAY_D)))(stacked).t, exp_t)

    def depth(v):
        sc = opteax.build(v, faces)
        return opteax.intersect(sc, orig, RAY_D), opteax.intersect(sc, orig + 0.0, RAY_D).t

    before = opteax.rebuild_count()
    hits, rep = jax.jit(jax.vmap(depth))(batch)
    close(hits.t, exp_t)
    close(rep, hits.t, 1e-14)
    assert opteax.rebuild_count() == before
    assert float(jnp.abs(jax.grad(lambda b: jnp.sum(jax.vmap(depth)(b)[0].t))(batch)).sum()) > 0


@pytest.mark.gpu
def test_edited_scene_sentinels_and_jit_sharing():
    """Leaf edits rebuild safely, Equinox-style sentinels unflatten, and jit shares one build."""
    verts, faces = paraboloid(12, 12)
    scene = opteax.build(verts, faces)
    base, exp = float(probe(scene).t[0]), probe(opteax.build(verts + SHIFT, faces))

    before = opteax.rebuild_count()
    edited = dataclasses.replace(scene, vertices=verts + SHIFT)
    hit = probe(edited)
    eq(hit.face_idx, exp.face_idx)
    close(hit.t, exp.t)
    close(probe(scene).t[0], base)
    close(probe(edited).t, exp.t)
    assert opteax.rebuild_count() == before + 1

    # Optimizer-style gradient step on Scene leaves and Equinox-style wrapper round-trip.
    gs = jax.grad(lambda s: jnp.sum(probe(s).point[:, 2]), allow_int=True)(scene)
    stepped = dataclasses.replace(scene, vertices=verts - 0.5 * gs.vertices)
    close(probe(stepped).t, probe(opteax.build(stepped.vertices, faces)).t)
    close(probe(jax.tree.map(lambda b: b.v, jax.tree.map(Box, scene))).t[0], base, 1e-14)

    # Jitted build returned to Python and multi-trace jit function avoid rebuilds.
    before = opteax.rebuild_count()
    close(probe(jax.jit(opteax.build)(verts, faces)).t[0], base, 1e-14)

    @jax.jit
    def depth(v):
        sc = opteax.build(v, faces)
        return sum(jnp.sum(opteax.intersect(sc, RAY_O + o, RAY_D).t) for o in (0.0, 0.05))

    assert float(jnp.abs(jax.jit(jax.grad(depth))(verts)).sum()) > 0
    assert opteax.rebuild_count() == before


@pytest.mark.gpu
def test_refit_eviction_and_cache_self_healing(monkeypatch):
    """Non-updatable refit, donation safety, release/clear_cache, and LRU thrashing."""
    verts, faces = paraboloid(12, 12)
    shifted = verts + jnp.array([0.0, 0.0, 0.5])
    ref_t = probe(opteax.build(shifted, faces)).t

    # Non-updatable refit rebuilds; donating a leased buffer fails; release/clear self-heal.
    before = opteax.rebuild_count()
    upgraded = opteax.refit(opteax.build(verts, faces + 0, allow_update=False), shifted)
    assert opteax.rebuild_count() == before + 1
    close(probe(upgraded).t, ref_t)
    donated = verts * 2.0
    held = opteax.build(donated, faces)
    with pytest.raises(jax.errors.JaxRuntimeError, match="external reference"):
        jax.jit(lambda x: x + 1.0, donate_argnums=0)(donated)
    del held
    assert opteax.release(upgraded) is True
    close(probe(upgraded).t, ref_t)
    opteax.clear_cache()
    assert opteax.cache_size() == 0
    monkeypatch.setenv("OPTEAX_BVH_CACHE", "2")
    scenes = [
        opteax.build(verts + jnp.array([0.13 * n, -0.07 * n, 0.5 * n]), faces) for n in range(5)
    ]
    truth = [probe(opteax.build(s.vertices + 0.0, faces)) for s in scenes]
    for sc, tr in zip(scenes, truth):
        close(probe(sc).t, tr.t)
    assert opteax.cache_size() <= 2


@pytest.mark.gpu
def test_out_of_range_faces_and_gpu_recovery():
    """Bad face indices and undersized meshes fail cleanly without poisoning the GPU."""
    verts, faces = paraboloid(8, 8)
    ref, n = probe(opteax.build(verts, faces)), verts.shape[0]
    for call, pat in (
        (lambda: opteax.build(verts[:2], faces[:1]), "at least 3 vertices"),
        (lambda: opteax.build(verts, faces + 1), rf"\[1, {n}\]"),
        (lambda: jax.jit(opteax.build)(verts, faces.at[3, 0].set(-1)), rf"\[-1, {n - 1}\]"),
    ):
        with pytest.raises(jax.errors.JaxRuntimeError, match=pat):
            jax.block_until_ready(call().token_id)
    close(probe(opteax.build(verts, faces)).t, ref.t, 1e-14)


@pytest.mark.gpu
def test_concurrent_refit_and_trace():
    """Host threads concurrently refit, trace, verify prior snapshots, and release."""
    verts, faces = paraboloid(12, 12)
    refit, base = jax.jit(opteax.refit), float(probe(opteax.build(verts, faces)).t[0])

    def work(seed: int) -> None:
        rng, shift = np.random.default_rng(seed), 0.0
        scene = opteax.build(verts, faces, allow_update=True)
        for _ in range(30):
            prev, prev_shift, shift = scene, shift, float(rng.uniform(0.0, 5.0))
            scene = refit(scene, verts + jnp.array([0.0, 0.0, shift]))
            close(probe(scene).t[0], base - shift, 1e-12)
            close(probe(prev).t[0], base - prev_shift, 1e-12)
            if rng.uniform() < 0.2:
                opteax.release(scene)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in [pool.submit(work, s) for s in range(6)]:
            fut.result()


def check_hits(indices, counts, expected: list[set[int]]) -> None:
    """Assert non-overflowing all_hits output matches expected sets with -1 padding."""
    idx, cnt = np.asarray(indices).reshape(-1, indices.shape[-1]), np.asarray(counts).ravel()
    for row, n, exp in zip(idx, cnt, expected):
        assert int(n) == len(exp)
        assert set(row[:n].tolist()) == exp
        assert np.all(row[n:] == -1)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_all_hits_point_ray_and_overflow(dtype):
    """Point-in-AABB, ray-segment all_hits, f64 boundary conservatism, overflow, and empties."""
    rng, np_dt = np.random.default_rng(123), np.float64 if dtype == jnp.float64 else np.float32
    lo = rng.uniform(-1.5, 1.5, size=(200, 3)).astype(np_dt)
    hi = (lo + rng.uniform(0.3, 1.2, size=(200, 3))).astype(np_dt)
    lo[0] = hi[0] = np.array([0.25, -0.5, 0.75], np_dt)  # 0-D point box
    lo[1], hi[1] = np.array([-1.0, -1.0, 0.5], np_dt), np.array([1.0, 1.0, 0.5], np_dt)
    boxes = np.concatenate([lo, hi], -1)
    pts = np.vstack(
        [rng.uniform(-2.2, 2.2, (80, 3)), [[0.25, -0.5, 0.75], [0.0, 0.0, 0.5]]]
    ).astype(np_dt)
    sc = opteax.build(jnp.asarray(boxes.reshape(-1, 2, 3), dtype=dtype))
    exp = [
        set(np.flatnonzero(np.all((p >= boxes[:, :3]) & (p <= boxes[:, 3:]), -1)).tolist())
        for p in pts
    ]
    check_hits(*jax.jit(lambda s, p: opteax.all_hits(s, p, max_hits=64))(sc, jnp.asarray(pts)), exp)

    # OptiX widens point boxes by one float32 step; exact queries exclude the extra width.
    outside = jnp.array([[np.nextafter(np.float32(0.25), np.float32(1)), -0.5, 0.75]], dtype)
    point = opteax.build(sc.vertices[:1])
    eq(opteax.all_hits(point, outside)[1], [0])
    eq(opteax.all_hits(point, outside, max_hits=0)[1], [1])

    # Overflow reports true count (> max_hits) without silent truncation, including max_hits=0.
    nested = opteax.build(
        jnp.asarray(
            np.concatenate([-np.ones((16, 3)), np.ones((16, 3))], -1)
            * np.linspace(0.5, 2.0, 16)[:, None],
            dtype=dtype,
        )
    )
    idx, cnt = opteax.all_hits(
        nested, jnp.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]], dtype), max_hits=4
    )
    eq(cnt, [16, 0])
    assert len(set(np.asarray(idx[0]).tolist())) == 4
    eq(idx[1], [-1] * 4)
    eq(opteax.all_hits(nested, jnp.zeros((1, 3), dtype), max_hits=0)[1], [16])

    if dtype == jnp.float64:
        a, b = 1.0 + 1e-10, 1.0 + 3e-10
        f64_sc = opteax.build(jnp.array([[a, a, a, b, b, b]], jnp.float64))
        bp = jnp.array([[a, a, a], [b, b, b], [a - 1e-12, a, a], [b + 1e-12, b, b]], jnp.float64)
        eq(opteax.all_hits(f64_sc, bp, max_hits=4, exact=False)[1], [1, 1, 1, 1])
        check_hits(*opteax.all_hits(f64_sc, bp, max_hits=4, exact=True), [{0}, {0}, set(), set()])
        # Rounded candidates can displace a real hit. Retry before using the filtered count.
        adjacent = opteax.build(jnp.array([[a, a, a, b, b, b], [b, a, a, b, b, b]]))
        _, count = opteax.all_hits(adjacent, bp[:1], max_hits=1)
        eq(count, [2])
        check_hits(*opteax.all_hits(adjacent, bp[:1], max_hits=int(count[0])), [{0}])
        # Ray-segment all_hits: oblique, axis-aligned (zero components), zero-dir, and [tmin, tmax].
        r_boxes = np.array([[1, -0.5, -0.5, 2, 0.5, 0.5], [4, -0.5, -0.5, 5, 0.5, 0.5]], np.float32)
        r_sc = opteax.build(jnp.asarray(r_boxes))
        ro = jnp.array([[0, 0, 0], [0, 0, 0], [1.5, 0, 0], [0, 0, 0]], jnp.float32)
        rd = jnp.array([[1, 0, 0], [1, 0.1, 0], [0, 0, 0], [0, 1, 0]], jnp.float32)
        check_hits(
            *opteax.all_hits(r_sc, ro, rd, max_hits=8, tmin=0.0, tmax=10.0),
            [{0, 1}, {0, 1}, {0}, set()],
        )
        check_hits(
            *opteax.all_hits(r_sc, ro, rd, max_hits=8, tmin=0.5, tmax=3.0), [{0}, {0}, {0}, set()]
        )
        # Empty AABB scene (N=0) and empty queries (R=0).
        empty = opteax.build(jnp.zeros((0, 6), jnp.float64))
        eq(opteax.all_hits(empty, jnp.zeros((2, 3), jnp.float64), max_hits=4)[1], [0, 0])
        assert opteax.all_hits(r_sc, jnp.zeros((0, 3), jnp.float32), max_hits=4)[0].shape == (0, 4)


@pytest.mark.gpu
def test_all_hits_refit_vmap_and_lifecycle():
    """Unified Scene refit (0 rebuilds), leaf edits, release, nested vmap, and cache coexistence."""
    boxes = jnp.array([[-1, -1, -1, 1, 1, 1], [2, -1, -1, 4, 1, 1]], jnp.float64)
    sc = opteax.build(boxes, allow_update=True)
    pts = jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], jnp.float64)

    # Nested vmap over query grid and vmap over batched scenes.
    grid = jnp.stack(
        [
            *jnp.meshgrid(jnp.linspace(-0.5, 3.5, 4), jnp.linspace(-0.5, 0.5, 3), indexing="ij"),
            jnp.zeros((4, 3)),
        ],
        -1,
    )
    d_idx, d_cnt = opteax.all_hits(sc, grid, max_hits=4)
    v_idx, v_cnt = jax.jit(jax.vmap(jax.vmap(lambda p: opteax.all_hits(sc, p, max_hits=4))))(grid)
    eq(v_cnt, d_cnt)
    eq(v_idx, d_idx)
    batched = boxes[None] + jnp.array([0.0, 5.0, -5.0])[:, None, None]
    eq(
        jax.jit(jax.vmap(lambda b: opteax.all_hits(opteax.build(b), pts, max_hits=4)[1]))(batched),
        [[1, 1], [0, 0], [0, 0]],
    )

    scenes = jax.vmap(opteax.build)(batched)
    assert opteax.release(scenes)
    assert not opteax.release(scenes)

    # Multi-step jitted refit (0 rebuilds), leaf edit detection, release, and triangle coexistence.
    refit_jit, before, cur = jax.jit(opteax.refit), opteax.rebuild_count(), sc
    for dx in (1.0, 2.0, 3.0):
        cur = refit_jit(cur, boxes + jnp.array([dx, 0, 0, dx, 0, 0]))
    assert opteax.rebuild_count() == before
    eq(opteax.all_hits(cur, jnp.array([[3.0, 0.0, 0.0]]), max_hits=4)[1], [1])
    eq(opteax.all_hits(sc, jnp.array([[0.0, 0.0, 0.0]]), max_hits=4)[1], [1])

    before = opteax.rebuild_count()
    edited = dataclasses.replace(sc, vertices=boxes + 20.0)
    eq(opteax.all_hits(edited, jnp.array([[20.0, 20.0, 20.0]]), max_hits=4)[1], [1])
    assert opteax.rebuild_count() == before + 1
    assert opteax.release(edited) is True
    assert bool(probe(opteax.build(*paraboloid(10, 10))).hit[0])
    eq(opteax.all_hits(sc, jnp.array([[0.0, 0.0, 0.0]]), max_hits=4)[1], [1])
