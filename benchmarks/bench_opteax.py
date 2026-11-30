"""Realistic GPU benchmarks for opteax from small to large optical problems.

Benchmarks four realistic scenarios in float64 on GPU, each with a direct or
sub-batch-scaled brute-force JAX float64 Moller-Trumbore baseline and speedup:
1. Scaling matrix across mesh sizes (644 to 500k faces) and ray counts (256 to 1M),
   comparing warm BVH build/refit, raw closest_hit, any_hit, and full float64
   intersect (flat and smooth Phong normals) against brute-force JAX.
2. Coherent collimated beam vs. incoherent isotropic/scattered rays in a 3D baffled
   Cassegrain cavity (primary paraboloid + secondary hyperboloid + ribbed baffle).
3. Multi-bounce geometric optics trace (3 bounces, float64 optical path length)
   inside a single @jax.jit call.
4. End-to-end reverse-mode AD (jax.value_and_grad):
   - D1: Static-mesh ray optimization (grad w.r.t. origins & directions, flat & smooth).
   - D2: 3-bounce OPL AD (grad w.r.t. origins & directions).
   - D3: Deforming-mesh shape optimization (grad w.r.t. vertices via build & refit).
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import opteax


def _triangulate_grid(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray):
    nx, ny = xx.shape
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
    i = np.arange(nx - 1)
    j = np.arange(ny - 1)
    ii, jj = np.meshgrid(i, j, indexing="ij")
    v00 = (ii * ny + jj).ravel()
    v10 = ((ii + 1) * ny + jj).ravel()
    v01 = (ii * ny + (jj + 1)).ravel()
    v11 = ((ii + 1) * ny + (jj + 1)).ravel()
    f1 = np.stack([v00, v10, v11], axis=-1)
    f2 = np.stack([v00, v11, v01], axis=-1)
    faces = np.concatenate([f1, f2], axis=0)
    return verts, faces


def make_cassegrain_baffle_scene(target_faces: int):
    """Build a realistic 3D two-mirror Cassegrain telescope inside a ribbed baffle."""
    f_prim = max(64, int(0.50 * target_faces))
    f_sec = max(32, int(0.20 * target_faces))
    f_baf = max(64, target_faces - f_prim - f_sec)

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0

    def add_surface(v: np.ndarray, f: np.ndarray):
        nonlocal v_offset
        verts_list.append(v)
        faces_list.append(f + v_offset)
        v_offset += v.shape[0]

    # 1. Primary annular paraboloid (r in [0.14, 0.50] [m], f = 0.8 [m]).
    n_phi_p = max(16, int(np.sqrt(f_prim * 1.5)))
    n_r_p = max(4, int(f_prim / (2 * n_phi_p))) + 1
    rs = np.linspace(0.14, 0.50, n_r_p)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi_p + 1)
    rr, pp = np.meshgrid(rs, phis, indexing="ij")
    add_surface(*_triangulate_grid(rr * np.cos(pp), rr * np.sin(pp), (rr**2) / (4.0 * 0.8)))

    # 2. Secondary convex hyperboloid cap (r in [0.005, 0.14] [m]).
    n_phi_s = max(12, int(np.sqrt(f_sec * 1.5)))
    n_r_s = max(3, int(f_sec / (2 * n_phi_s))) + 1
    rs = np.linspace(0.005, 0.14, n_r_s)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi_s + 1)
    rr, pp = np.meshgrid(rs, phis, indexing="ij")
    add_surface(*_triangulate_grid(rr * np.cos(pp), rr * np.sin(pp), 0.62 + 0.35 * (rr**2)))

    # 3. Cylindrical forebaffle wall + 4 internal annular vanes.
    f_wall = max(32, int(0.65 * f_baf))
    n_phi_b = max(16, int(np.sqrt(f_wall * 1.5)))
    n_z_b = max(4, int(f_wall / (2 * n_phi_b))) + 1
    zs = np.linspace(0.0, 1.1, n_z_b)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi_b + 1)
    zz_w, pp_w = np.meshgrid(zs, phis, indexing="ij")
    add_surface(*_triangulate_grid(0.56 * np.cos(pp_w), 0.56 * np.sin(pp_w), zz_w))

    f_vane_each = max(16, (f_baf - f_wall) // 4)
    n_phi_v = max(12, f_vane_each // 4)
    for z_vane in (0.28, 0.52, 0.76, 0.98):
        rs_v = np.linspace(0.505, 0.56, 3)
        phis_v = np.linspace(0.0, 2.0 * np.pi, n_phi_v + 1)
        rr_v, pp_v = np.meshgrid(rs_v, phis_v, indexing="ij")
        xx_v = rr_v * np.cos(pp_v)
        yy_v = rr_v * np.sin(pp_v)
        add_surface(*_triangulate_grid(xx_v, yy_v, np.full_like(xx_v, z_vane)))

    verts = np.concatenate(verts_list, axis=0)
    faces = np.concatenate(faces_list, axis=0)
    return jnp.asarray(verts, dtype=jnp.float64), jnp.asarray(faces, dtype=jnp.int32)


def make_collimated_rays(num_rays: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=num_rays)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_rays)
    r = 0.54 * np.sqrt(u)
    origins = np.stack([r * np.cos(theta), r * np.sin(theta), np.full(num_rays, 1.3)], axis=-1)
    tilt_x = np.sin(np.deg2rad(2.0)) + rng.normal(0.0, 0.005, size=num_rays)
    tilt_y = rng.normal(0.0, 0.005, size=num_rays)
    dirs = np.stack([tilt_x, tilt_y, np.full(num_rays, -1.0)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return jnp.asarray(origins, dtype=jnp.float64), jnp.asarray(dirs, dtype=jnp.float64)


def make_incoherent_rays(num_rays: int, seed: int = 1):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, size=num_rays)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=num_rays)
    r = 0.45 * np.sqrt(u)
    z = rng.uniform(0.15, 0.90, size=num_rays)
    origins = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)

    cos_t = rng.uniform(-1.0, 1.0, size=num_rays)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    az = rng.uniform(0.0, 2.0 * np.pi, size=num_rays)
    dirs = np.stack([sin_t * np.cos(az), sin_t * np.sin(az), cos_t], axis=-1)
    return jnp.asarray(origins, dtype=jnp.float64), jnp.asarray(dirs, dtype=jnp.float64)


def bruteforce_intersect(
    verts: jax.Array,
    faces: jax.Array,
    origins: jax.Array,
    directions: jax.Array,
    *,
    tmin: float = 1e-6,
    smooth_normals: bool = False,
    chunk: int = 128,
) -> opteax.Hit:
    """Full brute-force float64 Moller-Trumbore matching opteax.intersect."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    def find_hit_idx(orig, direc):
        h = jnp.cross(direc[None, :], e2)
        det = jnp.sum(e1 * h, axis=-1)
        valid_det = jnp.abs(det) > 1e-15
        safe_det = jnp.where(valid_det, det, 1.0)
        inv_det = 1.0 / safe_det
        s = orig[None, :] - v0
        u = jnp.sum(s * h, axis=-1) * inv_det
        q = jnp.cross(s, e1)
        v = jnp.sum(direc[None, :] * q, axis=-1) * inv_det
        t = jnp.sum(e2 * q, axis=-1) * inv_det
        hit = valid_det & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= tmin)
        t_masked = jnp.where(hit, t, jnp.inf)
        idx = jnp.argmin(t_masked)
        is_hit = jnp.isfinite(t_masked[idx])
        return jnp.where(is_hit, idx.astype(jnp.int32), jnp.int32(-1))

    # Stop gradient on discrete triangle selection (same exact AD formulation as opteax).
    face_idx = jax.lax.stop_gradient(
        jax.lax.map(
            lambda x: find_hit_idx(x[0], x[1]),
            (jax.lax.stop_gradient(origins), jax.lax.stop_gradient(directions)),
            batch_size=chunk,
        )
    )

    hit_mask = face_idx >= 0
    safe_idx = jnp.where(hit_mask, face_idx, 0)
    tri_verts = faces[safe_idx]
    tv0 = verts[tri_verts[:, 0]]
    tv1 = verts[tri_verts[:, 1]]
    tv2 = verts[tri_verts[:, 2]]
    te1 = tv1 - tv0
    te2 = tv2 - tv0
    th = jnp.cross(directions, te2)
    tdet = jnp.sum(te1 * th, axis=-1)
    valid_det = jnp.abs(tdet) > 1e-30
    inv_det = 1.0 / jnp.where(valid_det, tdet, 1.0)
    ts = origins - tv0
    tu = jnp.sum(ts * th, axis=-1) * inv_det
    tq = jnp.cross(ts, te1)
    tv = jnp.sum(directions * tq, axis=-1) * inv_det
    tt = jnp.sum(te2 * tq, axis=-1) * inv_det

    valid = hit_mask & valid_det
    t_out = jnp.where(valid, tt, jnp.inf)
    point = jnp.where(valid[:, None], origins + tt[:, None] * directions, 0.0)
    bary = jnp.where(valid[:, None], jnp.stack([tu, tv], axis=-1), 0.0)

    if smooth_normals:
        vn = opteax.vertex_normals(verts, faces)
        n0 = vn[tri_verts[:, 0]]
        n1 = vn[tri_verts[:, 1]]
        n2 = vn[tri_verts[:, 2]]
        tw = 1.0 - tu - tv
        raw_n = tw[:, None] * n0 + tu[:, None] * n1 + tv[:, None] * n2
    else:
        raw_n = jnp.cross(te1, te2)
    n_sq = jnp.sum(raw_n * raw_n, axis=-1, keepdims=True)
    unit_n = raw_n / jnp.sqrt(jnp.where(n_sq > 0, n_sq, 1.0))
    normal = jnp.where(valid[:, None] & (n_sq > 0), unit_n, 0.0)

    return opteax.Hit(
        hit=valid,
        face_idx=jnp.where(valid, face_idx, jnp.int32(-1)),
        t=t_out,
        point=point,
        normal=normal,
        barycentric=bary,
    )


def _bf_chunk(n_faces: int) -> int:
    return max(8, min(256, 4_000_000 // max(1, n_faces)))


def _time_bruteforce(
    fn_builder,
    n_faces: int,
    num_rays: int,
    orig: jax.Array,
    direc: jax.Array,
    *extra_args,
    work_limit: float = 2.5e8,
) -> tuple[float, bool]:
    """Time brute-force directly if R*F <= work_limit, else scale a timed sub-batch."""
    chunk = _bf_chunk(n_faces)
    if num_rays * n_faces <= work_limit:
        fn = fn_builder(chunk)
        ms = bench_ms(fn, *extra_args, orig, direc, warmup=1, repeats=3)
        return ms, False

    # Keep sub-batch a multiple of chunk, >= 256 rays so GPU stays saturated.
    target_sub = max(256, int(work_limit // max(1, n_faces)))
    sub = min(num_rays, max(chunk, (target_sub // chunk) * chunk))
    fn = fn_builder(chunk)
    sub_ms = bench_ms(fn, *extra_args, orig[:sub], direc[:sub], warmup=1, repeats=2)
    return sub_ms * (num_rays / sub), True


def _fmt_bf(ms: float, scaled: bool, ref_ms: float) -> tuple[str, str]:
    prefix = "~" if scaled else " "
    if ms >= 1000.0:
        bf_s = f"{prefix}{ms:8.0f}"
    else:
        bf_s = f"{prefix}{ms:8.2f}"
    spd = ms / ref_ms
    if spd >= 1000.0:
        spd_s = f"{prefix}{spd:7.0f}x"
    else:
        spd_s = f"{prefix}{spd:7.1f}x"
    return bf_s, spd_s


def bench_ms(fn, *args, warmup: int = 3, repeats: int = 20) -> float:
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(*args)
        jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1e3 / repeats


def _spot_loss_from_hit(hit: opteax.Hit, direc: jax.Array):
    ndot = jnp.sum(direc * hit.normal, axis=-1, keepdims=True)
    d_refl = direc - 2.0 * ndot * hit.normal
    focus = jnp.array([0.0, 0.0, 0.8], dtype=jnp.float64)
    cross = jnp.cross(focus[None, :] - hit.point, d_refl)
    return jnp.mean(jnp.where(hit.hit, jnp.sum(cross * cross, axis=-1), 0.0))


def _ray_loss(scene, o, d, smooth: bool):
    return _spot_loss_from_hit(opteax.intersect(scene, o, d, smooth_normals=smooth), d)


def _bf_ray_loss(verts, faces, o, d, smooth: bool, chunk: int):
    hit = bruteforce_intersect(verts, faces, o, d, smooth_normals=smooth, chunk=chunk)
    return _spot_loss_from_hit(hit, d)


def _trace_3bounce_opteax(scene, o, d):
    opl = jnp.zeros(o.shape[0], dtype=jnp.float64)
    alive = jnp.ones(o.shape[0], dtype=jnp.bool_)
    for _ in range(3):
        hit = opteax.intersect(scene, o, d, tmin=1e-5, smooth_normals=True)
        active = alive & hit.hit
        ndot = jnp.sum(d * hit.normal, axis=-1, keepdims=True)
        d_refl = d - 2.0 * ndot * hit.normal
        nrm = jnp.linalg.norm(d_refl, axis=-1, keepdims=True)
        d_refl = d_refl / jnp.where(nrm > 1e-30, nrm, 1.0)
        opl = jnp.where(active, opl + jnp.where(hit.hit, hit.t, 0.0), opl)
        o = jnp.where(active[:, None], hit.point + 1e-5 * d_refl, o)
        d = jnp.where(active[:, None], d_refl, d)
        alive = active
    return opl, alive


def _trace_3bounce_bf(verts, faces, o, d, chunk: int):
    opl = jnp.zeros(o.shape[0], dtype=jnp.float64)
    alive = jnp.ones(o.shape[0], dtype=jnp.bool_)
    for _ in range(3):
        hit = bruteforce_intersect(verts, faces, o, d, tmin=1e-5, smooth_normals=True, chunk=chunk)
        active = alive & hit.hit
        ndot = jnp.sum(d * hit.normal, axis=-1, keepdims=True)
        d_refl = d - 2.0 * ndot * hit.normal
        nrm = jnp.linalg.norm(d_refl, axis=-1, keepdims=True)
        d_refl = d_refl / jnp.where(nrm > 1e-30, nrm, 1.0)
        opl = jnp.where(active, opl + jnp.where(hit.hit, hit.t, 0.0), opl)
        o = jnp.where(active[:, None], hit.point + 1e-5 * d_refl, o)
        d = jnp.where(active[:, None], d_refl, d)
        alive = active
    return opl, alive


def _loss_3bounce_opteax(scene, o, d):
    opl, _ = _trace_3bounce_opteax(scene, o, d)
    return jnp.mean(opl)


def _loss_3bounce_bf(verts, faces, o, d, chunk: int):
    opl, _ = _trace_3bounce_bf(verts, faces, o, d, chunk)
    return jnp.mean(opl)


def _loss_build(v, faces, orig, direc):
    sc = opteax.build(v, faces)
    hit = opteax.intersect(sc, orig, direc, smooth_normals=True)
    return _spot_loss_from_hit(hit, direc)


def _loss_refit(v, sc_in, orig, direc):
    sc = opteax.refit(sc_in, v)
    hit = opteax.intersect(sc, orig, direc, smooth_normals=True)
    return _spot_loss_from_hit(hit, direc), sc


def run_suite_a():
    print("\n=== Suite A: Realistic Cassegrain + Baffle Scaling (Small -> Large) ===")
    print(
        f"{'Faces':>8} | {'Rays':>9} | {'Build':>7} | {'Refit':>7} | "
        f"{'RT idx':>7} | {'any_hit':>7} | {'f64 flat':>8} | {'f64 smth':>8} | "
        f"{'MRays/s':>8} | {'Brute':>9} | {'Speedup':>9}"
    )
    print(
        f"{'':>8} | {'':>9} | {'[ms]':>7} | {'[ms]':>7} | "
        f"{'[ms]':>7} | {'[ms]':>7} | {'[ms]':>8} | {'[ms]':>8} | "
        f"{'(flat)':>8} | {'[ms]':>9} | {'(flat)':>9}"
    )
    print("-" * 118)

    cases = [
        (500, 256),
        (500, 4_096),
        (2_000, 10_000),
        (10_000, 50_000),
        (50_000, 100_000),
        (100_000, 250_000),
        (500_000, 1_000_000),
    ]

    build_jit = jax.jit(lambda v, f: opteax.build(v, f, allow_update=True))
    refit_jit = jax.jit(opteax.refit)
    idx_jit = jax.jit(opteax.closest_hit_index)
    any_jit = jax.jit(opteax.any_hit)
    flat_jit = jax.jit(lambda sc, o, d: opteax.intersect(sc, o, d, smooth_normals=False))
    smth_jit = jax.jit(lambda sc, o, d: opteax.intersect(sc, o, d, smooth_normals=True))

    for target_faces, num_rays in cases:
        opteax.clear_cache()
        verts, faces = make_cassegrain_baffle_scene(target_faces)
        n_faces = int(faces.shape[0])
        origins, directions = make_collimated_rays(num_rays)

        build_ms = bench_ms(build_jit, verts, faces, warmup=2, repeats=10)
        scene = build_jit(verts, faces)
        jax.block_until_ready(scene)
        verts_pert = verts + jnp.array([0.0, 0.0, 1e-4])
        for _ in range(2):
            scene = refit_jit(scene, verts_pert)
            jax.block_until_ready(scene)
        rebuilds_before = opteax.rebuild_count()
        t0 = time.perf_counter()
        for _ in range(10):
            scene = refit_jit(scene, verts_pert)
            jax.block_until_ready(scene)
        refit_ms = (time.perf_counter() - t0) * 1e3 / 10
        assert opteax.rebuild_count() == rebuilds_before

        scene_static = opteax.build(verts, faces)
        jax.block_until_ready(scene_static)
        reps = 30 if num_rays <= 100_000 else 15
        idx_ms = bench_ms(idx_jit, scene_static, origins, directions, warmup=3, repeats=reps)
        any_ms = bench_ms(any_jit, scene_static, origins, directions, warmup=3, repeats=reps)
        flat_ms = bench_ms(flat_jit, scene_static, origins, directions, warmup=3, repeats=reps)
        smth_ms = bench_ms(smth_jit, scene_static, origins, directions, warmup=3, repeats=reps)
        mrays_s = (num_rays / 1e6) / (flat_ms * 1e-3)

        bf_ms, scaled = _time_bruteforce(
            lambda ch: jax.jit(
                lambda v, f, o, d: bruteforce_intersect(v, f, o, d, smooth_normals=False, chunk=ch)
            ),
            n_faces,
            num_rays,
            origins,
            directions,
            verts,
            faces,
        )
        bf_str, spd_str = _fmt_bf(bf_ms, scaled, flat_ms)

        print(
            f"{n_faces:8,d} | {num_rays:9,d} | {build_ms:7.3f} | {refit_ms:7.3f} | "
            f"{idx_ms:7.3f} | {any_ms:7.3f} | {flat_ms:8.3f} | {smth_ms:8.3f} | "
            f"{mrays_s:8.1f} | {bf_str} | {spd_str}"
        )


def run_suite_b():
    print("\n=== Suite B: Coherent Beam vs. Incoherent Scattered Rays (49k faces, 200k rays) ===")
    opteax.clear_cache()
    verts, faces = make_cassegrain_baffle_scene(50_000)
    n_faces = int(faces.shape[0])
    scene = opteax.build(verts, faces)
    jax.block_until_ready(scene)

    idx_jit = jax.jit(opteax.closest_hit_index)
    any_jit = jax.jit(opteax.any_hit)
    flat_jit = jax.jit(opteax.intersect)

    print(
        f"{'Bundle':<22} | {'Hit frac':>8} | {'RT idx [ms]':>11} | "
        f"{'any_hit [ms]':>12} | {'f64 int [ms]':>12} | {'MRays/s':>8} | "
        f"{'Brute [ms]':>10} | {'Speedup':>9}"
    )
    print("-" * 110)

    for label, (orig, direc) in (
        ("Collimated sky beam", make_collimated_rays(200_000, seed=10)),
        ("Incoherent scattered", make_incoherent_rays(200_000, seed=11)),
    ):
        hit = flat_jit(scene, orig, direc)
        hit_frac = float(jnp.mean(hit.hit))
        idx_ms = bench_ms(idx_jit, scene, orig, direc, warmup=3, repeats=25)
        any_ms = bench_ms(any_jit, scene, orig, direc, warmup=3, repeats=25)
        flat_ms = bench_ms(flat_jit, scene, orig, direc, warmup=3, repeats=25)
        mrays_s = (200_000 / 1e6) / (flat_ms * 1e-3)

        bf_ms, scaled = _time_bruteforce(
            lambda ch: jax.jit(
                lambda v, f, o, d: bruteforce_intersect(v, f, o, d, smooth_normals=False, chunk=ch)
            ),
            n_faces,
            200_000,
            orig,
            direc,
            verts,
            faces,
        )
        bf_str, spd_str = _fmt_bf(bf_ms, scaled, flat_ms)

        print(
            f"{label:<22} | {hit_frac:7.1%} | {idx_ms:11.3f} | "
            f"{any_ms:12.3f} | {flat_ms:12.3f} | {mrays_s:8.1f} | "
            f"{bf_str:>10} | {spd_str}"
        )


def run_suite_c():
    print("\n=== Suite C: 3-Bounce Geometric Optics (Cassegrain + Baffle, float64 OPL) ===")
    trace_3_jit = jax.jit(_trace_3bounce_opteax)

    print(
        f"{'Faces':>8} | {'Rays':>9} | {'3-bounce [ms]':>13} | "
        f"{'Per bounce [ms]':>15} | {'Eff MRays/s':>11} | {'Survived':>8} | "
        f"{'Brute 3x [ms]':>13} | {'Speedup':>9}"
    )
    print("-" * 105)

    for target_faces, num_rays in (
        (5_000, 10_000),
        (25_000, 50_000),
        (100_000, 200_000),
    ):
        opteax.clear_cache()
        verts, faces = make_cassegrain_baffle_scene(target_faces)
        n_faces = int(faces.shape[0])
        scene = opteax.build(verts, faces)
        orig, direc = make_collimated_rays(num_rays, seed=20)
        opl, alive = trace_3_jit(scene, orig, direc)
        jax.block_until_ready(opl)
        ms = bench_ms(trace_3_jit, scene, orig, direc, warmup=3, repeats=20)
        eff_mrays = (3 * num_rays / 1e6) / (ms * 1e-3)

        bf_ms, scaled = _time_bruteforce(
            lambda ch: jax.jit(lambda v, f, o, d: _trace_3bounce_bf(v, f, o, d, ch)),
            n_faces,
            num_rays,
            orig,
            direc,
            verts,
            faces,
            work_limit=1.0e8,
        )
        bf_str, spd_str = _fmt_bf(bf_ms, scaled, ms)

        print(
            f"{n_faces:8,d} | {num_rays:9,d} | {ms:13.3f} | "
            f"{ms / 3.0:15.3f} | {eff_mrays:11.1f} | {float(jnp.mean(alive)):7.1%} | "
            f"{bf_str:>13} | {spd_str}"
        )


def run_suite_d():
    print("\n=== Suite D1: Static-Mesh AD (jax.value_and_grad w.r.t. ray origins & directions) ===")
    print(
        f"{'Faces':>8} | {'Rays':>9} | {'Normals':<7} | {'Fwd [ms]':>9} | "
        f"{'Val+Grad [ms]':>13} | {'AD / Fwd':>8} | {'Brute VG [ms]':>13} | {'AD Speedup':>10}"
    )
    print("-" * 100)

    fwd_fn = jax.jit(_ray_loss, static_argnums=3)
    vg_fn = jax.jit(jax.value_and_grad(_ray_loss, argnums=(1, 2)), static_argnums=3)

    for target_faces, num_rays in (
        (500, 1_000),
        (2_000, 10_000),
        (10_000, 50_000),
        (100_000, 250_000),
        (500_000, 1_000_000),
    ):
        opteax.clear_cache()
        verts, faces = make_cassegrain_baffle_scene(target_faces)
        n_faces = int(faces.shape[0])
        scene = opteax.build(verts, faces)
        orig, direc = make_collimated_rays(num_rays, seed=31)
        jax.block_until_ready(scene)

        for smooth in (False, True):
            label = "smooth" if smooth else "flat"
            reps = 20 if num_rays <= 100_000 else 10
            fwd_ms = bench_ms(fwd_fn, scene, orig, direc, smooth, warmup=2, repeats=reps)
            vg_ms = bench_ms(vg_fn, scene, orig, direc, smooth, warmup=2, repeats=reps)

            bf_ms, scaled = _time_bruteforce(
                lambda ch, _s=smooth: jax.jit(
                    jax.value_and_grad(
                        lambda v, f, o, d: _bf_ray_loss(v, f, o, d, _s, ch),
                        argnums=(2, 3),
                    )
                ),
                n_faces,
                num_rays,
                orig,
                direc,
                verts,
                faces,
                work_limit=1.5e8,
            )
            bf_str, spd_str = _fmt_bf(bf_ms, scaled, vg_ms)

            print(
                f"{n_faces:8,d} | {num_rays:9,d} | {label:<7} | {fwd_ms:9.3f} | "
                f"{vg_ms:13.3f} | {vg_ms / fwd_ms:7.2f}x | {bf_str:>13} | {spd_str:>10}"
            )

    print(
        "\n=== Suite D2: Multi-Bounce (3-Bounce) Optical Path AD (w.r.t. origins & directions) ==="
    )
    print(
        f"{'Faces':>8} | {'Rays':>9} | {'Fwd 3x [ms]':>11} | "
        f"{'Val+Grad 3x [ms]':>16} | {'AD / Fwd':>8} | {'Brute VG [ms]':>13} | {'AD Speedup':>10}"
    )
    print("-" * 92)

    fwd3 = jax.jit(_loss_3bounce_opteax)
    vg3 = jax.jit(jax.value_and_grad(_loss_3bounce_opteax, argnums=(1, 2)))

    for target_faces, num_rays in (
        (5_000, 10_000),
        (25_000, 50_000),
        (100_000, 200_000),
    ):
        opteax.clear_cache()
        verts, faces = make_cassegrain_baffle_scene(target_faces)
        n_faces = int(faces.shape[0])
        scene = opteax.build(verts, faces)
        orig, direc = make_collimated_rays(num_rays, seed=32)
        jax.block_until_ready(scene)

        f3_ms = bench_ms(fwd3, scene, orig, direc, warmup=2, repeats=15)
        vg3_ms = bench_ms(vg3, scene, orig, direc, warmup=2, repeats=15)

        bf_ms, scaled = _time_bruteforce(
            lambda ch: jax.jit(
                jax.value_and_grad(
                    lambda v, f, o, d: _loss_3bounce_bf(v, f, o, d, ch),
                    argnums=(2, 3),
                )
            ),
            n_faces,
            num_rays,
            orig,
            direc,
            verts,
            faces,
            work_limit=1.0e8,
        )
        bf_str, spd_str = _fmt_bf(bf_ms, scaled, vg3_ms)

        print(
            f"{n_faces:8,d} | {num_rays:9,d} | {f3_ms:11.3f} | "
            f"{vg3_ms:16.3f} | {vg3_ms / f3_ms:7.2f}x | {bf_str:>13} | {spd_str:>10}"
        )

    print(
        "\n=== Suite D3: Deforming-Mesh Shape Optimization AD (jax.value_and_grad w.r.t. vertices) ==="
    )
    print(
        f"{'Faces':>8} | {'Rays':>8} | {'Mode':<6} | {'Forward [ms]':>12} | "
        f"{'Val+Grad [ms]':>13} | {'AD / Fwd':>8} | {'Brute VG [ms]':>13} | {'AD Speedup':>10}"
    )
    print("-" * 98)

    fwd_b = jax.jit(_loss_build)
    vg_b = jax.jit(jax.value_and_grad(_loss_build, argnums=0))
    fwd_r = jax.jit(_loss_refit)
    vg_r = jax.jit(jax.value_and_grad(_loss_refit, argnums=0, has_aux=True))

    for target_faces, num_rays in (
        (2_000, 10_000),
        (10_000, 50_000),
        (50_000, 100_000),
        (200_000, 250_000),
    ):
        opteax.clear_cache()
        verts, faces = make_cassegrain_baffle_scene(target_faces)
        orig, direc = make_collimated_rays(num_rays, seed=30)
        n_faces = int(faces.shape[0])

        # Time brute-force value_and_grad w.r.t. vertices once for this (faces, rays) pair.
        bf_ms, scaled = _time_bruteforce(
            lambda ch: jax.jit(
                jax.value_and_grad(
                    lambda v, f, o, d: _bf_ray_loss(v, f, o, d, True, ch),
                    argnums=0,
                )
            ),
            n_faces,
            num_rays,
            orig,
            direc,
            verts,
            faces,
            work_limit=1.5e8,
        )

        fwd_b_ms = bench_ms(fwd_b, verts, faces, orig, direc, warmup=2, repeats=15)
        vg_b_ms = bench_ms(vg_b, verts, faces, orig, direc, warmup=2, repeats=15)
        bf_str_b, spd_str_b = _fmt_bf(bf_ms, scaled, vg_b_ms)
        print(
            f"{n_faces:8,d} | {num_rays:8,d} | {'build':<6} | {fwd_b_ms:12.3f} | "
            f"{vg_b_ms:13.3f} | {vg_b_ms / fwd_b_ms:7.2f}x | {bf_str_b:>13} | {spd_str_b:>10}"
        )

        sc_cur = opteax.build(verts, faces, allow_update=True)
        jax.block_until_ready(sc_cur)
        for _ in range(2):
            val, sc_cur = fwd_r(verts, sc_cur, orig, direc)
            jax.block_until_ready(val)
        t0 = time.perf_counter()
        for _ in range(15):
            val, sc_cur = fwd_r(verts, sc_cur, orig, direc)
            jax.block_until_ready(val)
        fwd_r_ms = (time.perf_counter() - t0) * 1e3 / 15

        for _ in range(2):
            (val, sc_cur), g = vg_r(verts, sc_cur, orig, direc)
            jax.block_until_ready(g)
        rebuilds_before = opteax.rebuild_count()
        t0 = time.perf_counter()
        for _ in range(15):
            (val, sc_cur), g = vg_r(verts, sc_cur, orig, direc)
            jax.block_until_ready(g)
        vg_r_ms = (time.perf_counter() - t0) * 1e3 / 15
        assert opteax.rebuild_count() == rebuilds_before
        bf_str_r, spd_str_r = _fmt_bf(bf_ms, scaled, vg_r_ms)
        print(
            f"{n_faces:8,d} | {num_rays:8,d} | {'refit':<6} | {fwd_r_ms:12.3f} | "
            f"{vg_r_ms:13.3f} | {vg_r_ms / fwd_r_ms:7.2f}x | {bf_str_r:>13} | {spd_str_r:>10}"
        )


def main():
    dev = jax.devices()[0]
    print(f"Device: {dev} ({dev.device_kind})")
    run_suite_a()
    run_suite_b()
    run_suite_c()
    run_suite_d()


if __name__ == "__main__":
    main()
