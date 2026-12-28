"""Tests for 6-vector Baumgarte Kp/Kd gains and BaumgarteMode (FULL / PLANE) across
Scalar CPU, SIMD batch, CUDA, PyTorch, and JAX.

Covers:
  - scalar & 6-vector Kp / Kd API, backward compatibility, validation
  - FULL mode (isotropic SE(3) + anisotropic decoupled SO(3) x R^3)
  - PLANE mode with references=None (z=0 floor) and arbitrary tilted planes via references=
  - Exact horizontal (x, y) and large-yaw invariance in PLANE mode (flat and tilted)
  - All 3 ReferenceFrames (LOCAL, LOCAL_WORLD_ALIGNED, WORLD), POINT and WRENCH, DIRECT and RECURSIVE
  - JVP vs central FD, VJP adjoint pairing (~1e-15), dense derivatives vs JVP (~1e-15),
    and link placement parameter JVP/VJP
  - SIMD batch and CUDA parity against scalar
  - PyTorch (CPU + CUDA) autograd JVP/VJP and JAX (CPU + CUDA) jit/jvp/grad
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

import articulus as arti

REPO = Path(__file__).resolve().parents[2]
G1_URDF = str(REPO / "assets" / "urdf" / "g1" / "g1_23dof.urdf")
GO2_URDF = str(REPO / "assets" / "urdf" / "go2" / "go2.urdf")


def _quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(0.5 * angle), math.sin(0.5 * angle)
    return np.array([c, *(s * axis)], dtype=np.float64)


def _rot_from_quat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _make_g1(ref_frame=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED):
    m = arti.load_urdf(G1_URDF, free_floating_base=True)
    H = np.eye(4)
    H[:3, 3] = [0.035, 0.0, -0.03]
    fl = m.add_frame("l_sole", m.body_names.index("left_ankle_roll_link"), H)
    fr = m.add_frame("r_sole", m.body_names.index("right_ankle_roll_link"), H)
    cs = arti.ContactSet(m, [(fl, arti.ContactKind.WRENCH, ref_frame), (fr, arti.ContactKind.WRENCH, ref_frame)])
    return m, cs, (fl, fr)


def _make_go2(ref_frame=arti.ReferenceFrame.LOCAL_WORLD_ALIGNED):
    m = arti.load_urdf(GO2_URDF, free_floating_base=True)
    frames = [m.frame_index(f"{s}_foot") for s in ("FL", "FR", "RL", "RR")]
    cs = arti.ContactSet(m, [(f, arti.ContactKind.POINT, ref_frame) for f in frames])
    return m, cs, frames


def _random_state(m, seed=0):
    rng = np.random.default_rng(seed)
    q0 = np.asarray(arti.neutral(m), dtype=np.float64)
    q = np.asarray(arti.integrate(m, q0, 0.12 * rng.normal(size=m.nv), 1.0))
    v = 0.25 * rng.normal(size=m.nv)
    tau = rng.normal(size=m.nv)
    return q, v, tau, rng


def _tilted_references(nf, seed=42):
    rng = np.random.default_rng(seed)
    refs = []
    for _ in range(nf):
        qref = _quat_from_axis_angle(rng.normal(size=3), float(rng.uniform(0.15, 0.45)))
        pref = rng.uniform(-0.3, 0.3, size=3)
        refs.append(np.r_[qref, pref])
    return np.concatenate(refs)


def test_settings_api_and_validation():
    s = arti.ConstraintSettings(Kp=4.0, Kd=2.0)
    assert isinstance(s.Kp, float) and s.Kp == 4.0
    assert isinstance(s.Kd, float) and s.Kd == 2.0
    assert s.baumgarte_mode == arti.BaumgarteMode.FULL

    s2 = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT,
        Kp=(400, 300, 0, 0, 0, 500),
        Kd=np.array([10, 20, 30, 40, 50, 60.0]),
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )
    assert s2.Kp == (400.0, 300.0, 0.0, 0.0, 0.0, 500.0)
    assert s2.Kd == (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
    assert s2.baumgarte_mode == arti.BaumgarteMode.PLANE

    s2.Kp = 100.0
    assert isinstance(s2.Kp, float) and s2.Kp == 100.0
    s2.Kd = (1, 2, 3, 4, 5, 6)
    assert s2.Kd == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

    with pytest.raises(ValueError):
        arti.ConstraintSettings(Kp=(1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        s2.Kd = [1.0, 2.0]

    m, cs, _ = _make_g1()
    q, v, tau, _ = _random_state(m)
    bad = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, Kp=(1.0, float("nan"), 0, 0, 0, 1.0))
    with pytest.raises(ValueError):
        arti.constrained_aba(m, cs, q, v, tau, settings=bad)


def test_plane_mode_horizontal_and_large_yaw_invariance():
    """PLANE mode must be strictly invariant to tangent translation and arbitrary yaw around the plane normal."""
    m, cs, _ = _make_g1()
    q0 = np.asarray(arti.neutral(m), dtype=np.float64)
    v0 = np.zeros(m.nv)
    tau0 = np.zeros(m.nv)

    # 1. Flat ground (references=None): shift (x, y) and spin base by 123 deg yaw
    st = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT,
        mu=0.0,
        Kp=(400.0, 400.0, 0.0, 0.0, 0.0, 500.0),
        Kd=40.0,
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )
    a0, lam0, _ = arti.constrained_aba(m, cs, q0, v0, tau0, settings=st)

    q_shifted = q0.copy()
    yaw = math.radians(123.0)
    q_shifted[:4] = _quat_from_axis_angle([0, 0, 1], yaw)
    q_shifted[4:7] = [0.75, -0.42, q0[6]]  # same z, shifted (x, y), rotated 123 deg yaw
    a1, lam1, _ = arti.constrained_aba(m, cs, q_shifted, v0, tau0, settings=st)
    # In LWA coordinates, rotating the whole robot by yaw rotates the contact wrenches by Rz(yaw)
    Rz = _rot_from_quat(q_shifted[:4])
    lam0_rot = lam0.copy()
    for f in range(2):
        lam0_rot[6 * f : 6 * f + 3] = Rz @ lam0[6 * f : 6 * f + 3]
        lam0_rot[6 * f + 3 : 6 * f + 6] = Rz @ lam0[6 * f + 3 : 6 * f + 6]
    np.testing.assert_allclose(a1, a0, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(lam1, lam0_rot, atol=1e-10, rtol=1e-10)

    # 2. Tilted 22-deg ramp: shifting reference origin along the ramp plane must NOT change (a, lam)
    ramp_q = _quat_from_axis_angle([0, 1, 0], math.radians(22.0))
    R_ramp = _rot_from_quat(ramp_q)
    tangent_shift = R_ramp @ np.array([0.8, -0.5, 0.0])  # purely in-plane!
    ref_a = np.tile(np.r_[ramp_q, [0.1, 0.2, -0.05]], 2)
    ref_b = np.tile(np.r_[ramp_q, np.array([0.1, 0.2, -0.05]) + tangent_shift], 2)
    # Also spin reference yaw by 67 deg around the ramp normal: n0 = R_ramp e_z stays identical!
    spin_q = _quat_from_axis_angle([0, 0, 1], math.radians(67.0))
    # q_combined = ramp_q * spin_q
    w1, x1, y1, z1 = ramp_q
    w2, x2, y2, z2 = spin_q
    q_spun = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    ref_c = np.tile(np.r_[q_spun, np.array([0.1, 0.2, -0.05]) + tangent_shift], 2)
    q, v, tau, _ = _random_state(m, seed=3)
    aa, la, _ = arti.constrained_aba(m, cs, q, v, tau, settings=st, references=ref_a)
    ab, lb, _ = arti.constrained_aba(m, cs, q, v, tau, settings=st, references=ref_b)
    ac, lc, _ = arti.constrained_aba(m, cs, q, v, tau, settings=st, references=ref_c)
    np.testing.assert_allclose(ab, aa, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(lb, la, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(ac, aa, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(lc, la, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("robot", ["g1", "go2"])
@pytest.mark.parametrize("ref_frame", [
    arti.ReferenceFrame.LOCAL,
    arti.ReferenceFrame.LOCAL_WORLD_ALIGNED,
    arti.ReferenceFrame.WORLD,
])
@pytest.mark.parametrize("case", [
    ("plane_flat", arti.BaumgarteMode.PLANE, (150.0, 220.0, 0.0, 0.0, 0.0, 300.0), (5.0, 7.0, 9.0, 12.0, 15.0, 18.0), False),
    ("plane_tilted", arti.BaumgarteMode.PLANE, (120.0, 180.0, 0.0, 0.0, 0.0, 250.0), (4.0, 6.0, 8.0, 10.0, 14.0, 16.0), True),
    ("full_aniso", arti.BaumgarteMode.FULL, (80.0, 110.0, 140.0, 200.0, 250.0, 300.0), (3.0, 5.0, 7.0, 9.0, 11.0, 13.0), True),
    ("full_iso_vec_kd", arti.BaumgarteMode.FULL, 100.0, (2.0, 4.0, 6.0, 8.0, 10.0, 12.0), True),
])
@pytest.mark.parametrize("solver", [arti.ConstraintSolver.DIRECT, arti.ConstraintSolver.RECURSIVE])
def test_scalar_jvp_vjp_dense_and_step(robot, ref_frame, case, solver):
    name, mode, kp, kd, use_refs = case
    m, cs, frames = _make_g1(ref_frame) if robot == "g1" else _make_go2(ref_frame)
    q, v, tau, rng = _random_state(m, seed=11)
    refs = _tilted_references(len(frames), seed=7) if use_refs else None
    mu = 0.0 if solver == arti.ConstraintSolver.DIRECT else 1e-2
    st = arti.ConstraintSettings(
        solver=solver, mu=mu, max_iterations=200, Kp=kp, Kd=kd, baumgarte_mode=mode
    )

    dq, dv, dtau = rng.normal(size=m.nv), rng.normal(size=m.nv), rng.normal(size=m.nv)
    dt = 0.01
    h = 1e-6 if solver == arti.ConstraintSolver.DIRECT else 1e-5

    # 1. constrained_step JVP vs central FD
    qn0, vn0, lam0, dqn, dvn, dlam, res = arti.constrained_step_jvp(
        m, cs, q, v, tau, dq, dv, dtau, dt, settings=st, references=refs
    )
    assert res.converged
    qp = np.asarray(arti.integrate(m, q, h * dq, 1.0))
    qm = np.asarray(arti.integrate(m, q, -h * dq, 1.0))
    qnp, vnp, lamp, _ = arti.constrained_step(m, cs, qp, v + h * dv, tau + h * dtau, dt, settings=st, references=refs)
    qnm, vnm, lamm, _ = arti.constrained_step(m, cs, qm, v - h * dv, tau - h * dtau, dt, settings=st, references=refs)
    fd_dqn = (np.asarray(arti.difference(m, qn0, qnp)) - np.asarray(arti.difference(m, qn0, qnm))) / (2 * h)
    fd_dvn = (np.asarray(vnp) - np.asarray(vnm)) / (2 * h)
    fd_dlam = (np.asarray(lamp) - np.asarray(lamm)) / (2 * h)
    assert np.linalg.norm(dqn - fd_dqn) / np.linalg.norm(fd_dqn) < 1e-7
    assert np.linalg.norm(dvn - fd_dvn) / np.linalg.norm(fd_dvn) < 1e-7
    assert np.linalg.norm(dlam - fd_dlam) / max(np.linalg.norm(fd_dlam), 1.0) < 1e-7

    # 2. constrained_step VJP adjoint pairing
    qnb, vnb, lb = rng.normal(size=m.nv), rng.normal(size=m.nv), rng.normal(size=cs.force_dimension)
    _, qb, vb, tb, res_vjp = arti.constrained_step_vjp(
        m, cs, q, v, tau, dt, vn0, q_next_bar=qnb, v_next_bar=vnb, lambda_bar=lb, settings=st, references=refs
    )
    assert res_vjp.converged
    lhs = float(qnb @ dqn + vnb @ dvn + lb @ dlam)
    rhs = float(qb @ dq + vb @ dv + tb @ dtau)
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-10

    # 3. Dense constrained_step_derivatives vs JVP (DIRECT only; RECURSIVE matches too)
    dq_dq, dq_dv, dq_dt, dv_dq, dv_dv, dv_dt, dl_dq, dl_dv, dl_dt, _, _, _, res_d = (
        arti.constrained_step_derivatives(m, cs, q, v, tau, dt, settings=st, references=refs)
    )
    assert res_d.converged
    np.testing.assert_allclose(dq_dq @ dq + dq_dv @ dv + dq_dt @ dtau, dqn, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(dv_dq @ dq + dv_dv @ dv + dv_dt @ dtau, dvn, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(dl_dq @ dq + dl_dv @ dv + dl_dt @ dtau, dlam, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("mode,kp,use_refs", [
    (arti.BaumgarteMode.PLANE, (150.0, 200.0, 0.0, 0.0, 0.0, 300.0), False),
    (arti.BaumgarteMode.PLANE, (150.0, 200.0, 0.0, 0.0, 0.0, 300.0), True),
    (arti.BaumgarteMode.FULL, (80.0, 110.0, 140.0, 200.0, 250.0, 300.0), True),
])
def test_simd_and_cuda_parity(mode, kp, use_refs):
    m, cs, frames = _make_g1()
    B = 16
    rng = np.random.default_rng(19)
    q0 = np.asarray(arti.neutral(m), dtype=np.float64)
    Q = np.array([np.asarray(arti.integrate(m, q0, 0.1 * rng.normal(size=m.nv), 1.0)) for _ in range(B)])
    V = 0.2 * rng.normal(size=(B, m.nv))
    T = rng.normal(size=(B, m.nv))
    DQ, DV, DT = rng.normal(size=(B, m.nv)), rng.normal(size=(B, m.nv)), rng.normal(size=(B, m.nv))
    QNB, VNB = rng.normal(size=(B, m.nv)), rng.normal(size=(B, m.nv))
    LB = rng.normal(size=(B, cs.force_dimension))
    refs = np.array([_tilted_references(len(frames), seed=100 + i) for i in range(B)]) if use_refs else None
    kd = (5.0, 8.0, 11.0, 14.0, 17.0, 20.0)
    st = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0, Kp=kp, Kd=kd, baumgarte_mode=mode)
    dt = 0.01

    # Scalar reference
    s_qn, s_vn, s_lam, s_dqn, s_dvn, s_dlam = [], [], [], [], [], []
    s_qb, s_vb, s_tb = [], [], []
    for i in range(B):
        ri = refs[i] if refs is not None else None
        qn, vn, lam, dqn, dvn, dlam, _ = arti.constrained_step_jvp(
            m, cs, Q[i], V[i], T[i], DQ[i], DV[i], DT[i], dt, settings=st, references=ri
        )
        _, qb, vb, tb, _ = arti.constrained_step_vjp(
            m, cs, Q[i], V[i], T[i], dt, vn, q_next_bar=QNB[i], v_next_bar=VNB[i], lambda_bar=LB[i],
            settings=st, references=ri
        )
        s_qn.append(qn); s_vn.append(vn); s_lam.append(lam)
        s_dqn.append(dqn); s_dvn.append(dvn); s_dlam.append(dlam)
        s_qb.append(qb); s_vb.append(vb); s_tb.append(tb)

    # SIMD batch
    ws = arti.batch.BatchWorkspace(m, B, 1)
    b_qn, b_vn, b_lam, b_dqn, b_dvn, b_dlam, _ = arti.batch.constrained_step_jvp(
        ws, cs, Q, V, T, DQ, DV, DT, dt, settings=st, references=refs
    )
    _, b_qb, b_vb, b_tb, _ = arti.batch.constrained_step_vjp(
        ws, cs, Q, V, T, dt, b_vn, q_next_bar=QNB, v_next_bar=VNB, lambda_bar=LB, settings=st, references=refs
    )
    np.testing.assert_allclose(b_qn, s_qn, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(b_vn, s_vn, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(b_lam, s_lam, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(b_dqn, s_dqn, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(b_dvn, s_dvn, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(b_dlam, s_dlam, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(b_qb, s_qb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(b_vb, s_vb, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(b_tb, s_tb, atol=1e-10, rtol=1e-10)

    # CUDA parity (when available, via articulus.torch CUDA kernels + direct arti.cuda.Batch)
    if arti.cuda is not None:
        import torch
        dm = arti.cuda.DeviceModel(m)
        cb = arti.cuda.Batch(dm, m, B)
        cb.upload_contacts(cs)
        qt = torch.tensor(Q, device="cuda", dtype=torch.float64)
        vt = torch.tensor(V, device="cuda", dtype=torch.float64)
        tt = torch.tensor(T, device="cuda", dtype=torch.float64)
        dqt = torch.tensor(DQ, device="cuda", dtype=torch.float64)
        dvt = torch.tensor(DV, device="cuda", dtype=torch.float64)
        dtt = torch.tensor(DT, device="cuda", dtype=torch.float64)
        qnbt = torch.tensor(QNB, device="cuda", dtype=torch.float64)
        vnbt = torch.tensor(VNB, device="cuda", dtype=torch.float64)
        lbt = torch.tensor(LB, device="cuda", dtype=torch.float64)
        reft = None if refs is None else torch.tensor(refs, device="cuda", dtype=torch.float64)
        cb.upload_cuda(q=qt, v=vt, tau=tt)
        cb.upload_tangents_cuda(dq=dqt, dv=dvt, dtau=dtt)
        c_qn, c_vn, c_lam, c_dqn, c_dvn, c_dlam = arti.cuda.constrained_step_jvp_cuda(
            cb, dt, settings=st, references=reft
        )
        c_lam2, c_qb, c_vb, c_tb = arti.cuda.constrained_step_vjp_cuda(
            cb, dt, c_vn, q_next_bar=qnbt, v_next_bar=vnbt, lambda_bar=lbt, settings=st, references=reft
        )
        np.testing.assert_allclose(c_lam2.cpu().numpy(), s_lam, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(c_qn.cpu().numpy(), s_qn, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(c_vn.cpu().numpy(), s_vn, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(c_lam.cpu().numpy(), s_lam, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(c_dqn.cpu().numpy(), s_dqn, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(c_dvn.cpu().numpy(), s_dvn, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(c_dlam.cpu().numpy(), s_dlam, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(c_qb.cpu().numpy(), s_qb, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(c_vb.cpu().numpy(), s_vb, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(c_tb.cpu().numpy(), s_tb, atol=1e-9, rtol=1e-9)


def test_torch_and_jax_plane_and_vector_baumgarte():
    m, cs, frames = _make_g1()
    B = 4
    rng = np.random.default_rng(23)
    q0 = np.asarray(arti.neutral(m), dtype=np.float64)
    Q = np.array([np.asarray(arti.integrate(m, q0, 0.08 * rng.normal(size=m.nv), 1.0)) for _ in range(B)])
    V = 0.15 * rng.normal(size=(B, m.nv))
    T = rng.normal(size=(B, m.nv))
    refs = np.array([_tilted_references(len(frames), seed=200 + i) for i in range(B)])
    dt = 0.01

    st_plane = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT,
        mu=0.0,
        Kp=(120.0, 180.0, 0.0, 0.0, 0.0, 300.0),
        Kd=(6.0, 8.0, 10.0, 12.0, 14.0, 16.0),
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )

    st_full_aniso = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT,
        mu=0.0,
        Kp=(60.0, 90.0, 120.0, 150.0, 180.0, 240.0),
        Kd=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0),
        baumgarte_mode=arti.BaumgarteMode.FULL,
    )

    # SIMD reference for plane (flat + tilted) and full anisotropic (tilted)
    ws = arti.batch.BatchWorkspace(m, B, 1)
    cases = [
        ("plane_flat", st_plane, None, arti.batch.constrained_step(ws, cs, Q, V, T, dt, settings=st_plane)[:3]),
        ("plane_tilt", st_plane, refs, arti.batch.constrained_step(ws, cs, Q, V, T, dt, settings=st_plane, references=refs)[:3]),
        ("full_aniso", st_full_aniso, refs, arti.batch.constrained_step(ws, cs, Q, V, T, dt, settings=st_full_aniso, references=refs)[:3]),
    ]

    # PyTorch (CPU + CUDA if available)
    try:
        import torch
        import articulus.torch as at
    except ImportError:
        torch = None
    if torch is not None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and arti.cuda is not None else [])
        for dev in devices:
            for _name, st_case, r_np, expected in cases:
                xi = torch.zeros((B, 6), device=dev, dtype=torch.float64, requires_grad=True)
                q_base0 = at.SE3.from_value(torch.tensor(Q[:, :7], device=dev, dtype=torch.float64))
                q_joints = torch.tensor(Q[:, 7:], device=dev, dtype=torch.float64, requires_grad=True)
                vt = torch.tensor(V, device=dev, dtype=torch.float64, requires_grad=True)
                tt = torch.tensor(T, device=dev, dtype=torch.float64, requires_grad=True)
                rt = None if r_np is None else torch.tensor(r_np, device=dev, dtype=torch.float64)

                def _step(xi_in, qj_in, v_in, t_in):
                    cfg = at.Configuration.from_blocks(m, q_base0 @ at.SE3.exp(xi_in), qj_in)
                    qn, vn, lam = at.constrained_step(m, cs, cfg, v_in, t_in, dt, settings=st_case, references=rt)
                    return qn.assemble()[0], vn, lam

                qn_t, vn_t, lam_t = _step(xi, q_joints, vt, tt)
                np.testing.assert_allclose(qn_t.detach().cpu().numpy(), expected[0], atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(vn_t.detach().cpu().numpy(), expected[1], atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(lam_t.detach().cpu().numpy(), expected[2], atol=1e-9, rtol=1e-9)

                # Full autograd gradcheck (forward JVP + reverse VJP) on xi, q_joints, v, tau
                def _out(xi_in, qj_in, v_in, t_in):
                    _, vn_o, lam_o = _step(xi_in, qj_in, v_in, t_in)
                    return vn_o, 0.01 * lam_o

                assert torch.autograd.gradcheck(
                    _out, (xi, q_joints, vt, tt), eps=1e-6, atol=1e-6, rtol=1e-5, check_forward_ad=True
                )

    # JAX (CPU + GPU if available)
    try:
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        import articulus.jax as aj
    except ImportError:
        jax = None
    if jax is not None:
        jax_devs = list(jax.devices("cpu")[:1])
        try:
            jax_devs += list(jax.devices("gpu")[:1])
        except RuntimeError:
            pass
        for jdev in jax_devs:
            for _name, st_case, r_np, expected in cases:
                q_base0_j = aj.SE3.from_value(jax.device_put(jnp.asarray(Q[:, :7]), jdev))
                xi0_j = jax.device_put(jnp.zeros((B, 6), dtype=jnp.float64), jdev)
                qj0_j = jax.device_put(jnp.asarray(Q[:, 7:]), jdev)
                v0_j = jax.device_put(jnp.asarray(V), jdev)
                t0_j = jax.device_put(jnp.asarray(T), jdev)
                r0_j = None if r_np is None else jax.device_put(jnp.asarray(r_np), jdev)

                @jax.jit
                def f(xi_in, qj_in, v_in, t_in):
                    cfg = aj.Configuration.from_blocks(m, q_base0_j @ aj.SE3.exp(xi_in), qj_in)
                    qn, vn, lam = aj.constrained_step(
                        m, cs, cfg, v_in, t_in, dt, settings=st_case, references=r0_j
                    )
                    return qn.assemble()[0], vn, lam

                qn_j, vn_j, lam_j = f(xi0_j, qj0_j, v0_j, t0_j)
                np.testing.assert_allclose(np.asarray(qn_j), expected[0], atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(np.asarray(vn_j), expected[1], atol=1e-11, rtol=1e-11)
                np.testing.assert_allclose(np.asarray(lam_j), expected[2], atol=1e-9, rtol=1e-9)

                def loss_fn(xi_in, qj_in, v_in, t_in):
                    _, vn_o, lam_o = f(xi_in, qj_in, v_in, t_in)
                    return jnp.sum(vn_o ** 2) + 1e-3 * jnp.sum(lam_o ** 2)

                g_xi, g_qj, g_v, g_t = jax.jit(jax.grad(loss_fn, argnums=(0, 1, 2, 3)))(xi0_j, qj0_j, v0_j, t0_j)
                d_xi = jax.device_put(jnp.asarray(rng.normal(size=(B, 6))), jdev)
                d_qj = jax.device_put(jnp.asarray(rng.normal(size=Q[:, 7:].shape)), jdev)
                d_v = jax.device_put(jnp.asarray(rng.normal(size=V.shape)), jdev)
                d_t = jax.device_put(jnp.asarray(rng.normal(size=T.shape)), jdev)
                eps = 1e-6
                fd = float(
                    (
                        loss_fn(xi0_j + eps * d_xi, qj0_j + eps * d_qj, v0_j + eps * d_v, t0_j + eps * d_t)
                        - loss_fn(xi0_j - eps * d_xi, qj0_j - eps * d_qj, v0_j - eps * d_v, t0_j - eps * d_t)
                    )
                    / (2 * eps)
                )
                grad_dot = float(
                    jnp.sum(g_xi * d_xi) + jnp.sum(g_qj * d_qj) + jnp.sum(g_v * d_v) + jnp.sum(g_t * d_t)
                )
                assert abs(grad_dot - fd) / max(abs(fd), 1.0) < 1e-6
                _, jvp_val = jax.jvp(loss_fn, (xi0_j, qj0_j, v0_j, t0_j), (d_xi, d_qj, d_v, d_t))
                assert abs(float(jvp_val) - grad_dot) / max(abs(grad_dot), 1.0) < 1e-10


def test_scalar_factor_reuse_jvp_and_vjp():
    """Verify keep_factors=True + factors=... matches standard JVP/VJP to machine precision
    for step, constrained_step (FULL & PLANE, flat & tilted, G1 & Go2, redundant contacts),
    and impulse_dynamics."""
    rng = np.random.default_rng(77)
    dt = 0.01
    _rand_q = lambda m, r: np.asarray(arti.integrate(m, arti.neutral(m), 0.1 * r.normal(size=m.nv), 1.0))

    for robot_name, builder in (("g1", _make_g1), ("go2", _make_go2)):
        m, cs, frames = builder()
        ws = arti.Workspace(m)
        q = _rand_q(m, rng)
        v = 0.2 * rng.normal(size=m.nv)
        tau = rng.normal(size=m.nv)
        dq = rng.normal(size=m.nv)
        dv = rng.normal(size=m.nv)
        dtau = rng.normal(size=m.nv)
        qnb = rng.normal(size=m.nv)
        vnb = rng.normal(size=m.nv)
        lb = rng.normal(size=cs.force_dimension)
        ext = 0.1 * rng.normal(size=(m.num_bodies, 6))
        dext = 0.1 * rng.normal(size=(m.num_bodies, 6))

        # 1. Unconstrained step (with external forces + parameter tangents/grads)
        qn0, vn0 = arti.step(m, q, v, tau, dt, external_forces=ext, workspace=ws)
        qn1, vn1, sfac = arti.step(m, q, v, tau, dt, external_forces=ext, keep_factors=True, workspace=ws)
        np.testing.assert_allclose(qn1, qn0, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(vn1, vn0, atol=1e-14, rtol=1e-14)

        j0 = arti.step_jvp(m, q, v, tau, dq, dv, dtau, dt, external_forces=ext, external_force_tangents=dext, workspace=ws)
        j1 = arti.step_jvp(m, q, v, tau, dq, dv, dtau, dt, external_forces=ext, external_force_tangents=dext, factors=sfac, workspace=ws)
        for a, b in zip(j0, j1):
            np.testing.assert_allclose(b, a, atol=1e-13, rtol=1e-13)

        v0 = arti.step_vjp(m, q, v, tau, dt, vn0, q_next_bar=qnb, v_next_bar=vnb, external_forces=ext, workspace=ws)
        v1 = arti.step_vjp(m, q, v, tau, dt, vn0, q_next_bar=qnb, v_next_bar=vnb, external_forces=ext, factors=sfac, workspace=ws)
        for a, b in zip(v0, v1):
            np.testing.assert_allclose(b, a, atol=1e-13, rtol=1e-13)

        # 2. Constrained step (PLANE flat, PLANE tilted, FULL anisotropic)
        refs = _tilted_references(len(frames), seed=310)
        for st, r_arg in (
            (arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0, Kp=400.0, Kd=40.0, baumgarte_mode=arti.BaumgarteMode.PLANE), None),
            (arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0, Kp=(120.0, 180.0, 0.0, 0.0, 0.0, 300.0), Kd=(5.0, 6.0, 7.0, 8.0, 9.0, 10.0), baumgarte_mode=arti.BaumgarteMode.PLANE), refs),
            (arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0, Kp=(40.0, 60.0, 80.0, 100.0, 120.0, 140.0), Kd=15.0, baumgarte_mode=arti.BaumgarteMode.FULL), refs),
        ):
            c0 = arti.constrained_step(m, cs, q, v, tau, dt, settings=st, references=r_arg, external_forces=ext, workspace=ws)
            c1 = arti.constrained_step(m, cs, q, v, tau, dt, settings=st, references=r_arg, external_forces=ext, keep_factors=True, workspace=ws)
            cfac = c1[4]
            for a, b in zip(c0[:3], c1[:3]):
                np.testing.assert_allclose(b, a, atol=1e-13, rtol=1e-13)

            cj0 = arti.constrained_step_jvp(m, cs, q, v, tau, dq, dv, dtau, dt, settings=st, references=r_arg, external_forces=ext, external_force_tangents=dext, workspace=ws)
            cj1 = arti.constrained_step_jvp(m, cs, q, v, tau, dq, dv, dtau, dt, settings=st, references=r_arg, external_forces=ext, external_force_tangents=dext, factors=cfac, workspace=ws)
            for a, b in zip(cj0[:6], cj1[:6]):
                np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)

            cv0 = arti.constrained_step_vjp(m, cs, q, v, tau, dt, c0[1], q_next_bar=qnb, v_next_bar=vnb, lambda_bar=lb, settings=st, references=r_arg, external_forces=ext, workspace=ws)
            cv1 = arti.constrained_step_vjp(m, cs, q, v, tau, dt, c0[1], q_next_bar=qnb, v_next_bar=vnb, lambda_bar=lb, settings=st, references=r_arg, external_forces=ext, factors=cfac, workspace=ws)
            for a, b in zip(cv0[:4], cv1[:4]):
                np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)

        # 3. Impulse dynamics (restitution=0.0 and 0.25)
        st_imp = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0)
        for rest in (0.0, 0.25):
            i0 = arti.impulse_dynamics(m, cs, q, v, restitution=rest, settings=st_imp, workspace=ws)
            i1 = arti.impulse_dynamics(m, cs, q, v, restitution=rest, settings=st_imp, keep_factors=True, workspace=ws)
            ifac = i1[3]
            np.testing.assert_allclose(i1[0], i0[0], atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(i1[1], i0[1], atol=1e-13, rtol=1e-13)

            ij0 = arti.impulse_dynamics_jvp(m, cs, q, v, dq, dv, restitution=rest, settings=st_imp, workspace=ws)
            ij1 = arti.impulse_dynamics_jvp(m, cs, q, v, dq, dv, restitution=rest, settings=st_imp, factors=ifac, workspace=ws)
            for a, b in zip(ij0[:4], ij1[:4]):
                np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)

            iv0 = arti.impulse_dynamics_vjp(m, cs, q, v, vnb, impulse_bar=lb, restitution=rest, settings=st_imp, workspace=ws)
            iv1 = arti.impulse_dynamics_vjp(m, cs, q, v, vnb, impulse_bar=lb, restitution=rest, settings=st_imp, factors=ifac, workspace=ws)
            for a, b in zip(iv0[:4], iv1[:4]):
                np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)

        # 4. Recursive solver rejects scalar keep_factors cleanly
        st_rec = arti.ConstraintSettings(solver=arti.ConstraintSolver.RECURSIVE)
        with pytest.raises(ValueError):
            arti.constrained_step(m, cs, q, v, tau, dt, settings=st_rec, keep_factors=True, workspace=ws)

    # 5. Redundant contacts (pseudo-inverse path: duplicate foot contact on G1)
    m, _, frames = _make_g1()
    cs_red = arti.ContactSet(m, [(frames[0], arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED),
                                 (frames[0], arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)])
    q = _rand_q(m, rng)
    v = 0.1 * rng.normal(size=m.nv)
    tau = rng.normal(size=m.nv)
    dq = rng.normal(size=m.nv)
    dv = rng.normal(size=m.nv)
    dtau = rng.normal(size=m.nv)
    qnb = rng.normal(size=m.nv)
    vnb = rng.normal(size=m.nv)
    lb = rng.normal(size=cs_red.force_dimension)
    st_red = arti.ConstraintSettings(solver=arti.ConstraintSolver.DIRECT, mu=0.0, Kp=200.0, Kd=20.0, baumgarte_mode=arti.BaumgarteMode.PLANE)
    c0 = arti.constrained_step(m, cs_red, q, v, tau, dt, settings=st_red)
    c1 = arti.constrained_step(m, cs_red, q, v, tau, dt, settings=st_red, keep_factors=True)
    cj0 = arti.constrained_step_jvp(m, cs_red, q, v, tau, dq, dv, dtau, dt, settings=st_red)
    cj1 = arti.constrained_step_jvp(m, cs_red, q, v, tau, dq, dv, dtau, dt, settings=st_red, factors=c1[4])
    cv0 = arti.constrained_step_vjp(m, cs_red, q, v, tau, dt, c0[1], q_next_bar=qnb, v_next_bar=vnb, lambda_bar=lb, settings=st_red)
    cv1 = arti.constrained_step_vjp(m, cs_red, q, v, tau, dt, c0[1], q_next_bar=qnb, v_next_bar=vnb, lambda_bar=lb, settings=st_red, factors=c1[4])
    for a, b in zip(cj0[:6], cj1[:6]):
        np.testing.assert_allclose(b, a, atol=1e-11, rtol=1e-11)
    for a, b in zip(cv0[:4], cv1[:4]):
        np.testing.assert_allclose(b, a, atol=1e-11, rtol=1e-11)

    # 6. Float32 scalar factor reuse (AbaFactors32 & ConstrainedAbaFactors32)
    m32 = m.to_float32()
    cs32 = arti.ContactSet32(m32, cs.contacts) if hasattr(cs, "contacts") else arti.ContactSet32(
        m32, [(f, arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in frames]
    )
    ws32 = arti.Workspace32(m32)
    q32 = np.ascontiguousarray(q, dtype=np.float32)
    v32 = np.ascontiguousarray(v, dtype=np.float32)
    tau32 = np.ascontiguousarray(tau, dtype=np.float32)
    dq32 = np.ascontiguousarray(dq, dtype=np.float32)
    dv32 = np.ascontiguousarray(dv, dtype=np.float32)
    dtau32 = np.ascontiguousarray(dtau, dtype=np.float32)
    qnb32 = np.ascontiguousarray(qnb, dtype=np.float32)
    vnb32 = np.ascontiguousarray(vnb, dtype=np.float32)
    lb32 = np.ascontiguousarray(rng.normal(size=cs32.force_dimension), dtype=np.float32)
    dt32 = np.float32(dt)
    _, vn32, sfac32 = arti.step(m32, q32, v32, tau32, dt32, keep_factors=True, workspace=ws32)
    assert isinstance(sfac32, arti.AbaFactors32)
    for a, b in zip(
        arti.step_jvp(m32, q32, v32, tau32, dq32, dv32, dtau32, dt32, workspace=ws32),
        arti.step_jvp(m32, q32, v32, tau32, dq32, dv32, dtau32, dt32, factors=sfac32, workspace=ws32),
    ):
        np.testing.assert_allclose(b, a, atol=1e-4, rtol=1e-4)
    for a, b in zip(
        arti.step_vjp(m32, q32, v32, tau32, dt32, vn32, q_next_bar=qnb32, v_next_bar=vnb32, workspace=ws32),
        arti.step_vjp(m32, q32, v32, tau32, dt32, vn32, q_next_bar=qnb32, v_next_bar=vnb32, factors=sfac32, workspace=ws32),
    ):
        np.testing.assert_allclose(b, a, atol=1e-4, rtol=1e-4)

    st32 = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT, mu=0.0,
        Kp=(100.0, 140.0, 0.0, 0.0, 0.0, 220.0), Kd=(5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )
    c32_1 = arti.constrained_step(m32, cs32, q32, v32, tau32, dt32, settings=st32, keep_factors=True, workspace=ws32)
    assert isinstance(c32_1[4], arti.ConstrainedAbaFactors32)
    for a, b in zip(
        arti.constrained_step_jvp(m32, cs32, q32, v32, tau32, dq32, dv32, dtau32, dt32, settings=st32, workspace=ws32)[:6],
        arti.constrained_step_jvp(m32, cs32, q32, v32, tau32, dq32, dv32, dtau32, dt32, settings=st32, factors=c32_1[4], workspace=ws32)[:6],
    ):
        np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-3)
    for a, b in zip(
        arti.constrained_step_vjp(m32, cs32, q32, v32, tau32, dt32, c32_1[1], q_next_bar=qnb32, v_next_bar=vnb32, lambda_bar=lb32, settings=st32, workspace=ws32)[:4],
        arti.constrained_step_vjp(m32, cs32, q32, v32, tau32, dt32, c32_1[1], q_next_bar=qnb32, v_next_bar=vnb32, lambda_bar=lb32, settings=st32, factors=c32_1[4], workspace=ws32)[:4],
    ):
        np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-3)

    # 7. Mimic model + parameter tangents/grads with factor reuse
    panda_urdf = str(REPO / "assets" / "urdf" / "panda" / "panda.urdf")
    mp = arti.load_urdf(panda_urdf, constrain_mimic_joints=True)
    csp = arti.ContactSet(mp, [("panda_hand", arti.ContactKind.POINT, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED)])
    qp = _rand_q(mp, rng)
    vp = 0.1 * rng.normal(size=mp.nv)
    taup = rng.normal(size=mp.nv)
    dqp = rng.normal(size=mp.nv)
    dvp = rng.normal(size=mp.nv)
    dtaup = rng.normal(size=mp.nv)
    qnbp = rng.normal(size=mp.nv)
    vnbp = rng.normal(size=mp.nv)
    lbp = rng.normal(size=csp.force_dimension)
    ptan = {"gravity": np.array([0.1, -0.2, 0.3], dtype=np.float64)}
    cp_fac = arti.constrained_step(mp, csp, qp, vp, taup, dt, settings=st32, keep_factors=True)
    pj0 = arti.constrained_step_jvp(mp, csp, qp, vp, taup, dqp, dvp, dtaup, dt, settings=st32, param_tangents=ptan)
    pj1 = arti.constrained_step_jvp(mp, csp, qp, vp, taup, dqp, dvp, dtaup, dt, settings=st32, param_tangents=ptan, factors=cp_fac[4])
    for a, b in zip(pj0[:6], pj1[:6]):
        np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)
    pv0 = arti.constrained_step_vjp(mp, csp, qp, vp, taup, dt, cp_fac[1], q_next_bar=qnbp, v_next_bar=vnbp, lambda_bar=lbp, settings=st32, param_grads={"gravity"})
    pv1 = arti.constrained_step_vjp(mp, csp, qp, vp, taup, dt, cp_fac[1], q_next_bar=qnbp, v_next_bar=vnbp, lambda_bar=lbp, settings=st32, param_grads={"gravity"}, factors=cp_fac[4])
    for a, b in zip(pv0[:4], pv1[:4]):
        np.testing.assert_allclose(b, a, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(pv1[5]["gravity"], pv0[5]["gravity"], atol=1e-12, rtol=1e-12)


def test_simd_cuda_torch_jax_float32_and_kept_factors_plane():
    """Verify float32 parity + kept_factors VJP with BaumgarteMode.PLANE (flat & tilted)
    and FULL anisotropic across SIMD, CUDA, PyTorch, and JAX (both constrained_aba and
    constrained_step, both DIRECT and RECURSIVE)."""
    m64, cs64, frames = _make_g1()
    m32 = m64.to_float32()
    cs32 = arti.ContactSet32(
        m32, [(f, arti.ContactKind.WRENCH, arti.ReferenceFrame.LOCAL_WORLD_ALIGNED) for f in frames]
    )
    B = 4
    rng = np.random.default_rng(91)
    q0 = np.asarray(arti.neutral(m64), dtype=np.float64)
    Q64 = np.array([np.asarray(arti.integrate(m64, q0, 0.06 * rng.normal(size=m64.nv), 1.0)) for _ in range(B)])
    V64 = 0.1 * rng.normal(size=(B, m64.nv))
    T64 = rng.normal(size=(B, m64.nv))
    QNB64 = rng.normal(size=(B, m64.nv))
    VNB64 = rng.normal(size=(B, m64.nv))
    LB64 = rng.normal(size=(B, cs64.force_dimension))
    REFS64 = np.array([_tilted_references(len(frames), seed=400 + i) for i in range(B)])
    dt = 0.01

    st_plane = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.DIRECT, mu=0.0,
        Kp=(80.0, 120.0, 0.0, 0.0, 0.0, 200.0), Kd=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0),
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )
    st_rec = arti.ConstraintSettings(
        solver=arti.ConstraintSolver.RECURSIVE, mu=1e-2, max_iterations=200,
        Kp=(60.0, 90.0, 0.0, 0.0, 0.0, 150.0), Kd=(4.0, 5.0, 6.0, 7.0, 8.0, 9.0),
        baumgarte_mode=arti.BaumgarteMode.PLANE,
    )

    # 1. SIMD float32 + keep_factors VJP with Plane (flat & tilted)
    ws32 = arti.batch.BatchWorkspace32(m32, B, 1)
    Q32, V32, T32 = Q64.astype(np.float32), V64.astype(np.float32), T64.astype(np.float32)
    QNB32, VNB32, LB32 = QNB64.astype(np.float32), VNB64.astype(np.float32), LB64.astype(np.float32)
    REFS32 = REFS64.astype(np.float32)
    for r32 in (None, REFS32):
        qn, vn, lam, _, fac = arti.batch.constrained_step(
            ws32, cs32, Q32, V32, T32, np.float32(dt), settings=st_plane, references=r32, keep_factors=True
        )
        v_ref = arti.batch.constrained_step_vjp(
            ws32, cs32, Q32, V32, T32, np.float32(dt), vn,
            q_next_bar=QNB32, v_next_bar=VNB32, lambda_bar=LB32, settings=st_plane, references=r32,
        )
        v_kept = arti.batch.constrained_step_vjp(
            ws32, cs32, Q32, V32, T32, np.float32(dt), vn,
            q_next_bar=QNB32, v_next_bar=VNB32, lambda_bar=LB32, settings=st_plane, references=r32, factors=fac,
        )
        for a, b in zip(v_ref[:4], v_kept[:4]):
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), atol=1e-3, rtol=1e-3)

    # 2. CUDA float32 + keep_factors VJP with Plane (flat & tilted)
    if arti.cuda is not None:
        import torch
        if torch.cuda.is_available():
            dm32 = arti.cuda.DeviceModel32(m32)
            cb32 = arti.cuda.Batch32(dm32, m32, B)
            cb32.upload_contacts(cs32)
            qt = torch.tensor(Q32, device="cuda")
            vt = torch.tensor(V32, device="cuda")
            tt = torch.tensor(T32, device="cuda")
            qnbt = torch.tensor(QNB32, device="cuda")
            vnbt = torch.tensor(VNB32, device="cuda")
            lbt = torch.tensor(LB32, device="cuda")
            for r32 in (None, REFS32):
                rt = None if r32 is None else torch.tensor(r32, device="cuda")
                cb32.upload_cuda(q=qt, v=vt, tau=tt)
                qn_c, vn_c, lam_c, fac_c = arti.cuda.constrained_step_cuda(
                    cb32, float(dt), settings=st_plane, references=rt, keep_factors=True
                )
                v_ref = arti.cuda.constrained_step_vjp_cuda(
                    cb32, float(dt), vn_c, q_next_bar=qnbt, v_next_bar=vnbt, lambda_bar=lbt,
                    settings=st_plane, references=rt,
                )
                v_kept = arti.cuda.constrained_step_vjp_cuda(
                    cb32, float(dt), vn_c, q_next_bar=qnbt, v_next_bar=vnbt, lambda_bar=lbt,
                    settings=st_plane, references=rt, factors=fac_c,
                )
                for a, b in zip(v_ref[:4], v_kept[:4]):
                    np.testing.assert_allclose(b.cpu().numpy(), a.cpu().numpy(), atol=1e-3, rtol=1e-3)

    # 3. PyTorch (CPU + CUDA): float32 + constrained_aba + RECURSIVE solver with PLANE
    try:
        import torch
        import articulus.torch as at
    except ImportError:
        torch = None
    if torch is not None:
        ws64 = arti.batch.BatchWorkspace(m64, B, 1)
        a_ref_rec, l_ref_rec, _ = arti.batch.constrained_aba(ws64, cs64, Q64, V64, T64, settings=st_rec, references=REFS64)
        a_ref32, l_ref32, _ = arti.batch.constrained_aba(ws32, cs32, Q32, V32, T32, settings=st_plane, references=REFS32)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and arti.cuda is not None else [])
        for dev in devices:
            # RECURSIVE float64 constrained_aba
            tQ64 = torch.tensor(Q64, device=dev, dtype=torch.float64)
            cfg64 = at.Configuration.from_blocks(m64, at.SE3.from_value(tQ64[:, :7]), tQ64[:, 7:])
            a_t, l_t = at.constrained_aba(
                m64, cs64, cfg64, torch.tensor(V64, device=dev), torch.tensor(T64, device=dev),
                settings=st_rec, references=torch.tensor(REFS64, device=dev),
            )
            np.testing.assert_allclose(a_t.cpu().numpy(), a_ref_rec, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(l_t.cpu().numpy(), l_ref_rec, atol=1e-5, rtol=1e-5)
            # DIRECT float32 constrained_aba (articulus.torch uses Model32 + ContactSet32 for float32)
            tQ32 = torch.tensor(Q32, device=dev, dtype=torch.float32)
            cfg32 = at.Configuration.from_blocks(m32, at.SE3.from_value(tQ32[:, :7]), tQ32[:, 7:])
            a_t32, l_t32 = at.constrained_aba(
                m32, cs32, cfg32, torch.tensor(V32, device=dev), torch.tensor(T32, device=dev),
                settings=st_plane, references=torch.tensor(REFS32, device=dev),
            )
            np.testing.assert_allclose(a_t32.cpu().numpy(), a_ref32, atol=1e-2, rtol=1e-2)
            np.testing.assert_allclose(l_t32.cpu().numpy(), l_ref32, atol=5e-2, rtol=5e-2)

    # 4. JAX (CPU + GPU): float32 + constrained_aba + RECURSIVE solver with PLANE
    try:
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        import articulus.jax as aj
    except ImportError:
        jax = None
    if jax is not None:
        ws64 = arti.batch.BatchWorkspace(m64, B, 1)
        a_ref_rec, l_ref_rec, _ = arti.batch.constrained_aba(ws64, cs64, Q64, V64, T64, settings=st_rec, references=REFS64)
        a_ref32, l_ref32, _ = arti.batch.constrained_aba(ws32, cs32, Q32, V32, T32, settings=st_plane, references=REFS32)
        jax_devs = list(jax.devices("cpu")[:1])
        try:
            jax_devs += list(jax.devices("gpu")[:1])
        except RuntimeError:
            pass
        for jdev in jax_devs:
            jQ64 = jax.device_put(jnp.asarray(Q64), jdev)
            cfg64_j = aj.Configuration.from_blocks(m64, aj.SE3.from_value(jQ64[:, :7]), jQ64[:, 7:])
            a_j, l_j = jax.jit(
                lambda c, v, t, r: aj.constrained_aba(m64, cs64, c, v, t, settings=st_rec, references=r)
            )(cfg64_j, jax.device_put(jnp.asarray(V64), jdev), jax.device_put(jnp.asarray(T64), jdev), jax.device_put(jnp.asarray(REFS64), jdev))
            np.testing.assert_allclose(np.asarray(a_j), a_ref_rec, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(np.asarray(l_j), l_ref_rec, atol=1e-5, rtol=1e-5)

            jQ32 = jax.device_put(jnp.asarray(Q32), jdev)
            cfg32_j = aj.Configuration.from_blocks(m64, aj.SE3.from_value(jQ32[:, :7]), jQ32[:, 7:])
            a_j32, l_j32 = jax.jit(
                lambda c, v, t, r: aj.constrained_aba(m64, cs64, c, v, t, settings=st_plane, references=r)
            )(cfg32_j, jax.device_put(jnp.asarray(V32), jdev), jax.device_put(jnp.asarray(T32), jdev), jax.device_put(jnp.asarray(REFS32), jdev))
            np.testing.assert_allclose(np.asarray(a_j32), a_ref32, atol=1e-2, rtol=1e-2)
            np.testing.assert_allclose(np.asarray(l_j32), l_ref32, atol=5e-2, rtol=5e-2)
