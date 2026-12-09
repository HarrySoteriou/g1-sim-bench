"""Read-only robot-description checker for MuJoCo.

Contracts
---------
``check(path, reference=None) -> Report``
    Loads a URDF or MJCF file with ``mujoco.MjSpec.from_file`` and runs the checks below.
    Every problem is a ``Finding(code, severity, object, value, limit, message)``.
    ``Report.exit_code`` is 1 when any finding has severity ``"error"``, else 0.

    * compile: the file compiles (a doubled URDF mesh directory is repaired for the rest of
      the checks and reported as an error);
    * base: a free joint on a child of the world body; for URDF, whether the root link was
      fused into the world because it has no joint;
    * actuators: at least one, exactly one per hinge/slide joint, each force-limited;
    * mass and inertia validity, joint limits, zero armature on actuated joints;
    * keyframes inside joint and control limits, unit free-joint quaternions;
    * meshes: hull vertex count and convexity ratio (mesh volume / convex-hull volume,
      ``scipy.spatial.ConvexHull``); MuJoCo collides with the hull, so a non-convex
      collision mesh needs a convex decomposition or primitives. With ``coacd=True`` (CLI
      ``--coacd``) and CoACD installed, each such mesh is decomposed and the part count and
      mesh volume / summed part-hull volume are reported;
    * penetration at each keyframe, foot-floor collision coverage, a 2 s settle test;
    * a diff against a reference model (DoF, total and per-body mass, joint limits,
      force limits, armature/damping/friction loss).

CLI::

    python -m simlab.robotcheck check <file> [--reference <file>] [--json out.json]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

ERROR, WARNING, INFO = "error", "warning", "info"

# MuJoCo enums as plain ints: numpy integers do not match pybind enums inside ``in (...)``.
FREE, HINGE, SLIDE = (int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_HINGE),
                      int(mujoco.mjtJoint.mjJNT_SLIDE))
TRN_JOINT, TRN_JOINTINPARENT = int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)
GEOM_MESH, GEOM_PLANE = int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_PLANE)

# Thresholds, stated once.
PENETRATION_ERROR_M = 0.015   # physics-validity gate in the plan (penetration under 1.5 cm)
PENETRATION_WARN_M = 0.005
CONVEXITY_MIN = 0.85          # mesh volume / hull volume below this counts as non-convex
HULL_VERTS_WARN = 128
TOTAL_MASS_REL_TOL = 0.01
SETTLE_SECONDS = 2.0
TINY_MASS_KG = 1e-3


@dataclass
class Finding:
    code: str
    severity: str
    object: str
    value: object = None
    limit: object = None
    message: str = ""


@dataclass
class Report:
    path: str
    findings: list[Finding] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    diff: dict | None = None

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == ERROR]

    @property
    def exit_code(self) -> int:
        return 1 if self.errors else 0

    def codes(self, severity: str | None = None) -> set[str]:
        return {f.code for f in self.findings if severity is None or f.severity == severity}

    def add(self, code, severity, obj, value=None, limit=None, message=""):
        self.findings.append(Finding(code, severity, str(obj), _plain(value), _plain(limit), message))

    def to_dict(self) -> dict:
        return {"path": self.path, "exit_code": self.exit_code, "facts": self.facts,
                "findings": [asdict(f) for f in self.findings], "diff": self.diff}

    def format(self) -> str:
        order = {ERROR: 0, WARNING: 1, INFO: 2}
        lines = [f"robotcheck {self.path}"]
        lines += [f"  {k}: {v}" for k, v in self.facts.items() if k != "mesh_stats"]
        for f in sorted(self.findings, key=lambda f: order[f.severity]):
            extra = "" if f.value is None else f" value={f.value}"
            extra += "" if f.limit is None else f" limit={f.limit}"
            lines.append(f"  [{f.severity.upper():7}] {f.code:28} {f.object}{extra}  {f.message}")
        n = {s: sum(f.severity == s for f in self.findings) for s in order}
        lines.append(f"  -> {n[ERROR]} errors, {n[WARNING]} warnings, {n[INFO]} info; exit {self.exit_code}")
        return "\n".join(lines)


def _plain(value):
    """Make numpy values JSON-friendly and rounded for reading."""
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.ndarray, list, tuple)):
        return [_plain(v) for v in value]
    return value


def coacd_available() -> bool:
    return importlib.util.find_spec("coacd") is not None


# --------------------------------------------------------------------------- loading


def _is_urdf(path: Path) -> bool:
    return path.suffix.lower() == ".urdf"


def load_spec(path: Path, report: Report | None = None) -> mujoco.MjSpec:
    """Load a spec that compiles. For a URDF whose ``<mujoco><compiler meshdir>`` doubles
    the directory already in the mesh filenames, retry with mesh paths relative to the
    URDF (the URDF convention) and record the defect as an error."""
    spec = mujoco.MjSpec.from_file(str(path))
    try:
        spec.copy().compile()
        return spec
    except ValueError as exc:
        if not (_is_urdf(path) and "Error opening file" in str(exc) and spec.meshdir):
            raise
        first = str(exc).strip().splitlines()[-1]
    repaired = mujoco.MjSpec.from_file(str(path))
    old = repaired.meshdir
    repaired.meshdir = str(path.parent.resolve()) + "/"
    repaired.copy().compile()
    if report is not None:
        report.add("compile.mesh_path", ERROR, path.name, old, None,
                   f"does not compile as shipped ({first}); mesh filenames already include the "
                   f"'{old}/' prefix that <mujoco><compiler meshdir='{old}'/> adds again. "
                   "Checked with paths relative to the URDF.")
    return repaired


def _urdf_root_link(path: Path) -> tuple[str, float] | None:
    """Return (name, mass) of the URDF root link (a link that is no joint's child)."""
    root = ET.parse(path).getroot()
    children = {j.find("child").get("link") for j in root.iter("joint") if j.find("child") is not None}
    for link in root.iter("link"):
        name = link.get("name")
        if name not in children and name != "world":
            mass = link.find("inertial/mass")
            return name, float(mass.get("value")) if mass is not None else 0.0
    return None


# --------------------------------------------------------------------------- helpers


def _name(m, objtype, i) -> str:
    return mujoco.mj_id2name(m, objtype, i) or f"#{i}"


def _actuated_joint_ids(m) -> list[int]:
    return [i for i in range(m.njnt)
            if int(m.jnt_type[i]) in (HINGE, SLIDE)]


def _collision_geoms(m) -> set[int]:
    pairs = set(m.pair_geom1.tolist()) | set(m.pair_geom2.tolist())
    return {g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g] or g in pairs}


def _floor_geom(m) -> int | None:
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 and int(m.geom_type[g]) == GEOM_PLANE:
            return g
    return None


def _can_touch(m, g1: int, g2: int) -> bool:
    for a, b in zip(m.pair_geom1, m.pair_geom2):
        if {int(a), int(b)} == {g1, g2}:
            return True
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


def _subtree_bodies(m, root: int) -> list[int]:
    return [b for b in range(m.nbody) if _is_ancestor(m, root, b)]


def _is_ancestor(m, a: int, b: int) -> bool:
    while b != 0:
        if b == a:
            return True
        b = m.body_parentid[b]
    return a == 0


def _start_state(m, d, key: int | None):
    if key is None:
        mujoco.mj_resetData(m, d)
    else:
        mujoco.mj_resetDataKeyframe(m, d, key)


def _geom_label(m, g) -> str:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    return name or f"{_name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])}/geom{g}"


def _max_penetration(m, d) -> tuple[float, str]:
    worst, label = 0.0, ""
    for c in d.contact[: d.ncon]:
        if -c.dist > worst:
            worst = -c.dist
            label = f"{_geom_label(m, c.geom[0])}|{_geom_label(m, c.geom[1])}"
    return worst, label


def _mesh_arrays(m, i) -> tuple[np.ndarray, np.ndarray]:
    v0, f0 = m.mesh_vertadr[i], m.mesh_faceadr[i]
    return (np.asarray(m.mesh_vert[v0: v0 + m.mesh_vertnum[i]], dtype=float),
            np.asarray(m.mesh_face[f0: f0 + m.mesh_facenum[i]], dtype=int))


def _volume(verts, faces) -> float:
    tri = verts[faces]
    return abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0


def coacd_fill(verts, faces, threshold=0.05) -> tuple[int, float]:
    """CoACD parts of one mesh: (part count, mesh volume / summed part-hull volume)."""
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(verts, faces), threshold=threshold, seed=0)
    return len(parts), _volume(verts, faces) / sum(ConvexHull(v).volume for v, _ in parts)


def mesh_stats(m) -> list[dict]:
    """Per-mesh vertex count, hull vertex count and convexity ratio (volume / hull volume)."""
    out = []
    for i in range(m.nmesh):
        verts, faces = _mesh_arrays(m, i)
        nv = len(verts)
        volume = _volume(verts, faces)
        try:
            hull = ConvexHull(verts)
            hull_volume, hull_verts = float(hull.volume), int(len(hull.vertices))
        except Exception:  # degenerate (flat) mesh
            hull_volume, hull_verts = 0.0, 0
        ratio = volume / hull_volume if hull_volume > 0 else float("nan")
        out.append({"mesh": _name(m, mujoco.mjtObj.mjOBJ_MESH, i), "verts": int(nv),
                    "hull_verts": hull_verts, "convexity": round(float(ratio), 4)})
    return out


def _feet(m, d) -> list[int]:
    """Leaf bodies carrying collision geoms that sit within 5 cm of the lowest such leaf."""
    collide = _collision_geoms(m)
    parents = set(m.body_parentid[1:].tolist())
    leaves = [b for b in range(1, m.nbody) if b not in parents
              and any(m.geom_bodyid[g] == b for g in collide)]
    if not leaves:
        return []
    lowest = min(d.xpos[b][2] for b in leaves)
    return [b for b in leaves if d.xpos[b][2] < lowest + 0.05]


# --------------------------------------------------------------------------- checks


def _check_base(m, path: Path, report: Report):
    free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == FREE
            and m.body_parentid[m.jnt_bodyid[j]] == 0]
    report.facts["free_joint"] = bool(free)
    if not free:
        report.add("base.no_free_joint", ERROR, "world", 0, 1,
                   "no free joint on a child of the world body: the robot is welded to the world")
    if _is_urdf(path):
        root = _urdf_root_link(path)
        if root and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root[0]) < 0:
            report.add("base.root_fused_to_world", ERROR, root[0], root[1], None,
                       "URDF root link has no joint, so MuJoCo fused it (and its mass) into the world body")


def _check_actuators(m, report: Report):
    joints = _actuated_joint_ids(m)
    if m.nu == 0:
        report.add("actuator.none", ERROR, "model", 0, len(joints), "no actuators")
        return
    per_joint: dict[int, list[int]] = {}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) in (TRN_JOINT, TRN_JOINTINPARENT):
            per_joint.setdefault(int(m.actuator_trnid[a, 0]), []).append(a)
    for j in joints:
        name = _name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        acts = per_joint.get(j, [])
        if not acts:
            report.add("actuator.missing", ERROR, name, 0, 1, "joint has no actuator")
        elif len(acts) > 1:
            report.add("actuator.duplicate", WARNING, name, len(acts), 1, "joint driven by several actuators")
        for a in acts:
            if not (m.actuator_forcelimited[a] or m.jnt_actfrclimited[j]):
                report.add("actuator.no_force_limit", ERROR, _name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a),
                           message="actuator force is unbounded")


def _check_mass_inertia(m, report: Report):
    for b in range(1, m.nbody):
        name = _name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        moving = m.body_weldid[b] != 0
        mass, inertia = float(m.body_mass[b]), np.sort(m.body_inertia[b])
        if moving and mass <= 0:
            report.add("mass.nonpositive", ERROR, name, mass, 0.0, "moving body without mass")
        elif moving and m.body_dofnum[b] and mass < TINY_MASS_KG:
            report.add("mass.tiny", WARNING, name, mass, TINY_MASS_KG, "tiny mass on a jointed body")
        if np.any(inertia < 0) or inertia[0] + inertia[1] < inertia[2] * (1 - 1e-6):
            report.add("inertia.invalid", ERROR, name, inertia, None, "violates the triangle inequality")


def _check_joints(m, report: Report):
    zero_armature = []
    actuated = {int(m.actuator_trnid[a, 0]) for a in range(m.nu)
                if int(m.actuator_trntype[a]) == TRN_JOINT}
    for j in _actuated_joint_ids(m):
        name = _name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        lo, hi = m.jnt_range[j]
        if not m.jnt_limited[j]:
            report.add("joint.unlimited", WARNING, name, message="hinge/slide without range")
        elif lo >= hi:
            report.add("joint.bad_range", ERROR, name, [lo, hi])
        if j in actuated and m.dof_armature[m.jnt_dofadr[j]] == 0:
            zero_armature.append(name)
    if zero_armature:
        report.add("joint.zero_armature", WARNING, f"{len(zero_armature)} actuated joints", 0.0, None,
                   "no reflected rotor inertia; identify it (simlab.sysid_demo) or take it from the motor data")


def _check_keyframes(m, report: Report):
    report.facts["keyframes"] = [_name(m, mujoco.mjtObj.mjOBJ_KEY, k) for k in range(m.nkey)]
    if m.nkey == 0:
        report.add("keyframe.none", WARNING, "model", message="no keyframe; qpos0 used for pose checks")
    for k in range(m.nkey):
        key = _name(m, mujoco.mjtObj.mjOBJ_KEY, k)
        qpos = m.key_qpos[k]
        for j in range(m.njnt):
            adr = m.jnt_qposadr[j]
            if int(m.jnt_type[j]) == FREE:
                norm = np.linalg.norm(qpos[adr + 3: adr + 7])
                if abs(norm - 1) > 1e-3:
                    report.add("keyframe.bad_quat", ERROR, f"{key}:{_name(m, mujoco.mjtObj.mjOBJ_JOINT, j)}", norm, 1.0)
            elif m.jnt_limited[j] and int(m.jnt_type[j]) in (HINGE, SLIDE):
                lo, hi = m.jnt_range[j]
                if not lo - 1e-6 <= qpos[adr] <= hi + 1e-6:
                    report.add("keyframe.out_of_range", ERROR, f"{key}:{_name(m, mujoco.mjtObj.mjOBJ_JOINT, j)}",
                               qpos[adr], [lo, hi])
        for a in range(m.nu):
            if m.actuator_ctrllimited[a]:
                lo, hi = m.actuator_ctrlrange[a]
                if not lo - 1e-6 <= m.key_ctrl[k, a] <= hi + 1e-6:
                    report.add("keyframe.ctrl_out_of_range", ERROR,
                               f"{key}:{_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)}", m.key_ctrl[k, a], [lo, hi])


def _check_meshes(m, report: Report, coacd: bool = False):
    collide_meshes = {int(m.geom_dataid[g]) for g in _collision_geoms(m)
                      if int(m.geom_type[g]) == GEOM_MESH}
    stats = mesh_stats(m)
    report.facts["meshes"] = len(stats)
    report.facts["collision_meshes"] = len(collide_meshes)
    report.facts["coacd_installed"] = coacd_available()
    collide_stats = [s for i, s in enumerate(stats) if i in collide_meshes]
    nonconvex = {s["mesh"]: s["convexity"] for s in collide_stats if s["convexity"] < CONVEXITY_MIN}
    large = {s["mesh"]: s["hull_verts"] for s in collide_stats if s["hull_verts"] > HULL_VERTS_WARN}
    if nonconvex:
        report.add("mesh.nonconvex_collision", WARNING, f"{len(nonconvex)} collision meshes", nonconvex,
                   CONVEXITY_MIN, "MuJoCo collides with the convex hull; needs a convex decomposition or "
                   "primitives. CoACD is " + ("installed" if coacd_available() else "NOT installed, so no "
                                               "decomposition was run"))
    if nonconvex and coacd and coacd_available():
        fill = {}
        for i, s in enumerate(stats):
            if s["mesh"] in nonconvex:
                parts, ratio = coacd_fill(*_mesh_arrays(m, i))
                fill[s["mesh"]] = {"parts": parts, "convexity": s["convexity"], "decomposed": round(float(ratio), 4)}
        report.add("mesh.coacd", INFO, f"{len(fill)} collision meshes", fill, CONVEXITY_MIN,
                   "CoACD (threshold 0.05): part count; 'decomposed' is mesh volume / summed part-hull volume")
    if large:
        report.add("mesh.large_hull", WARNING, f"{len(large)} collision meshes", large, HULL_VERTS_WARN,
                   "large hulls slow collision; simplify or set maxhullvert")
    nonconvex_visual = [s["mesh"] for i, s in enumerate(stats)
                        if i not in collide_meshes and s["convexity"] < CONVEXITY_MIN]
    if nonconvex_visual:
        report.add("mesh.nonconvex_visual", INFO, f"{len(nonconvex_visual)} visual-only meshes",
                   message="non-convex but not used for collision")
    report.facts["mesh_stats"] = stats


def _check_contacts_and_settle(m, report: Report):
    d = mujoco.MjData(m)
    keys = list(range(m.nkey)) or [None]
    for k in keys:
        _start_state(m, d, k)
        mujoco.mj_forward(m, d)
        depth, pair = _max_penetration(m, d)
        label = "qpos0" if k is None else _name(m, mujoco.mjtObj.mjOBJ_KEY, k)
        if depth > PENETRATION_ERROR_M:
            report.add("keyframe.penetration", ERROR, f"{label}:{pair}", depth, PENETRATION_ERROR_M)
        elif depth > PENETRATION_WARN_M:
            report.add("keyframe.penetration", WARNING, f"{label}:{pair}", depth, PENETRATION_WARN_M)

    floor = _floor_geom(m)
    _start_state(m, d, keys[0])
    mujoco.mj_forward(m, d)
    if floor is None:
        report.add("floor.absent", WARNING, "world", message="no floor plane; foot coverage not checked")
    else:
        feet = _feet(m, d)
        report.facts["feet"] = [_name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in feet]
        if not feet:
            report.add("floor.no_feet", ERROR, "model", message="no leaf body with collision geoms")
        for b in feet:
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in _subtree_bodies(m, b)]
            if not any(_can_touch(m, g, floor) for g in geoms):
                report.add("floor.foot_uncovered", ERROR, _name(m, mujoco.mjtObj.mjOBJ_BODY, b),
                           message="no geom of this foot can collide with the floor")

    # Settle: hold the first keyframe's controls for 2 s. Divergence, MuJoCo warnings and
    # penetration while resting (last 0.25 s) are errors; the peak during the 2 s, which
    # includes impacts if the robot falls, is reported as a warning.
    _start_state(m, d, keys[0])
    nstep = int(round(SETTLE_SECONDS / m.opt.timestep))
    rest_from = nstep - int(round(0.25 / m.opt.timestep))
    peak, peak_pair, rest, rest_pair = 0.0, "", 0.0, ""
    z0 = float(d.qpos[2]) if report.facts.get("free_joint") else None
    for step in range(nstep):
        mujoco.mj_step(m, d)
        depth, pair = _max_penetration(m, d)
        if depth > peak:
            peak, peak_pair = depth, pair
        if step >= rest_from and depth > rest:
            rest, rest_pair = depth, pair
        if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
            break
    warnings = {mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(d.warning) if w.number}
    finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
    report.facts["settle"] = {"seconds": SETTLE_SECONDS, "finite": finite, "mj_warnings": warnings,
                              "peak_penetration_m": round(peak, 5), "peak_pair": peak_pair,
                              "resting_penetration_m": round(rest, 5), "resting_pair": rest_pair,
                              "base_z_start": z0, "base_z_end": float(d.qpos[2]) if z0 is not None else None}
    if not finite or warnings:
        report.add("settle.unstable", ERROR, "model", warnings or "non-finite state", None,
                   "simulation diverged or raised MuJoCo warnings within 2 s")
    if rest > PENETRATION_ERROR_M:
        report.add("settle.resting_penetration", ERROR, rest_pair, rest, PENETRATION_ERROR_M)
    if peak > PENETRATION_ERROR_M:
        report.add("settle.peak_penetration", WARNING, peak_pair, peak, PENETRATION_ERROR_M,
                   "transient (e.g. an impact while falling); soften or stiffen that contact's solref")


# --------------------------------------------------------------------------- diff


def _joint_table(m) -> dict[str, dict]:
    table = {}
    act_force = {}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) == TRN_JOINT and m.actuator_forcelimited[a]:
            act_force[int(m.actuator_trnid[a, 0])] = m.actuator_forcerange[a].tolist()
    for j in _actuated_joint_ids(m):
        dof = m.jnt_dofadr[j]
        force = act_force.get(j, m.jnt_actfrcrange[j].tolist() if m.jnt_actfrclimited[j] else None)
        table[_name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = {
            "range": m.jnt_range[j].tolist() if m.jnt_limited[j] else None, "force": force,
            "armature": float(m.dof_armature[dof]), "damping": float(m.dof_damping[dof]),
            "frictionloss": float(m.dof_frictionloss[dof])}
    return table


def diff_models(m, ref) -> dict:
    """Structured differences of ``m`` against ``ref`` (pure data, no judgement)."""
    bodies = {_name(m, mujoco.mjtObj.mjOBJ_BODY, b): float(m.body_mass[b]) for b in range(1, m.nbody)}
    rbodies = {_name(ref, mujoco.mjtObj.mjOBJ_BODY, b): float(ref.body_mass[b]) for b in range(1, ref.nbody)}
    joints, rjoints = _joint_table(m), _joint_table(ref)
    out = {
        "dof": {"nq": [m.nq, ref.nq], "nv": [m.nv, ref.nv], "nu": [m.nu, ref.nu]},
        "total_mass": [round(float(m.body_subtreemass[0]), 6), round(float(ref.body_subtreemass[0]), 6)],
        "bodies_missing": sorted(set(rbodies) - set(bodies)),
        "bodies_extra": sorted(set(bodies) - set(rbodies)),
        "body_mass_delta": {k: round(bodies[k] - rbodies[k], 6) for k in sorted(set(bodies) & set(rbodies))
                            if abs(bodies[k] - rbodies[k]) > 1e-6},
        "joints_missing": sorted(set(rjoints) - set(joints)),
        "joints_extra": sorted(set(joints) - set(rjoints)),
        "joint_range_delta": {}, "force_range": {}, "joint_dynamics": {},
    }
    for name in sorted(set(joints) & set(rjoints)):
        a, b = joints[name], rjoints[name]
        if a["range"] and b["range"] and max(abs(x - y) for x, y in zip(a["range"], b["range"])) > 1e-4:
            out["joint_range_delta"][name] = [a["range"], b["range"]]
        elif bool(a["range"]) != bool(b["range"]):
            out["joint_range_delta"][name] = [a["range"], b["range"]]
        if a["force"] != b["force"]:
            out["force_range"][name] = [a["force"], b["force"]]
        dyn = {k: [a[k], b[k]] for k in ("armature", "damping", "frictionloss") if abs(a[k] - b[k]) > 1e-9}
        if dyn:
            out["joint_dynamics"][name] = dyn
    return out


def format_diff(diff: dict) -> str:
    """Compact, human-readable rendering of ``diff_models`` output."""
    lines = [f"diff against {diff.get('reference', 'reference')} (model vs reference)"]
    lines.append("  dof: " + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in diff["dof"].items()))
    mass, rmass = diff["total_mass"]
    lines.append(f"  total mass: {mass:.3f} vs {rmass:.3f} kg ({mass - rmass:+.3f})")
    lines.append(f"  bodies missing: {diff['bodies_missing'] or 'none'}; extra: {diff['bodies_extra'] or 'none'}")
    lines.append(f"  body mass deltas (kg): {diff['body_mass_delta'] or 'none'}")
    lines.append(f"  joints missing: {diff['joints_missing'] or 'none'}; extra: {diff['joints_extra'] or 'none'}")
    for key in ("joint_range_delta", "force_range"):
        lines.append(f"  {key}: {len(diff[key])} joints")
        lines += [f"    {name}: {a} vs {b}" for name, (a, b) in diff[key].items()]
    dyn = diff["joint_dynamics"]
    fields = sorted({f for d in dyn.values() for f in d})
    lines.append(f"  joint dynamics differ on {len(dyn)} joints ({', '.join(fields) or 'none'})")
    return "\n".join(lines)


def _diff_findings(diff: dict, report: Report):
    nv, rnv = diff["dof"]["nv"]
    if nv != rnv:
        report.add("diff.dof", ERROR, "nv", nv, rnv, "degree-of-freedom count differs from the reference")
    if diff["dof"]["nu"][0] != diff["dof"]["nu"][1]:
        report.add("diff.actuators", WARNING, "nu", *diff["dof"]["nu"])
    mass, rmass = diff["total_mass"]
    if abs(mass - rmass) > TOTAL_MASS_REL_TOL * rmass:
        report.add("diff.total_mass", ERROR, "model", mass, rmass,
                   f"total mass differs by {mass - rmass:+.3f} kg (> {TOTAL_MASS_REL_TOL:.0%})")
    for name in diff["joints_missing"]:
        report.add("diff.joint_missing", ERROR, name, message="joint in reference only")
    if diff["bodies_missing"]:
        report.add("diff.bodies_missing", WARNING, ",".join(diff["bodies_missing"]))
    if diff["joint_range_delta"]:
        report.add("diff.joint_range", WARNING, f"{len(diff['joint_range_delta'])} joints",
                   sorted(diff["joint_range_delta"]))
    if diff["force_range"]:
        report.add("diff.force_range", WARNING, f"{len(diff['force_range'])} joints", sorted(diff["force_range"]))
    if diff["joint_dynamics"]:
        report.add("diff.joint_dynamics", WARNING, f"{len(diff['joint_dynamics'])} joints",
                   message="armature/damping/frictionloss differ (see diff)")


# --------------------------------------------------------------------------- entry points


def check(path, reference=None, coacd=False) -> Report:
    """Run every check on ``path``; diff against ``reference`` when given."""
    path = Path(path).expanduser()
    report = Report(str(path))
    try:
        m = load_spec(path, report).compile()
    except Exception as exc:  # noqa: BLE001 - any compile failure is the finding
        report.add("compile.failed", ERROR, path.name, message=str(exc).strip())
        return report
    report.facts.update({"nq": m.nq, "nv": m.nv, "nu": m.nu, "nbody": m.nbody,
                         "total_mass_kg": round(float(m.body_subtreemass[0]), 6),
                         "timestep": float(m.opt.timestep)})
    _check_base(m, path, report)
    _check_actuators(m, report)
    _check_mass_inertia(m, report)
    _check_joints(m, report)
    _check_keyframes(m, report)
    _check_meshes(m, report, coacd)
    _check_contacts_and_settle(m, report)
    if reference is not None:
        ref = load_spec(Path(reference).expanduser()).compile()
        report.diff = diff_models(m, ref)
        report.diff["reference"] = str(reference)
        _diff_findings(report.diff, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m simlab.robotcheck", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("check", help="check a URDF or MJCF file")
    pc.add_argument("file")
    pc.add_argument("--reference")
    pc.add_argument("--json")
    pc.add_argument("--coacd", action="store_true", help="decompose non-convex collision meshes with CoACD")
    args = parser.parse_args(argv)
    report = check(args.file, args.reference, args.coacd)
    print(report.format())
    if report.diff:
        print(format_diff(report.diff))
    if args.json:
        with Path(args.json).open("x") as output:
            json.dump(report.to_dict(), output, indent=1)
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
