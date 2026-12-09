"""Tests for simlab.robotcheck. G1 acceptance tests skip when the asset cache is missing."""

import json
from pathlib import Path

import pytest

from simlab import robotcheck

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "testdata" / "tiny_biped.xml"
CACHE = Path("~/.cache/g1-sim-bench").expanduser()
G1_URDF = CACHE / "g1_urdf-de7f712" / "g1_29dof_rev_1_0.urdf"
G1_SCENE = CACHE / "g1_menagerie-526cc49" / "scene_mjx.xml"
needs_g1 = pytest.mark.skipif(not (G1_URDF.is_file() and G1_SCENE.is_file()),
                              reason="G1 assets not cached; run python -m simlab.assets fetch g1_menagerie g1_urdf")

BROKEN_MJCF = """
<mujoco>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" range="-1 1"/>
      <joint name="spin" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge"/></actuator>
  <keyframe><key name="bad" qpos="2 0"/></keyframe>
</mujoco>
"""

# Two separated unit cubes in one mesh: volume 2, convex hull 1 x 1 x 4 = 4, ratio 0.5.
TWO_CUBES = """
<mujoco>
  <asset>
    <mesh name="two_cubes"
      vertex="0 0 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 0 1 1
              3 0 0 4 0 0 4 1 0 3 1 0 3 0 1 4 0 1 4 1 1 3 1 1"
      face="0 2 1 0 3 2 4 5 6 4 6 7 0 1 5 0 5 4 1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7
            8 10 9 8 11 10 12 13 14 12 14 15 8 9 13 8 13 12 9 10 14 9 14 13 10 11 15 10 15 14 11 8 12 11 12 15"/>
    <mesh name="cube" vertex="0 0 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 0 1 1"/>
  </asset>
  <worldbody>
    <geom type="plane" size="0 0 1"/>
    <body pos="0 0 3"><freejoint/><geom type="mesh" mesh="two_cubes"/></body>
    <body pos="0 0 6"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody>
</mujoco>
"""

TINY_URDF = """<robot name="hopper">
  <link name="base">
    <inertial><mass value="2.0"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <collision><geometry><box size="0.2 0.2 0.1"/></geometry></collision>
  </link>
  <link name="leg">
    <inertial><origin xyz="0 0 -0.15"/><mass value="0.5"/>
      <inertia ixx="0.004" ixy="0" ixz="0" iyy="0.004" iyz="0" izz="0.001"/></inertial>
    <collision><origin xyz="0 0 -0.3"/><geometry><box size="0.3 0.3 0.04"/></geometry></collision>
  </link>
  <joint name="leg_joint" type="revolute">
    <parent link="base"/><child link="leg"/><origin xyz="0 0 -0.05"/><axis xyz="0 1 0"/>
    <limit lower="-0.5" upper="0.5" effort="20" velocity="5"/>
  </joint>
</robot>
"""


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_tiny_biped_passes():
    report = robotcheck.check(TINY)
    assert report.exit_code == 0, report.format()
    assert report.facts["feet"] == ["left_foot", "right_foot"]
    assert report.facts["settle"]["finite"]


def test_broken_mjcf_reports_each_problem(tmp_path):
    report = robotcheck.check(_write(tmp_path, "broken.xml", BROKEN_MJCF))
    assert report.exit_code == 1
    codes = report.codes()
    assert {"base.no_free_joint", "actuator.missing", "actuator.no_force_limit",
            "keyframe.out_of_range", "joint.unlimited", "floor.absent"} <= codes
    assert report.codes("error") >= {"base.no_free_joint", "actuator.missing", "keyframe.out_of_range"}


def test_uncompilable_file_is_an_error(tmp_path):
    report = robotcheck.check(_write(tmp_path, "bad.xml", "<mujoco><worldbody><geom/></worldbody>"))
    assert report.codes("error") == {"compile.failed"}


def test_mesh_convexity_ratio_and_coacd_note():
    import mujoco
    stats = {s["mesh"]: s for s in robotcheck.mesh_stats(mujoco.MjModel.from_xml_string(TWO_CUBES))}
    assert stats["two_cubes"]["convexity"] == pytest.approx(0.5, abs=1e-3)
    assert stats["cube"]["convexity"] == pytest.approx(1.0, abs=1e-3)


def test_nonconvex_collision_mesh_is_flagged(tmp_path):
    report = robotcheck.check(_write(tmp_path, "cubes.xml", TWO_CUBES))
    finding = next(f for f in report.findings if f.code == "mesh.nonconvex_collision")
    assert finding.value == {"two_cubes": 0.5}
    expected = "installed" if robotcheck.coacd_available() else "NOT installed"
    assert expected in finding.message


@pytest.mark.skipif(not robotcheck.coacd_available(), reason="CoACD not installed")
def test_coacd_splits_two_cubes_into_two_filled_parts(tmp_path):
    report = robotcheck.check(_write(tmp_path, "cubes.xml", TWO_CUBES), coacd=True)
    finding = next(f for f in report.findings if f.code == "mesh.coacd")
    assert finding.value["two_cubes"]["parts"] == 2
    assert finding.value["two_cubes"]["decomposed"] == pytest.approx(1.0, abs=0.02)
    assert "mesh.coacd" not in robotcheck.check(_write(tmp_path, "again.xml", TWO_CUBES)).codes()


def _fake_coacd(monkeypatch):
    """A stand-in CoACD that returns one part: a cube with edge 2 (hull volume 8)."""
    import sys
    import types

    import numpy as np

    cube = np.array([[x, y, z] for x in (0, 2) for y in (0, 2) for z in (0, 2)], float)
    fake = types.SimpleNamespace(Mesh=lambda v, f: (v, f), set_log_level=lambda level: None,
                                 run_coacd=lambda mesh, **kw: [(cube, None)])
    monkeypatch.setitem(sys.modules, "coacd", fake)
    monkeypatch.setattr(robotcheck, "coacd_available", lambda: True)


def test_coacd_ratio_is_mesh_volume_over_part_hulls(monkeypatch, tmp_path):
    import mujoco

    _fake_coacd(monkeypatch)
    m = mujoco.MjModel.from_xml_string(TWO_CUBES)
    two_cubes = robotcheck._mesh_arrays(m, m.mesh("two_cubes").id)
    # Volume 2 inside part hulls of volume 8: the ratio is 0.25, never above 1.
    assert robotcheck.coacd_fill(*two_cubes) == (1, pytest.approx(0.25))


def test_cli_coacd_flag_reaches_the_check(monkeypatch, tmp_path):
    _fake_coacd(monkeypatch)
    path = _write(tmp_path, "cubes.xml", TWO_CUBES)
    for flag, expected in ((["--coacd"], True), ([], False)):
        out = tmp_path / f"report{len(flag)}.json"
        robotcheck.main(["check", str(path), *flag, "--json", str(out)])
        codes = {f["code"] for f in json.loads(out.read_text())["findings"]}
        assert ("mesh.coacd" in codes) == expected


def test_urdf_root_fused_to_world(tmp_path):
    urdf = _write(tmp_path, "hopper.urdf", TINY_URDF)
    raw = robotcheck.check(urdf)
    assert {"base.no_free_joint", "base.root_fused_to_world", "actuator.none"} <= raw.codes("error")
    fused = next(f for f in raw.findings if f.code == "base.root_fused_to_world")
    assert fused.object == "base" and fused.value == 2.0


def test_cli_json_output(tmp_path):
    out = tmp_path / "r.json"
    assert robotcheck.main(["check", str(TINY), "--json", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["exit_code"] == 0 and data["facts"]["nu"] == 8
    with pytest.raises(FileExistsError):
        robotcheck.main(["check", str(TINY), "--json", str(out)])
    assert json.loads(out.read_text()) == data


@needs_g1
def test_g1_raw_urdf_fails_with_expected_findings():
    report = robotcheck.check(G1_URDF, reference=G1_SCENE)
    assert report.exit_code == 1
    assert {"base.no_free_joint", "actuator.none", "diff.total_mass",
            "base.root_fused_to_world", "compile.mesh_path"} <= report.codes("error")
    mass, ref_mass = report.diff["total_mass"]
    fused = next(f for f in report.findings if f.code == "base.root_fused_to_world")
    # The missing mass is the fused pelvis plus a 1 g difference on torso_link.
    assert fused.object == "pelvis" and fused.value == pytest.approx(3.813)
    assert ref_mass - mass == pytest.approx(3.813 + 0.001, abs=1e-6)
    assert report.diff["bodies_missing"] == ["pelvis"]


@needs_g1
def test_g1_menagerie_scene_passes():
    report = robotcheck.check(G1_SCENE)
    assert report.exit_code == 0, report.format()
