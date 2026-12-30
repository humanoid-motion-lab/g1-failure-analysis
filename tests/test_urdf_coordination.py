"""A07 stage-1b helpers on synthetic inputs (SYNTHETIC_FIXTURE)."""

import json
from pathlib import Path

import numpy as np

from g1_failure.graph import urdf_coordination as uc
from g1_failure.validation import validate

ROOT = Path(__file__).parents[1]

# SYNTHETIC_FIXTURE: a two-leg toy URDF with the G1 naming and axes
URDF = """<robot name="toy">
  <link name="pelvis"/>
  <link name="left_hip_pitch_link"/><link name="left_hip_roll_link"/><link name="left_knee_link"/>
  <link name="right_hip_pitch_link"/><link name="right_hip_roll_link"/>
  <link name="logo_link"/>
  <joint name="left_hip_pitch_joint" type="revolute"><parent link="pelvis"/>
    <child link="left_hip_pitch_link"/><axis xyz="0 1 0"/></joint>
  <joint name="left_hip_roll_joint" type="revolute"><parent link="left_hip_pitch_link"/>
    <child link="left_hip_roll_link"/><axis xyz="1 0 0"/></joint>
  <joint name="left_knee_joint" type="revolute"><parent link="left_hip_roll_link"/>
    <child link="left_knee_link"/><axis xyz="0 1 0"/></joint>
  <joint name="right_hip_pitch_joint" type="revolute"><parent link="pelvis"/>
    <child link="right_hip_pitch_link"/><axis xyz="0 1 0"/></joint>
  <joint name="right_hip_roll_joint" type="revolute"><parent link="right_hip_pitch_link"/>
    <child link="right_hip_roll_link"/><axis xyz="1 0 0"/></joint>
  <joint name="logo_joint" type="fixed"><parent link="pelvis"/><child link="logo_link"/></joint>
</robot>"""
JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
]


def test_config_validates_and_pins_the_stage1_config():
    cfg = json.loads(
        (ROOT / "configs" / "a07_urdf_coordination_stage1b.json").read_text(encoding="utf-8")
    )
    validate("urdf-coordination-config", cfg)
    s1 = ROOT / cfg["stage1_config"]["path"]
    assert uc.fr.sha256(s1) == cfg["stage1_config"]["sha256"]
    assert cfg["test"]["rho_min"] > 0


def test_parse_urdf_and_chain_distance():
    info = uc.parse_urdf(URDF)
    assert "logo_joint" not in info and info["left_hip_roll_joint"]["type"] == "roll"
    d = uc.chain_distance(info, JOINTS)
    assert d[0, 1] == 1 and d[0, 2] == 2 and d[1, 2] == 1
    assert d[0, 3] == 2 and d[2, 4] == 5 and np.all(np.diag(d) == 0)
    assert np.array_equal(d, d.T)


def test_body_sign_factor_and_classes():
    info = uc.parse_urdf(URDF)
    f = [uc.body_sign_factor(j, info) for j in JOINTS]
    assert f == [1, 1, 1, 1, -1]
    regions = {j: j.split("_")[0] for j in JOINTS}
    assert uc.structure_class(JOINTS[0], JOINTS[1], regions, 1) == "neighbour"
    assert uc.structure_class(JOINTS[0], JOINTS[2], regions, 3) == "same_limb"
    assert uc.structure_class(JOINTS[0], JOINTS[3], regions, 2) == "cross_limb"


def test_spearman_with_ties_and_qap():
    assert np.isclose(
        uc.spearman([1, 2, 2, 3], [1, 2, 3, 4]), np.corrcoef([0, 1.5, 1.5, 3], [0, 1, 2, 3])[0, 1]
    )
    # coordination that falls with chain distance on a 6-joint chain
    k = 6
    dist = np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    m = np.exp(-dist.astype(float))
    rho, p = uc.qap_spearman(m, dist, 999, np.random.default_rng(0))
    assert rho < -0.9 and p < 0.05
    rho0, p0 = uc.qap_spearman(np.ones((k, k)) + np.eye(k) * 0, dist, 99, np.random.default_rng(1))
    assert np.isnan(rho0) or p0 > 0.05


def test_holm():
    adj = uc.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_fidelity_leave_one_out_and_reference():
    z = {e: np.zeros((3, 3)) for e in range(4)}
    for e in range(4):
        z[e][0, 1] = z[e][1, 0] = 0.5
    z[3][0, 1] = z[3][1, 0] = -0.5
    sign = np.sign(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float))
    s = uc.fidelity(z, [(0, 1)], sign)
    assert np.isclose(s[0][0], abs(0.5 - (0.5 + 0.5 - 0.5) / 3)) and s[0][1] == 1.0
    assert np.isclose(s[3][0], 1.0) and s[3][1] == 0.0
    ref = np.full((3, 3), 0.5)
    r = uc.fidelity(z, [(0, 1)], sign, reference=ref)
    assert r[0] == (0.0, 1.0) and np.isclose(r[3][0], 1.0)
    assert uc.fidelity(z, [], sign)[0] == (None, None)
