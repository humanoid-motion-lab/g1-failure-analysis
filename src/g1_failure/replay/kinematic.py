"""Kinematic replay of recorded G1 joint states for judging support (no physics, no object).

Input per frame: observation.state (43 joints, from the A02 series) and the root orientation
(wxyz, body to world). The pelvis position is not in the data: its horizontal position is
fixed, and its height is estimated per frame so that the lowest point of the feet and knees
touches the floor (z = 0), then smoothed with a short moving median. This height is for display
only and is never used as an analysis metric. The heading is taken relative to the first frame
of the clip. Finger joints replay the recorded state. No command or departure signal is drawn
(judging stays independent of the signal checks).

mujoco is an optional dependency (dependency group "replay"); it is imported only when
rendering, so the rest of the package and the CLI work without it.
"""

import os
import subprocess
from pathlib import Path

import numpy as np


def quat_mul(a, b):
    """Hamilton product of wxyz quaternions (broadcasts over leading axes)."""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, dtype=float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, dtype=float), -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def yaw(q):
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading_relative(quats):
    """Rotate all frames about world z so that the first frame has zero yaw."""
    quats = np.asarray(quats, dtype=float)
    half = -yaw(quats[0]) / 2
    return quat_mul(np.array([np.cos(half), 0.0, 0.0, np.sin(half)]), quats)


def rotation(q):
    w, x, y, z = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


def gravity_error(quats, projected_gravity):
    """Max |R^T (0,0,-1) - projected_gravity|: checks the wxyz body-to-world convention."""
    predicted = np.einsum("nji,j->ni", rotation(quats), np.array([0.0, 0.0, -1.0]))
    return float(np.abs(predicted - np.asarray(projected_gravity)).max())


def xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    """MuJoCo camera xyaxes looking from pos at target (camera looks along its -z)."""
    forward = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=float))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError("camera up vector is parallel to the viewing direction")
    right /= np.linalg.norm(right)
    return [*right.tolist(), *np.cross(right, forward).tolist()]


def hold_missing(values):
    """Forward-fill NaN rows (then back-fill a leading gap); returns values and filled count."""
    values = np.array(values, dtype=float)
    missing = np.isnan(values).any(axis=1)
    if missing.all():
        raise ValueError("no complete frame in the replay window")
    index = np.where(~missing, np.arange(len(values)), 0)
    np.maximum.accumulate(index, out=index)
    first = int(np.flatnonzero(~missing)[0])
    index[:first] = first
    return values[index], int(missing.sum())


def window_rows(frames, start, end):
    """Row indices for log frames start..end-1 (clip frame i = log frame start + i)."""
    frames = np.asarray(frames)
    wanted = np.arange(start, end)
    rows = np.searchsorted(frames, wanted)
    rows = np.clip(rows, 0, len(frames) - 1)
    if not np.array_equal(frames[rows], wanted):
        raise ValueError(f"log frames {start}..{end - 1} are not all present")
    return rows


def moving_median(values, width):
    """Centred moving median over an odd window; the ends are padded with the edge values."""
    values = np.asarray(values, dtype=float)
    if width < 1 or width % 2 == 0:
        raise ValueError("smoothing width must be a positive odd number of frames")
    half = width // 2
    padded = np.pad(values, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1)


def ground_heights(lowest_at_zero, width):
    """Pelvis heights that put the lowest contact point on z = 0, then a moving median.

    lowest_at_zero: per-frame lowest z of the contact meshes with the pelvis at z = 0.
    Returns (smoothed heights, raw heights)."""
    raw = -np.asarray(lowest_at_zero, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("lowest contact point is not finite in every frame")
    return moving_median(raw, width), raw


def qpos_frames(joint_qposadr, nq, joint_names, positions, quats, pelvis_height):
    """(n, nq) qpos: free joint [x y z qw qx qy qz] then each named joint at its address.

    pelvis_height is a scalar or one height per frame; x and y stay 0 (horizontal fixed)."""
    out = np.zeros((len(positions), nq))
    out[:, 2] = np.broadcast_to(np.asarray(pelvis_height, dtype=float), (len(positions),))
    out[:, 3:7] = quats
    for j, name in enumerate(joint_names):
        out[:, joint_qposadr[name]] = positions[:, j]
    return out


def layout_sidecar(names, labels, columns, tile_width, tile_height):
    """Tile layout of a replay video for the GUI view crop (no episode or signal content)."""
    return {
        "columns": columns,
        "rows": -(-len(names) // columns),
        "tile_width": tile_width,
        "tile_height": tile_height,
        "views": [
            {"id": name, "label": labels[name], "column": i % columns, "row": i // columns}
            for i, name in enumerate(names)
        ],
    }


def tile(images, columns):
    rows = [np.concatenate(images[i : i + columns], axis=1) for i in range(0, len(images), columns)]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    return np.concatenate(rows, axis=0)


def _escape(path):
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def ffmpeg_replay_command(target, width, height, fps, overlay, encoder, text_files):
    """Raw RGB frames on stdin -> H.264 with clip-relative frame number, labels and banner."""
    filters = [
        f"drawtext=fontfile={overlay['frame_font']}:text='%{{eif\\:n\\:d}}':"
        "x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6"
    ]
    for item in text_files:
        filters.append(
            f"drawtext=fontfile={_escape(overlay['text_font'])}:textfile={_escape(item['path'])}:"
            f"x={item['x']}:y={item['y']}:fontsize={item['size']}:fontcolor=white:"
            "box=1:boxcolor=black@0.6"
        )
    return [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-vf", ",".join(filters), "-r", str(fps), "-an",
        "-c:v", encoder["codec"], "-crf", str(encoder["crf"]), "-threads", str(encoder["threads"]),
        "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-fflags", "+bitexact",
        "-flags:v", "+bitexact", str(target),
    ]  # fmt: skip


class Scene:
    """MuJoCo model built from the URDF with a free root joint, floor, lights and cameras."""

    def __init__(self, model_config, render_config, cameras, names, scene_config):
        os.environ.setdefault("MUJOCO_GL", render_config["mujoco_gl"])
        if render_config.get("gallium_driver"):
            os.environ.setdefault("GALLIUM_DRIVER", render_config["gallium_driver"])
        import mujoco

        self.mujoco = mujoco
        spec = mujoco.MjSpec.from_file(str(Path(model_config["urdf"]).expanduser()))
        spec.meshdir = str(Path(model_config["mesh_root"]).expanduser())
        root = spec.worldbody.first_body()
        root.add_freejoint()
        width, height = render_config["tile_width"], render_config["tile_height"]
        spec.visual.global_.offwidth = max(width, 640)
        spec.visual.global_.offheight = max(height, 480)
        headlight = scene_config["headlight"]
        spec.visual.headlight.ambient = [headlight["ambient"]] * 3
        spec.visual.headlight.diffuse = [headlight["diffuse"]] * 3
        spec.visual.headlight.specular = [headlight["specular"]] * 3
        floor = scene_config["floor"]
        spec.add_material(
            name="floor",
            rgba=floor["rgba"],
            specular=floor["specular"],
            shininess=floor["shininess"],
            reflectance=floor["reflectance"],
        )
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], material="floor"
        )
        for light in scene_config["lights"]:
            spec.worldbody.add_light(
                pos=light["pos"],
                dir=light["dir"],
                diffuse=[light["diffuse"]] * 3,
                specular=[0.0] * 3,
                castshadow=light["castshadow"],
            )
        for name in names:
            cam = cameras[name]
            parent = spec.worldbody if cam["frame"] == "world" else spec.body(cam["body"])
            parent.add_camera(
                name=name,
                pos=cam["pos"],
                xyaxes=xyaxes(cam["pos"], cam["target"], cam.get("up", (0, 0, 1))),
                fovy=cam.get("fovy", render_config["fovy"]),
            )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.names = names
        # World cameras that follow the per-frame pelvis height: their configured z is an
        # offset above the pelvis height; orientation and horizontal position stay fixed.
        self.tracked = {
            self.model.camera(name).id: float(cameras[name]["pos"][2])
            for name in names
            if cameras[name].get("track") == "pelvis_height"
        }
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.qposadr = {
            self.model.joint(i).name: int(self.model.jnt_qposadr[i])
            for i in range(self.model.njnt)
            if self.model.joint(i).name
        }

    def _pose(self, row, height):
        for cam, offset in self.tracked.items():
            self.model.cam_pos[cam][2] = offset + height
        self.data.qpos[:] = row
        self.mujoco.mj_forward(self.model, self.data)

    def lowest_points(self, qpos, bodies):
        """Per-frame lowest world z of the mesh geoms on the given bodies (forward kinematics).

        Only mesh geoms count (the visual sole and knee shells, not the collision spheres);
        hands, fingers and arms are never in the list."""
        mujoco, model = self.mujoco, self.model
        ids = {model.body(name).id for name in bodies}
        meshes = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] in ids and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[g]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                meshes.append((g, np.asarray(model.mesh_vert[start : start + count], float)))
        found = {int(model.geom_bodyid[g]) for g, _ in meshes}
        if found != ids:
            raise ValueError("a contact body has no mesh geom")
        data = mujoco.MjData(model)
        out = np.empty(len(qpos))
        for i, row in enumerate(qpos):
            data.qpos[:] = row
            data.qpos[2] = 0.0
            mujoco.mj_kinematics(model, data)
            out[i] = min(
                data.geom_xpos[g][2] + (verts @ data.geom_xmat[g].reshape(3, 3)[2]).min()
                for g, verts in meshes
            )
        return out

    def gl_renderer(self):
        from OpenGL import GL

        value = GL.glGetString(GL.GL_RENDERER)
        return value.decode() if value else "unknown"

    def frames(self, qpos, heights):
        for row, height in zip(qpos, heights, strict=True):
            self._pose(row, height)
            views = []
            for name in self.names:
                self.renderer.update_scene(self.data, camera=name)
                views.append(self.renderer.render().copy())
            yield views

    def vertical_coverage(self, qpos, heights, names, step):
        """Fraction of the tile height spanned by robot pixels, every step-th frame, and
        whether the robot touches the top or bottom edge (cut off).

        Uses segmentation rendering (robot geoms vs floor); a display check only."""
        floor = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == 0}
        self.renderer.enable_segmentation_rendering()
        out = {name: [] for name in names}
        cut = {name: [] for name in names}
        try:
            for row, height in list(zip(qpos, heights, strict=True))[::step]:
                self._pose(row, height)
                for name in names:
                    self.renderer.update_scene(self.data, camera=name)
                    ids = self.renderer.render()[:, :, 0]
                    robot = (ids >= 0) & ~np.isin(ids, list(floor))
                    rows = np.flatnonzero(robot.any(axis=1))
                    span = rows[-1] - rows[0] + 1 if len(rows) else 0
                    out[name].append(span / ids.shape[0])
                    edge = bool(len(rows)) and (rows[0] == 0 or rows[-1] == len(ids) - 1)
                    cut[name].append(edge)
        finally:
            self.renderer.disable_segmentation_rendering()
        return (
            {name: np.asarray(values) for name, values in out.items()},
            {name: np.asarray(values) for name, values in cut.items()},
        )

    def close(self):
        self.renderer.close()


def render_video(scene, qpos, heights, target, columns, fps, overlay, encoder, text_files):
    width = scene.renderer.width * columns
    rows = -(-len(scene.names) // columns)
    height = scene.renderer.height * rows
    command = ffmpeg_replay_command(target, width, height, fps, overlay, encoder, text_files)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    try:
        for views in scene.frames(qpos, heights):
            process.stdin.write(np.ascontiguousarray(tile(views, columns)).tobytes())
            count += 1
    finally:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {target}")
    return count
