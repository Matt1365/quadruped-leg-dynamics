"""Offscreen 3D rendering (MuJoCo + EGL) with a moving camera, written to MP4 and GIF with ffmpeg."""
from __future__ import annotations

import os
import subprocess
import tempfile

import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")


class Camera:
    """Orbiting free camera: azimuth sweeps linearly over the clip, the look-at point can follow a body."""

    def __init__(self, lookat=(0.2, 0.0, 0.25), distance=1.1, elevation=-18, az0=-150, az1=-60,
                 follow_body: str | None = None):
        self.lookat, self.distance, self.elevation = np.array(lookat, float), distance, elevation
        self.az0, self.az1, self.follow = az0, az1, follow_body

    def apply(self, cam: mujoco.MjvCamera, m, d, s):
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if callable(self.az0):                  # azimuth given as a function of the state
            cam.azimuth, cam.elevation, cam.distance = self.az0(d), self.elevation, self.distance
            p = d.xpos[m.body(self.follow).id] if self.follow else np.zeros(3)
            cam.lookat[:] = [p[0] + self.lookat[0], p[1] + self.lookat[1], self.lookat[2]]
            return
        cam.azimuth = self.az0 + (self.az1 - self.az0) * s
        cam.elevation, cam.distance = self.elevation, self.distance
        la = self.lookat.copy()
        if self.follow is not None:
            p = d.xpos[m.body(self.follow).id]
            la[0], la[1] = p[0] + self.lookat[0], p[1] + self.lookat[1]
        cam.lookat[:] = la


def _add_trail(scene, pts, rgba=(1.0, 0.55, 0.1, 1.0), radius=0.004):
    """Draw a polyline of world points as thin capsules into the scene (foot trajectory trace)."""
    for a, b in zip(pts[:-1], pts[1:]):
        if scene.ngeom >= scene.maxgeom or np.linalg.norm(b - a) < 1e-6:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scene.ngeom += 1


def record(m, d, step_fn, duration, path, fps=30, size=(960, 540), camera: Camera | None = None,
           overlay=None, contact_forces=False, slowdown=1.0, trail_site: str | None = None,
           trail_len=1.0):
    """Run ``step_fn(m, d)`` (one physics step) for ``duration`` seconds and film it.

    ``overlay(d) -> str`` can return a short text drawn in the corner of each frame.
    Writes ``path`` (.mp4) and the same clip as a GIF next to it.
    """
    camera = camera or Camera()
    w, h = size
    r = mujoco.Renderer(m, height=h, width=w)
    opt = mujoco.MjvOption()
    if contact_forces:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    cam = mujoco.MjvCamera()
    n_steps = int(round(duration / m.opt.timestep))
    # slow motion: one video frame every (1 / (fps * slowdown)) seconds of simulated time
    every = max(1, int(round(1.0 / (fps * slowdown * m.opt.timestep))))
    trail, n_trail = [], max(2, int(trail_len / (every * m.opt.timestep)))
    tmp = tempfile.mkdtemp()
    k = 0
    for i in range(n_steps):
        step_fn(m, d)
        if i % every == 0:
            camera.apply(cam, m, d, i / max(n_steps - 1, 1))
            r.update_scene(d, camera=cam, scene_option=opt)
            if trail_site is not None:
                trail.append(d.site_xpos[m.site(trail_site).id].copy())
                trail = trail[-n_trail:]
                _add_trail(r.scene, trail)
            img = r.render()
            if overlay is not None:
                img = _text(img, overlay(d))
            _save_ppm(os.path.join(tmp, f"f{k:05d}.ppm"), img)
            k += 1
    r.close()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "f%05d.ppm"), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "22", "-pix_fmt", "yuv420p", path], check=True)
    gif = os.path.splitext(path)[0] + ".gif"
    pal = os.path.join(tmp, "pal.png")
    vf = f"fps=15,scale={min(w, 720)}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", vf + ",palettegen", pal],
                   check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-i", pal, "-lavfi",
                    vf + " [x]; [x][1:v] paletteuse", gif], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    return path, gif


def still(m, d, path, size=(1000, 700), camera: Camera | None = None, s=0.5):
    from PIL import Image
    camera = camera or Camera()
    r = mujoco.Renderer(m, height=size[1], width=size[0])
    cam = mujoco.MjvCamera()
    camera.apply(cam, m, d, s)
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(path)
    r.close()


def _save_ppm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"P6 {w} {h} 255\n".encode())
        f.write(np.ascontiguousarray(img).tobytes())


def _text(img, txt):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    lines = txt.split("\n")
    hgt = 20 * len(lines) + 10
    wid = 10 * max(len(x) for x in lines) + 24
    dr.rectangle([8, 8, 8 + wid, 8 + hgt], fill=(15, 20, 30))
    for i, line in enumerate(lines):
        dr.text((16, 13 + 20 * i), line, fill=(235, 240, 245), font=font)
    return np.asarray(im)


class Recorder:
    """Stores the simulation state at every step so that clips can be rendered afterwards
    (several camera angles and slow-motion factors from one simulation)."""

    def __init__(self):
        self.t, self.qpos, self.qvel, self.xfrc = [], [], [], []

    def __call__(self, d):
        self.t.append(d.time)
        self.qpos.append(d.qpos.copy())
        self.qvel.append(d.qvel.copy())
        self.xfrc.append(d.xfrc_applied.copy())


def replay(m, rec: Recorder, path, t0, t1, fps=30, slowdown=1.0, size=(960, 540), camera: Camera | None = None,
           overlay=None, contact_forces=True, perturb=True, trail_sites=(), trail_len=0.6):
    """Render a stored run between t0 and t1 (simulation time)."""
    camera = camera or Camera()
    w, h = size
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=h, width=w)
    opt = mujoco.MjvOption()
    if contact_forces:
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
    if perturb:
        opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
    cam = mujoco.MjvCamera()
    T = np.asarray(rec.t)
    n_frames = int((t1 - t0) * slowdown * fps)
    trails = {s: [] for s in trail_sites}
    n_trail = max(2, int(trail_len * fps * slowdown))
    tmp = tempfile.mkdtemp()
    for k in range(n_frames):
        ts = t0 + k / (fps * slowdown)
        i = min(int(np.searchsorted(T, ts)), len(T) - 1)
        d.qpos[:], d.qvel[:], d.xfrc_applied[:] = rec.qpos[i], rec.qvel[i], rec.xfrc[i]
        d.time = T[i]
        mujoco.mj_forward(m, d)
        camera.apply(cam, m, d, k / max(n_frames - 1, 1))
        r.update_scene(d, camera=cam, scene_option=opt)
        for s, tr in trails.items():
            tr.append(d.site_xpos[m.site(s).id].copy())
            del tr[:-n_trail]
            _add_trail(r.scene, tr, rgba=(1.0, 0.55, 0.1, 1.0), radius=0.003)
        if perturb and np.abs(d.xfrc_applied).max() > 0:
            _add_force_arrow(r.scene, d, m)
        img = r.render()
        if overlay is not None:
            img = _text(img, overlay(d, i))
        _save_ppm(os.path.join(tmp, f"f{k:05d}.ppm"), img)
    r.close()
    _encode(tmp, path, fps, w)
    return path


def _add_force_arrow(scene, d, m, scale=0.004):
    """Red arrow for an external push applied to a body (xfrc_applied)."""
    for b in range(m.nbody):
        f = d.xfrc_applied[b, :3]
        if np.linalg.norm(f) < 1e-6 or scene.ngeom >= scene.maxgeom:
            continue
        tip = d.xipos[b]
        tail = tip - f * scale
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array([0.9, 0.1, 0.1, 1.0], np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.02, tail, tip)
        scene.ngeom += 1


def _encode(tmp, path, fps, w):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "f%05d.ppm"), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "22", "-pix_fmt", "yuv420p", path], check=True)
    gif = os.path.splitext(path)[0] + ".gif"
    pal = os.path.join(tmp, "pal.png")
    vf = f"fps=15,scale={min(w, 720)}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", vf + ",palettegen", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-i", pal, "-lavfi",
                    vf + " [x]; [x][1:v] paletteuse", gif], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
