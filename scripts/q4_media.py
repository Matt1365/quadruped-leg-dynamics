"""Phase Q4 — media for the README and the report: controller diagram, film strips of every motion,
a short report GIF and the showreel video that chains all clips with title cards.

Run after q1_verify.py, q2_motions.py and q3_robot.py.
"""
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "results", "figures")
ANI = os.path.join(ROOT, "results", "animations")
W, H = 960, 540


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def architecture():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")

    def box(x, y, w, h, text, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="0.25", lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x0, y0, x1, y1, label=None, dx=0.0, dy=0.12):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.1, color="0.25"))
        if label:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, ha="center", fontsize=7.5, color="0.3")

    box(0.2, 1.9, 1.6, 0.9, "Commands\nv_x, v_y, yaw rate,\nheight, gait", "#e8eef7")
    box(2.3, 3.2, 1.9, 0.9, "Gait scheduler\n(trot, T = 0.30 s)", "#fde2d2")
    box(2.3, 1.9, 1.9, 0.9, "Body PD\n→ desired wrench\nF, T", "#fde2d2")
    box(4.8, 2.5, 2.1, 0.95, "Force distribution\nweighted least squares\n+ friction cone", "#e3f2e1")
    box(4.8, 0.9, 2.1, 0.95, "Swing legs\nRaibert placement +\nCartesian impedance", "#e3f2e1")
    box(7.4, 1.7, 1.5, 0.95, "τ = −JᵀRᵀf\nτ = JᵀF\n+ loss comp.", "#f2e6f7")
    box(9.3, 1.7, 1.5, 0.95, "Actuator model\nτ limits +\nτ–ω envelope", "#f2e6f7")
    box(9.3, 0.15, 1.5, 0.9, "Go2 in MuJoCo\n(12 motors)", "#fff3c4")
    box(2.3, 0.15, 1.9, 0.9, "State: pose, twist,\njoint q, q̇", "#fff3c4")
    arrow(1.8, 2.35, 2.3, 2.35)
    arrow(1.8, 2.6, 2.3, 3.5)
    arrow(4.2, 2.35, 4.8, 2.75, "F, T", dx=0.05, dy=-0.22)
    arrow(4.2, 3.65, 4.8, 3.2, "stance")
    arrow(4.2, 3.4, 4.8, 1.85, "swing", dx=0.25, dy=-0.45)
    arrow(6.9, 2.95, 7.4, 2.3, "f_i")
    arrow(6.9, 1.4, 7.4, 1.9, "F_i")
    arrow(8.9, 2.17, 9.3, 2.17, "τ")
    arrow(10.05, 1.7, 10.05, 1.05)
    arrow(9.3, 0.6, 4.2, 0.6, "measured state")
    arrow(3.25, 1.05, 3.25, 1.9)
    arrow(4.2, 0.85, 4.8, 1.2)
    ax.set_title("Model-based locomotion controller for the Go2 (500 Hz)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q4_architecture.png"), dpi=150)
    plt.close(fig)


def strip(video, times, out, crop=None, label=None):
    """Film strip: frames of a clip side by side."""
    frames = []
    for t in times:
        tmp = tempfile.mktemp(suffix=".png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", video, "-frames:v", "1", tmp], check=True)
        im = Image.open(tmp).convert("RGB")
        if crop:
            im = im.crop(crop)
        im = im.resize((int(im.width * 0.6), int(im.height * 0.6)))
        frames.append(im)
        os.remove(tmp)
    w, h = frames[0].size
    pad, cols = 6, 3
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (w + pad) - pad, rows * (h + 30)), "white")
    dr = ImageDraw.Draw(canvas)
    for k, im in enumerate(frames):
        x, y = (k % cols) * (w + pad), (k // cols) * (h + 30)
        canvas.paste(im, (x, y))
        dr.text((x + 6, y + h + 6), f"({chr(97 + k)})", fill=(20, 20, 20), font=font(18))
    canvas.save(out)


def title_card(text, sub, path, seconds=2.0):
    im = Image.new("RGB", (W, H), (18, 28, 44))
    dr = ImageDraw.Draw(im)
    f1, f2 = font(44, True), font(22)
    tw = dr.textlength(text, font=f1)
    dr.text(((W - tw) / 2, H / 2 - 50), text, fill=(240, 244, 248), font=f1)
    for k, line in enumerate(sub.split("\n")):
        sw = dr.textlength(line, font=f2)
        dr.text(((W - sw) / 2, H / 2 + 15 + 32 * k), line, fill=(170, 190, 210), font=f2)
    png = path.replace(".mp4", ".png")
    im.save(png)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", png, "-t", str(seconds), "-r", "30",
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", path], check=True)
    os.remove(png)


def showreel():
    tmp = tempfile.mkdtemp()
    parts = []
    seq = [
        ("Unitree Go2 — leg and locomotion dynamics", "own kinematics, dynamics and controllers\nsimulated in MuJoCo", None),
        ("1  Drop landing", "single leg on a vertical rail, impedance landing", "q1_rail_drop.mp4"),
        ("2  Swing-leg tracking", "computed torque with the own dynamics model", "q2_swing.mp4"),
        ("3  Squat", "foot impedance + inverse-dynamics feed-forward", "q2_squat.mp4"),
        ("4  Vertical jump", "torque- and speed-limited push-off", "q2_jump.mp4"),
        ("5  Continuous hopping", "apex height regulated hop by hop", "q2_hop.mp4"),
        ("6  Stand-up", "complete robot, 12 motors", "q3_standup.mp4"),
        ("7  Trot up to 1 m/s", "force distribution + Raibert foot placement", "q3_trot.mp4"),
        ("8  Turning", "0.4 m/s with 1 rad/s yaw rate", "q3_turn.mp4"),
        ("9  Push while trotting", "220 N for 0.1 s — recovered by stepping", "q3_push_trot.mp4"),
        ("10  Push while standing", "150 N for 0.1 s — no stepping, the robot falls", "q3_push_stand.mp4"),
    ]
    for k, (title, sub, clip) in enumerate(seq):
        card = os.path.join(tmp, f"c{k:02d}.mp4")
        title_card(title, sub, card, 2.5 if clip is None else 1.6)
        parts.append(card)
        if clip:
            src = os.path.join(ANI, clip)
            norm = os.path.join(tmp, f"v{k:02d}.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf",
                            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps=30",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-an", norm],
                           check=True)
            parts.append(norm)
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{p}'\n" for p in parts)
    out = os.path.join(ANI, "go2_showreel.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
                   check=True)
    for p in os.listdir(tmp):
        os.remove(os.path.join(tmp, p))
    os.rmdir(tmp)
    return out


def small_gif(src, out, start, dur, width=480, fps=12):
    pal = tempfile.mktemp(suffix=".png")
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", src, "-vf",
                    vf + ",palettegen=max_colors=96", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(dur), "-i", src, "-i", pal,
                    "-lavfi", vf + " [x]; [x][1:v] paletteuse", out], check=True)
    os.remove(pal)


if __name__ == "__main__":
    architecture()
    A = lambda n: os.path.join(ANI, n)
    crop = (130, 110, 830, 540)
    strip(A("q2_jump.mp4"), [0.5, 1.6, 2.1, 2.7, 3.5, 6.0], os.path.join(FIG, "q4_strip_jump.png"), crop)
    strip(A("q2_hop.mp4"), [0.3, 0.9, 1.5, 2.1, 2.7, 3.3], os.path.join(FIG, "q4_strip_hop.png"), crop)
    strip(A("q3_standup.mp4"), [0.2, 1.0, 1.6, 2.2, 3.0, 4.0], os.path.join(FIG, "q4_strip_standup.png"), (80, 110, 880, 540))
    strip(A("q3_push_trot.mp4"), [0.5, 1.4, 2.2, 3.0, 4.2, 6.0], os.path.join(FIG, "q4_strip_push_trot.png"), (80, 110, 880, 540))
    strip(A("q3_push_stand.mp4"), [0.5, 1.5, 2.4, 3.2, 4.2, 6.0], os.path.join(FIG, "q4_strip_push_stand.png"), (80, 110, 880, 540))
    small_gif(A("q3_trot.mp4"), A("q4_report_trot.gif"), 6.0, 3.0)
    import sys
    if "--no-showreel" not in sys.argv:
        print(showreel())
