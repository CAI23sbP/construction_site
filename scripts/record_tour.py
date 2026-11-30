"""Record a captioned headless video tour of the construction block (tower crane working, workers walking).

    python scripts/record_tour.py --out ~/construction_site/media/site_tour.mp4
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.expanduser("~/construction_site/media/site_tour.mp4"))
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--speed", type=float, default=1.0, help="scale all shot durations")
parser.add_argument("--shots", type=str, default="", help="comma separated shot indices to record (debug)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
args.kit_args = (getattr(args, "kit_args", "") or "") + (
    " --enable omni.kit.scripting --enable omni.anim.graph.core --enable omni.anim.people"
)
app = AppLauncher(args).app

import math
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg

from construction_site.assets.crane import TowerCraneAnimator
from construction_site.people import ConstructionPeople
from construction_site.scenes import ConstructionSiteSceneCfg

FONT_B = "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"
FONT_R = "/usr/share/fonts/truetype/nanum/NanumSquareR.ttf"


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def orbit(center, radius, height, a0, a1):
    def f(t, ctx):
        a = math.radians(a0 + (a1 - a0) * t)
        return [center[0] + radius * math.cos(a), center[1] + radius * math.sin(a), height], list(center)
    return f


def dolly(e0, e1, t0, t1=None):
    t1 = t1 or t0

    def f(t, ctx):
        s = smooth(t)
        return lerp(e0, e1, s), lerp(t0, t1, s)
    return f


def follow_person(name):
    def f(t, ctx):
        cam = ctx["people"].cams[name]
        return list(cam.eye), list(cam.target)
    return f


def crane_hook(offset):
    def f(t, ctx):
        h = ctx["hook_pos"]()
        a = math.radians(ctx["slew_deg"]() + 200.0)
        eye = [h[0] + offset[0] * math.cos(a), h[1] + offset[0] * math.sin(a), h[2] + offset[1]]
        return eye, [h[0], h[1], h[2] - 1.5]
    return f


def crane_wide(t, ctx):
    a = math.radians(-60 + 80 * t)
    c = (13.6, 4.4)
    eye = [c[0] + 26 * math.cos(a), c[1] + 26 * math.sin(a), 7.0 + 6 * t]
    h = ctx["hook_pos"]()
    tgt = lerp([c[0], c[1], 17.0], [h[0], h[1], h[2] + 4.0], 0.35)
    return eye, tgt


SHOTS = [
    (8, orbit((2, 3, 3), 55, 36, -115, -70), "재개발 구역 빌라 신축 현장", "50 m × 50 m 블록 · 5층 빌라 골조 · 타워크레인 · 노후 주택가"),
    (7, dolly((-22, -12.4, 2.0), (6, -12.4, 2.4), (-10, -7, 1.6), (18, -7, 1.6)), "주 도로 · 인도",
     "노변 주차 · 전신주와 가공선 · 횡단보도 · 소화전"),
    (6, dolly((19.5, -17.0, 7.5), (16.5, -12.5, 6.2), (14.0, -3.5, 0.5), (14.0, -2.5, 0.8)), "중장비 출입구 · 세륜기",
     "레미콘 대기 · EGI 가설 펜스 · 안전 표지판"),
    (10, crane_wide, "타워크레인 (T형 · 지브 25 m)", "철근 다발 인양 → 선회 → 5층 슬래브 하강을 계속 반복"),
    (8, crane_hook((9.0, 3.0)), "훅 · 하물 근접", "트롤리 · 와이어로프 · 4점 줄걸이 · 가속에 따른 흔들림"),
    (9, orbit((-0.5, 3.5, 6.5), 21, 9, -125, -35), "5층 빌라 골조", "필로티 주차장 · 시스템비계 · 분진망 · 5층 거푸집과 철근"),
    (7, dolly((10.5, -8.0, 2.6), (9.0, -1.0, 2.2), (5.5, -4.6, 0.4), (4.0, -4.0, 0.6)), "앞마당 · Jackal 로봇",
     "휠 기반 모바일 로봇 (현재 정지 · 추후 알고리즘으로 제어)"),
    (6, follow_person("Worker_RedHat"), "작업자 1 · 안전모 착용", "남측 비계 아래 통로 ↔ 정문 안쪽 순회"),
    (6, follow_person("Worker_YellowHat"), "자재 야적장 · 작업자 2 (안전모 착용)", "유로폼 · 합판 · 동바리 · 톤백 · 시멘트"),
    (6, follow_person("Worker_NoHat"), "현장사무실 · 호이스트 · 작업자 3", "안전모 미착용 작업자 (PPE 위반 탐지용)"),
    (8, dolly((-9.0, 24.0, 12.0), (14.0, 24.0, 10.0), (3.0, 14.0, 1.0), (8.0, 14.5, 1.0)), "북측 토공 구역",
     "굴삭기 · 덤프트럭 · 터파기 · 토사 적치 · 폐기물"),
    (7, dolly((10.0, 7.5, 5.0), (19.0, 8.0, 6.0), (14.5, 12.0, 0.6), (15.5, 12.5, 0.6)), "철근 가공장",
     "철근 절곡대 · 철근 다발 · 크레인 인양 지점"),
    (9, dolly((-22.0, -11.2, 7.5), (21.0, -11.2, 7.5), (-17.0, -21.5, 3.5), (23.0, -21.5, 3.5)), "주변 재개발 구역",
     "길 건너 상가 · 노후 적벽돌 주택 · 철거 중인 집"),
    (9, dolly((-38, -36, 44), (-30, 40, 46), (2, 3, 4), (2, 3, 4)), "전체 조감", "타워크레인 작업 사이클과 작업자 이동이 계속됨"),
]


def caption(img: Image.Image, idx, n, title, sub, alpha):
    if alpha <= 0:
        return img
    W, H = img.size
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    ft, fs, fi = ImageFont.truetype(FONT_B, int(H * 0.05)), ImageFont.truetype(FONT_R, int(H * 0.03)), \
        ImageFont.truetype(FONT_B, int(H * 0.026))
    pad = int(H * 0.03)
    tw = max(d.textlength(title, font=ft), d.textlength(sub, font=fs)) + 2 * pad
    th = int(H * 0.05) + int(H * 0.03) + 3 * pad
    x0, y0 = int(W * 0.03), H - th - int(H * 0.05)
    a = int(170 * alpha)
    d.rounded_rectangle([x0, y0, x0 + tw, y0 + th], radius=int(H * 0.015), fill=(15, 18, 22, a))
    d.rectangle([x0, y0, x0 + int(H * 0.008), y0 + th], fill=(240, 170, 20, int(255 * alpha)))
    d.text((x0 + pad + 4, y0 + pad), title, font=ft, fill=(255, 255, 255, int(255 * alpha)))
    d.text((x0 + pad + 4, y0 + pad * 2 + int(H * 0.05)), sub, font=fs, fill=(215, 220, 225, int(255 * alpha)))
    tag = f"{idx + 1:02d} / {n:02d}"
    d.rounded_rectangle([W - int(W * 0.03) - d.textlength(tag, font=fi) - 2 * pad, int(H * 0.04),
                         W - int(W * 0.03), int(H * 0.04) + int(H * 0.026) + pad], radius=8, fill=(15, 18, 22, a))
    d.text((W - int(W * 0.03) - d.textlength(tag, font=fi) - pad, int(H * 0.04) + pad // 2), tag, font=fi,
           fill=(240, 170, 20, int(255 * alpha)))
    return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")


def main():
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dt = 1.0 / (2 * args.fps)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, render_interval=2))
    scene = InteractiveScene(ConstructionSiteSceneCfg(num_envs=1))
    people = ConstructionPeople()
    cam = Camera(CameraCfg(prim_path="/World/TourCam", update_period=0, height=args.height, width=args.width,
                           data_types=["rgb"],
                           spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 3000.0))))
    sim.reset()
    crane = TowerCraneAnimator()
    stage = crane.stage
    c0 = crane.cranes[0]
    hook_path = c0["hook"].GetAttr().GetPrim().GetPath()

    def hook_pos():
        m = UsdGeom.Xformable(stage.GetPrimAtPath(hook_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        p = m.ExtractTranslation()
        return [p[0], p[1], p[2]]

    ctx = {"people": people, "hook_pos": hook_pos, "slew_deg": lambda: c0["slew"].Get()}

    def step_world():
        for k in range(2):  # 2 physics steps per video frame, render only once (render dominates frame cost)
            scene.write_data_to_sim()
            sim.step(render=(k == 1))
            scene.update(dt)
            crane.update(dt)
            people.update(dt)

    # warm-up: stream textures / character assets, let everybody start moving
    cam.set_world_poses_from_view(torch.tensor([[40.0, -40.0, 30.0]], device=sim.device),
                                  torch.tensor([[0.0, 0.0, 3.0]], device=sim.device))
    for _ in range(int(7.0 * args.fps)):  # Jackal settles (~6 s), textures stream in
        step_world()

    sel = [int(i) for i in args.shots.split(",")] if args.shots else list(range(len(SHOTS)))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           args.out], stdin=subprocess.PIPE)
    n_frames = 0
    for k, idx in enumerate(sel):
        dur, path, title, sub = SHOTS[idx]
        frames = int(dur * args.speed * args.fps)
        for f in range(frames):
            t = f / max(frames - 1, 1)
            eye, tgt = path(t, ctx)
            cam.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=sim.device),
                                          torch.tensor([tgt], dtype=torch.float32, device=sim.device))
            step_world()
            cam.update(dt)
            rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
            sec = f / args.fps
            alpha = min(1.0, sec / 0.5, (frames - f) / (0.4 * args.fps))
            img = caption(Image.fromarray(rgb), idx, len(SHOTS), title, sub, alpha)
            ff.stdin.write(np.asarray(img).tobytes())
            n_frames += 1
        print(f"[tour] shot {idx + 1}/{len(SHOTS)} done ({title})", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"[tour] wrote {args.out} ({n_frames} frames, {n_frames / args.fps:.1f}s)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
