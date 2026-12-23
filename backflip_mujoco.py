# Copyright (c) 2026-2027 zh
"""
用官方 C++ ONNX 策略类运行本地 Lite3 后空翻仿真。
在部署仓库根目录编译 backflip_sim 后执行 python backflip_mujoco.py --start-after 1。
"""
import argparse
from contextlib import contextmanager
import ctypes as ct
import os
import select
import termios
import tty
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "uw-backflip"
RUN = TRAIN / "outputs/lite3_backflip_10000_v2"
POLICY = ROOT / "policy/ppo/lite3_backflip_10000.onnx"
sys.path.insert(0, str(TRAIN))
from legged_gym import lite3_hardware as hw


@contextmanager
def terminal_input():
    if not sys.stdin.isatty() or os.tcgetpgrp(0) != os.getpgrp():
        yield None
        return
    original = termios.tcgetattr(0)
    try:
        tty.setcbreak(0)
        yield 0
    finally:
        termios.tcsetattr(0, termios.TCSADRAIN, original)


class Backflip:
    def __init__(self):
        self.lib = ct.CDLL(str(ROOT / "build_flip/libbackflip_sim.so"))
        self.lib.start_policy.argtypes = [ct.c_char_p]
        self.lib.backflip_step_v2.argtypes = [
            np.ctypeslib.ndpointer(np.float64, shape=(33,), flags="C_CONTIGUOUS"),
            ct.c_int, ct.c_int, np.ctypeslib.ndpointer(np.float32, shape=(5, 12), flags="C_CONTIGUOUS")]
        self.model = m = mj.MjModel.from_xml_path(str(RUN / "lite3.xml"))
        self.data = mj.MjData(m)
        if (m.opt.timestep != 0.005 or [m.joint(i).name for i in range(1, m.njnt)] != hw.JOINTS
                or not np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
                or not np.allclose(m.jnt_range[1:], np.column_stack((hw.LOWER, hw.UPPER)))
                or not np.allclose(m.actuator_ctrlrange, np.outer(hw.PEAK_TORQUE, [-1, 1]))):
            raise ValueError("Unexpected Lite3 model, timestep or actuator order")
        self.cmd = np.zeros((5, 12), dtype=np.float32)
        self.vmax = np.array(hw.MAX_SPEED)
        self.reset()

    def reset(self):
        if self.lib.start_policy(bytes(POLICY)):
            raise RuntimeError("Policy load failed")
        mj.mj_resetData(self.model, self.data)
        self.target = np.tile([0.02, -0.77, 1.54], 4)
        self.data.qpos[7:] = self.target
        mj.mj_forward(self.model, self.data)
        self.phase = 0
        self.active = self.damping = self.rotating = False
        self.contact = False
        self.max_angles = np.zeros(2)
        self.max_speed_ratio = 0.

    def trigger(self):
        if not self.active and not self.damping:
            self.active = True
            self.rotating = self.inverted = False
            self.phase = 0
            self.contact = False
            self.max_angles.fill(0)
            self.max_speed_ratio = 0.
            print(f"Flip started at {self.data.time:.2f} s", flush=True)

    def rotation_window(self):
        # 仅用于 MuJoCo，使用实机接口没有提供的仿真基座速度、接触与姿态真值。
        if not self.active or self.phase >= 70:
            return False
        m, d = self.model, self.data
        feet = {m.body(m.geom_bodyid[c.geom1] + m.geom_bodyid[c.geom2]).name
                for c in d.contact if c.efc_address >= 0 and 0 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])}
        if not self.rotating:
            rear_support = {"HL_FOOT", "HR_FOOT"} <= feet
            front_clear = not ({"FL_FOOT", "FR_FOOT"} & feet)
            return (25 <= self.phase < 38 and not self.inverted and rear_support and front_clear
                    and d.qvel[2] > 0 and d.qvel[4] < 0)
        self.inverted |= bool(d.xmat[1, 8] < 0)
        if self.phase >= 38 and not self.inverted:
            return False
        landed = any(name.endswith("_FOOT") for name in feet)
        return not (self.inverted and landed and d.xmat[1, 8] > 0.9)

    def step(self):
        m, d = self.model, self.data
        rot = d.xmat[1].reshape(3, 3)
        rpy = np.array([np.arctan2(rot[2, 1], rot[2, 2]), np.arcsin(np.clip(-rot[2, 0], -1, 1)),
                        np.arctan2(rot[1, 0], rot[0, 0])])
        if not self.damping:
            state = np.concatenate((rpy, d.qvel[3:6], -rot[2], d.qpos[7:], d.qvel[6:]))
            rotating = self.rotation_window()
            if rotating != self.rotating:
                print(f"SIM rotation={rotating} at {self.phase * 0.02:.2f} s", flush=True)
            self.rotating = rotating
            status = self.lib.backflip_step_v2(state, self.phase, int(rotating), self.cmd)
            if status == 1:
                self.damping = True
                self.active = self.rotating = False
                print("Posture guard: damping enabled", flush=True)
            elif status != 0 or not np.isfinite(self.cmd).all():
                raise RuntimeError("Invalid state or action")
            else:
                kp, pos, kd, vel, ff = self.cmd
                goal = np.clip(pos, *m.jnt_range[1:].T)
        if self.active:
            self.max_angles = np.maximum(self.max_angles, np.abs(np.degrees(rpy[:2])))
        delta = hw.TARGET_RATE * m.opt.timestep
        for _ in range(4):
            dq = d.qvel[6:]
            limit = m.actuator_ctrlrange[:, 1] * np.clip(
                (self.vmax - np.abs(dq)) / (self.vmax - hw.DERATING_START), 0, 1)
            if self.damping:
                torque = -2.5 * dq
            else:
                self.target += np.clip(goal - self.target, -delta, delta)
                torque = kp * (self.target - d.qpos[7:]) + kd * (vel - dq) + ff
            d.ctrl[:] = np.clip(torque, -limit, limit)
            mj.mj_step(m, d)
            if self.active:
                self.max_speed_ratio = max(self.max_speed_ratio, np.max(np.abs(d.qvel[6:]) / self.vmax))
                for c in d.contact:
                    if c.efc_address >= 0 and {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} == {0, 1}:
                        self.contact = True
        mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.warning.number.any():
            raise FloatingPointError("Invalid simulation state")
        if self.active:
            self.phase += 1
            if self.phase == 150:
                self.active = False
                print(f"3 s | peak abs roll/pitch {self.max_angles.round(1)} deg | upright {d.xmat[1,8]:.3f} | "
                      f"z {d.qpos[2]:.3f} m | trunk contact {self.contact} | peak speed ratio {self.max_speed_ratio:.2f}",
                      flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start-after", type=float)
    args = parser.parse_args()
    if args.start_after is not None and not (0 <= args.start_after < np.inf):
        parser.error("Invalid start delay")
    robot = Backflip()
    if args.headless:
        for _ in range(round(50 * (args.start_after or 0))):
            robot.step()
        robot.trigger()
        for _ in range(150):
            robot.step()
        return
    from mujoco import viewer
    keys = []
    print("SIM ONLY | Space/Enter: flip | D: damping | R: reset | Q: quit", flush=True)
    auto = args.start_after
    with viewer.launch_passive(robot.model, robot.data, key_callback=keys.append,
                               show_left_ui=False, show_right_ui=False) as view, terminal_input() as fd:
        view.cam.distance = 1.65
        view.cam.azimuth = 95
        view.cam.elevation = -12
        while view.is_running():
            t0 = time.perf_counter()
            if fd is not None and select.select([fd], [], [], 0)[0]:
                keys.extend(os.read(fd, 64).upper())
            while keys:
                key = keys.pop(0)
                if key in (81, 256):
                    return
                if key == 82:
                    robot.reset()
                    auto = None
                if key == 68:
                    print("Damping enabled", flush=True)
                    robot.damping = True
                    robot.active = robot.rotating = False
                    auto = None
                if key in (10, 13, 32, 257, 335):
                    robot.trigger()
                    auto = None
            if auto is not None and robot.data.time + 1e-9 >= auto:
                robot.trigger()
                auto = None
            robot.step()
            view.cam.lookat[:] = [*robot.data.qpos[:2], 0.36]
            mode = "DAMPING" if robot.damping else ("ROTATION" if robot.rotating else ("FLIP" if robot.active else "READY"))
            view.set_texts((None, None, f"SIM ONLY | {mode} | Space/Enter: flip", "D: damping  R: reset  Q: quit"))
            view.sync()
            time.sleep(max(0, 0.02 - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
