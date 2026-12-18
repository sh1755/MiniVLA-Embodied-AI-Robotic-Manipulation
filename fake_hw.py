"""PyBullet stand-in for the real Panda + RealSense (use --fake on any script).

It lets you test the whole pipeline on a laptop: recording (with --auto, an
expert drives the arm), training and running the policy. It is NOT needed on
the real robot.
"""
import sys
import numpy as np
import pybullet as p
import cv2
from fake_sim import PandaCubes


class FakeWorld:
    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.env = PandaCubes(gui="--gui" in sys.argv, seed=seed)
        self.env.reset()
        if "--gui" in sys.argv:
            p.resetDebugVisualizerCamera(1.15, 45, -32, [0.40, 0, 0.25])
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        self.robot = FakeRobot(self)
        self.camera = FakeCamera(self)


class FakeCamera:
    def __init__(self, world):
        self.w = world

    def read(self):
        env = self.w.env
        W, H = 320, 240
        if self.w.cfg["camera_mode"] == "wrist":
            ee = env.ee_pos()
            view = p.computeViewMatrix(ee + np.array([0.06, 0.0, 0.08]), ee + np.array([0.0, 0.0, -0.10]), [-1, 0, 0])
            proj = p.computeProjectionMatrixFOV(58, W / H, 0.01, 2.0)
        else:
            view, proj = env.view, p.computeProjectionMatrixFOV(50, W / H, 0.05, 3.0)
        _, _, rgb, _, _ = p.getCameraImage(W, H, view, proj, renderer=p.ER_TINY_RENDERER)
        rgb = np.asarray(rgb, np.uint8).reshape(H, W, 4)[:, :, :3]
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def close(self):
        pass


class FakeRobot:
    def __init__(self, world):
        self.w, self.cfg = world, world.cfg
        self.target = None
        self.grip_closed = False

    @property
    def env(self):
        return self.w.env

    def position(self):
        return self.env.ee_pos().copy()

    def gripper_width(self):
        return float(self.env.finger_open())

    def state(self):
        return np.concatenate([self.position(), [self.gripper_width() / 0.08]]).astype(np.float32)

    def joints(self):
        return [p.getJointState(self.env.robot, i)[0] for i in range(7)]

    def home(self):                       # in the fake world "home" also re-shuffles the cubes
        self.env.reset(target=getattr(self, "next_target", None))
        self.grip_closed = False
        self.target = None

    def set_task(self, colour):
        self.next_target = colour
        self.env.target = colour

    def teaching(self, on):
        pass

    def start_cartesian(self):
        self.target = self.position()
        return self.target.copy()

    def set_target(self, pos):
        self.target = np.asarray(pos, float)

    def tick(self):
        steps = int(240 / self.cfg["rate_hz"])
        if self.target is not None:
            self.env.ee_goal = np.clip(self.target, [0.25, -0.35, 0.015], [0.75, 0.35, 0.6])
        self.env.grip_cmd = 1.0 if self.grip_closed else 0.0
        for _ in range(steps):
            self.env._hold()
            p.stepSimulation()

    def close_gripper(self, wait=False):
        self.grip_closed = True

    def open_gripper(self, wait=False):
        self.grip_closed = False

    def gripper_busy(self):
        return False

    def expert_action(self):
        return self.env.expert()

    def success(self):
        return self.env.success()

    def stop(self):
        pass

    def recover(self):
        pass

    def close(self):
        if p.isConnected(self.env.cid):
            p.disconnect(self.env.cid)
