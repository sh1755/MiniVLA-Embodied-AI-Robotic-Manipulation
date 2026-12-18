"""Student edition: configuration, image preprocessing and simulated hardware.

The numbered scripts use only the PyBullet simulator (no real robot or camera).
"""
import json, os, sys, time, threading
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = "--real" in sys.argv
ROOT = os.path.join(HERE, "real") if REAL else HERE
CONFIG_PATH = os.path.join(ROOT, "config.json")
DATA_DIR = os.path.join(ROOT, "data")

DEFAULTS = {'camera_mode': 'wrist', 'camera_width': 640, 'camera_height': 480, 'camera_fps': 30, 'crop': None, 'image_size': 64, 'rate_hz': 10, 'max_step_m': 0.015, 'keyboard_step_m': 0.01, 'min_motion_m': 0.002, 'workspace': None, 'workspace_margin_m': 0.02, 'max_episode_s': 40, 'colours': ['black', 'white', 'blue', 'orange', 'yellow'], 'templates': ['pick up the {c} cube', 'grab the {c} block', 'lift the {c} cube', 'please pick the {c} one', 'get the {c} cube']}

def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        cfg.update(json.load(open(CONFIG_PATH)))
    return cfg


def save_config(cfg):
    json.dump(cfg, open(CONFIG_PATH, "w"), indent=2)
    print(f"saved {CONFIG_PATH}")


def is_fake():
    return True


# ----------------------------------------------------------------------------- images
def to_model_image(bgr, cfg):
    """Camera frame (BGR, any size) -> RGB uint8 image_size x image_size."""
    h, w = bgr.shape[:2]
    if cfg.get("crop"):
        x, y, cw, ch = [int(v) for v in cfg["crop"]]
        bgr = bgr[y:y + ch, x:x + cw]
    else:                                         # centre square
        s = min(h, w)
        bgr = bgr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    s = cfg["image_size"]
    small = cv2.resize(bgr, (s, s), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def make_hardware(cfg):
    """Student edition: simulation only, even if --fake is omitted."""
    if REAL:
        raise RuntimeError("Real hardware motion is not implemented. Use 7_real_capture.py.")
    from fake_hw import FakeWorld
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
    w = FakeWorld(cfg, seed=seed)
    return w.robot, w.camera


class Rate:
    def __init__(self, hz):
        self.dt, self.t = 1.0 / hz, time.time()

    def sleep(self):
        self.t += self.dt
        d = self.t - time.time()
        if d > 0:
            time.sleep(d)
        else:
            self.t = time.time()


def put_text(img, lines, y0=22, color=(255, 255, 255)):
    for k, t in enumerate(lines):
        y = y0 + 22 * k
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def show(name, img):
    if "--headless" in sys.argv:
        return -1
    cv2.imshow(name, img)
    return cv2.waitKey(1) & 0xFF
