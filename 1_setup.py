"""Inspect the raw and processed camera images side by side. Q to close."""
import cv2, numpy as np
from common import load_config, make_hardware, to_model_image
cfg = load_config(); robot, cam = make_hardware(cfg)
try:
    frame = cam.read()
    small = cv2.cvtColor(to_model_image(frame, cfg), cv2.COLOR_RGB2BGR)
    a = cv2.resize(frame, (480, 360)); b = cv2.resize(small, (360, 360), interpolation=cv2.INTER_NEAREST)
    display = np.hstack([a,b]); cv2.putText(display,'Raw camera', (10,25),0,.7,(255,255,255),2); cv2.putText(display,'64 x 64 RGB model input',(490,25),0,.55,(255,255,255),2)
    cv2.imshow('MiniVLA camera comparison',display); cv2.waitKey(0)
finally:
    cam.close(); robot.close(); cv2.destroyAllWindows()
