"""Check the student simulator and save raw and model-input images."""
import cv2
from common import load_config, make_hardware, to_model_image
import torch, numpy as np, pybullet
cfg = load_config()
robot, cam = make_hardware(cfg)
try:
    frame = cam.read()
    image = to_model_image(frame, cfg)
    cv2.imwrite('check_camera.jpg', frame)
    cv2.imwrite('check_camera_model_input.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print('PyTorch:', torch.__version__, 'NumPy:', np.__version__)
    print('Camera shape:', frame.shape, 'Model input:', image.shape)
    print('Robot state:', robot.state())
    print('ALL GOOD - simulation only')
finally:
    cam.close(); robot.close()
