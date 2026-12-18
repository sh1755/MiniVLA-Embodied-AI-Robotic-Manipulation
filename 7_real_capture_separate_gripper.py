"""Passive real-camera capture, demonstrations and live policy preview. No actuation."""
import argparse, sys, time, json
import subprocess
# GRIPPER_CONTROL_ENABLED
from pathlib import Path
import numpy as np
import cv2
from common import to_model_image, put_text
ROOT=Path(__file__).resolve().parent/'real'
CFG=json.loads((ROOT/'config.json').read_text())
COLOURS=CFG['colours']

class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(
            CFG["camera_device"], cv2.CAP_V4L2
        )
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        print("OpenCV camera connected")

    def read(self):
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("No camera frame")
        return frame

    def close(self):
        self.cap.release()

class State:
    def __init__(self):
        import subprocess
        import threading

        self.latest = None
        self.proc = subprocess.Popen(
            [str(ROOT.parent / "franka_bridge")],
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1
        )

        self.worker = threading.Thread(
            target=self.receive, daemon=True
        )
        self.worker.start()

    def receive(self):
        for line in self.proc.stdout:
            try:
                v = np.array(
                    [float(x) for x in line.strip().split(",")],
                    dtype=np.float32
                )
                if v.shape != (6,) or not np.isfinite(v).all() or not 0 <= v[3] <= 0.09:
                    self.latest = None
                    continue

                v = v[:4].copy()
                v[3] /= 0.08
                self.latest = (time.monotonic(), v)

            except ValueError:
                self.latest = None

        self.latest = None

    def read(self):
        if self.proc.poll() is not None:
            raise RuntimeError("Franka reader stopped")

        sample = self.latest
        if sample is None or time.monotonic() - sample[0] > 0.25:
            raise RuntimeError("Waiting for fresh Franka state")

        self.sample_time = sample[0]
        return sample[1].copy()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
                self.proc.wait()

        self.worker.join(timeout=2)
        self.proc.stdout.close()


def save_demo(frames,colour):
    # Each recorded frame is followed by measured motion; G is human annotation, not a command.
    times=np.array([f[0] for f in frames]); images=np.array([f[1] for f in frames]); states=np.array([f[2] for f in frames]); grips=np.array([f[3] for f in frames])
    if len(times)<10: raise ValueError('Too few samples')
    dt=np.diff(times); delta=np.diff(states[:,:3],axis=0)
    # Reject discontinuities instead of silently teaching clipped large actions.
    valid=(dt>=0.06)&(dt<=0.18)&(np.abs(delta).max(1)<=CFG['max_step_m'])
    print("Timing min/max:", dt.min(), dt.max())
    print("Maximum movement mm:", np.abs(delta).max()*1000)
    print("Invalid samples:", np.sum(~valid))
    if not valid.all(): raise ValueError('Timing gap or oversized movement; discard and record more slowly')
    if not (np.any(grips==0) and np.any(grips==1)): raise ValueError('Annotate both open and closed phases with G')
    if not (np.linalg.norm(delta,axis=1)>CFG['min_motion_m']).any(): raise ValueError('No meaningful motion recorded')
    actions=np.column_stack([delta,grips[1:]]).astype(np.float32)
    root=ROOT/'data'; root.mkdir(exist_ok=True)
    ids=[int(f.stem.split('_')[1]) for f in root.glob('demo_*.npz')]
    path=root/f'demo_{max(ids,default=-1)+1:04d}.npz'
    np.savez_compressed(path,images=images[:-1],states=states[:-1],actions=actions,instruction=f'pick up the {colour} cube',colour=colour,teleop='passive',domain='real',capture_config=json.dumps(CFG,sort_keys=True),timestamps=times)
    print('Saved',path,len(actions),'samples',flush=True)

p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['camera','state','record','preview','offline']); p.add_argument('--colour',choices=COLOURS,default='blue'); p.add_argument('--policy',default=str(ROOT/'policy.pt')); p.add_argument('--demo',type=int,default=0); a=p.parse_args()
if a.mode=='offline':
    import torch
    from model import load_policy
    model,tok,ck=load_policy(a.policy)
    if ck.get('domain')!='real' or ck.get('capture_config')!=CFG: raise ValueError('Real checkpoint/config mismatch')
    with np.load(ROOT/'data'/f'demo_{a.demo:04d}.npz') as d:
        if str(d['domain'])!='real' or json.loads(str(d['capture_config']))!=CFG: raise ValueError('Demo/config mismatch')
        text=str(d['instruction']); x=torch.from_numpy(d['images']).permute(0,3,1,2).float()/255; st=torch.from_numpy(d['states']); t=torch.tensor([tok(text)]*len(x))
        with torch.inference_mode(): pred,g=model(x,t,st)
        move=pred.numpy()*ck['max_step_m']; prob=torch.sigmoid(g).numpy(); labels=d['actions']
        print('Recorded-demo replay (not independent test):',text,'samples',len(x),'mean absolute XYZ error (mm)',np.abs(move-labels[:,:3]).mean(0)*1000,'grip agreement',np.mean((prob>.5)==(labels[:,3]>.5)))
        print('First five predictions (m), close probability:'); print(np.column_stack([move,prob])[:5])
    sys.exit(0)
cam=state=None
try:
    if a.mode!='state': cam=Camera()
    if a.mode!='camera': state=State()
    if a.mode=='camera':
        print('Camera only; SPACE saves images; Q exits.')
        while True:
            frame=cam.read(); small=to_model_image(frame,CFG); cv2.imshow('RGB Camera',frame); cv2.imshow('Model input',cv2.resize(cv2.cvtColor(small,cv2.COLOR_RGB2BGR),(320,320),interpolation=cv2.INTER_NEAREST)); k=cv2.waitKey(1)&255
            if k in (ord('q'),27): break
            if k==32:
                cv2.imwrite(str(ROOT/'check_camera.jpg'),frame); cv2.imwrite(str(ROOT/'check_camera_model_input.png'),cv2.cvtColor(small,cv2.COLOR_RGB2BGR)); print('Saved camera images in real/')
    elif a.mode=='state':
        print('Reading libfranka state only. Ctrl+C exits.')
        while True:
            try: print(state.read(),flush=True)
            except Exception as e: print('Waiting:',e,flush=True)
            time.sleep(.1)
    else:
        model=tok=ck=None
        if a.mode=='preview':
            import torch
            from model import load_policy
            model,tok,ck=load_policy(a.policy)
            if ck.get('domain')!='real' or ck.get('capture_config')!=CFG: raise ValueError('Use a real checkpoint trained with this capture config')
        colour=a.colour; grip=0.; frames=[]; recording=False; next_sample=0.; last_print=0.; last_state_sample=None
        print('Manual gripper commands in record mode only; preview remains read-only.')
        grip_proc = None
        grip_cmd = None
        opened = False
        print("O: open | C: grasp blue | SPACE: record | ENTER: save")
        while True:
            frame=cam.read(); now=time.monotonic(); s=None; error=''
            try: s=state.read()
            except Exception as e: error=str(e)
            if recording and s is None: recording=False; frames=[]; print('Discarded: missing/stale state',error)
            if grip_proc is not None and grip_proc.poll() is not None:
                output, _ = grip_proc.communicate()
                print(output, flush=True)
                ok = grip_proc.returncode == 0 and "Success: 1" in output

                if grip_cmd == 'open' and ok:
                    grip = 0.
                    opened = True
                elif grip_cmd == 'grasp' and ok and "Grasped: 1" in output:
                    grip = 1.
                    opened = False
                else:
                    opened = False
                    recording = False
                    frames = []
                    print("Gripper command failed: recording discarded")

                grip_proc = None
                grip_cmd = None

            text=f'pick up the {colour} cube'; lines=[text,'READ ONLY | '+('REC' if recording else 'idle'),f'G label: {int(grip)}  samples: {len(frames)}',error[:80] if s is None else f'XYZ {s[:3].round(3)}']
            if recording and now>=next_sample and s is not None and state.sample_time != last_state_sample:
                frames.append((now,to_model_image(frame,CFG),s.copy(),grip)); next_sample=now+1/CFG['rate_hz']-.012; last_state_sample=state.sample_time
            if model is not None and s is not None:
                x=torch.from_numpy(to_model_image(frame,CFG)).permute(2,0,1)[None].float()/255
                with torch.inference_mode(): d,g=model(x,torch.tensor([tok(text)]),torch.from_numpy(s)[None])
                move=d[0].numpy()*ck['max_step_m']; prob=float(torch.sigmoid(g[0])); lines.append(f'Predicted mm {np.round(move*1000,1)} close {prob:.2f}')
                if now-last_print>1: print(text,move,prob,flush=True); last_print=now
            if a.mode == 'record':
                lines.append('O: Open | C: Grasp | ENTER: Save')
                if grip_proc is not None:
                    lines.append('Gripper command running')
            view=frame.copy(); put_text(view,lines); cv2.imshow('MiniVLA real capture',view); k=cv2.waitKey(1)&255
            if k in (ord('q'),27):
                if grip_proc is not None:
                    print("Gripper command still running")
                    continue
                break
            if not recording and 49<=k<54: colour=COLOURS[k-49]
            if a.mode=='record':
                if k in (ord('o'), ord('c')):
                    if grip_proc is not None:
                        print("Wait for current gripper command")
                    elif s is None:
                        print("No fresh robot feedback")
                    elif k == ord('c') and (colour != 'blue' or not opened):
                        print("Select blue and open gripper first")
                    else:
                        grip_cmd = 'open' if k == ord('o') else 'grasp'
                        args = [str(ROOT.parent / 'gripper_control'),
                                grip_cmd, '0.02']
                        if grip_cmd == 'grasp':
                            args.append('5')
                        opened = False
                        grip_proc = subprocess.Popen(
                            args, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)

                elif k==32 and not recording and s is not None and opened and grip_proc is None and colour=='blue':
                    frames=[]; grip=0.; recording=True; next_sample=0.; last_state_sample=None

                elif k==ord('g'):
                    print("Grasp label now uses gripper feedback")
                elif k in (10,13) and recording and grip_proc is None:
                    recording=False
                    try: save_demo(frames,colour)
                    except ValueError as e: print('Discarded:',e)
                    frames=[]
                elif k==ord('x'): recording=False; frames=[]
                if recording and len(frames)>600: recording=False; frames=[]; print('Discarded: 60 s recording limit')
except KeyboardInterrupt: pass
finally:
    if state is not None: state.close()
    if cam is not None: cam.close()
    cv2.destroyAllWindows()
