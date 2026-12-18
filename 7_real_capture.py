"""Passive real-camera capture, demonstrations and live policy preview. No actuation."""
import argparse, sys, time, json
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


# UNIFIED_BRIDGE_ENABLED

class State:
    def __init__(self):
        import subprocess
        import threading

        self.latest = None
        self.result = None
        self.pending = None

        self.proc = subprocess.Popen(
            [str(ROOT.parent / "franka_unified_bridge")],
            stdin=subprocess.PIPE,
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
            line = line.strip()

            if line.startswith("RESULT,"):
                self.result = line.split(",")
                print(line, flush=True)
                continue

            try:
                v = np.array(
                    [float(x) for x in line.split(",")],
                    dtype=np.float32
                )

                if v.shape != (5,) or not np.isfinite(v).all():
                    self.latest = None
                    continue

                if not 0 <= v[3] <= 0.09 or v[4] not in (0, 1):
                    self.latest = None
                    continue

                grasped = int(v[4])
                v[3] /= 0.08

                self.latest = (
                    time.monotonic(),
                    v[:4],
                    grasped
                )

            except ValueError:
                self.latest = None

        self.latest = None

    def read(self):
        sample = self.latest

        if self.proc.poll() is not None:
            raise RuntimeError("Bridge stopped")

        if sample is None or time.monotonic() - sample[0] > 0.25:
            raise RuntimeError("No fresh robot feedback")

        self.sample_time = sample[0]
        self.grasped = sample[2]
        return sample[1].copy()

    def command(self, key):
        self.read()

        if self.pending is not None:
            return False

        self.result = None
        self.pending = key

        self.proc.stdin.write(key + chr(10))
        self.proc.stdin.flush()
        return True

    def close(self):
        if self.proc.poll() is None:
            if self.pending is None:
                try:
                    self.proc.stdin.write("q" + chr(10))
                    self.proc.stdin.flush()
                except Exception:
                    pass

            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.terminate()
                self.proc.wait(timeout=3)

        self.worker.join(timeout=2)
        self.proc.stdin.close()
        self.proc.stdout.close()


def save_demo(frames,colour):
    # Each recorded frame is followed by measured motion; G is human annotation, not a command.
    times=np.array([f[0] for f in frames]); images=np.array([f[1] for f in frames]); states=np.array([f[2] for f in frames]); grips=np.array([f[3] for f in frames])
    if len(times)<10: raise ValueError('Too few samples')
    raw = ROOT / 'raw_data'
    raw.mkdir(exist_ok=True)
    raw_path = raw / f'demo_{time.time_ns()}.npz'
    np.savez_compressed(
        raw_path,
        images=images,
        states=states,
        grips=grips,
        timestamps=times,
        colour=colour,
        capture_config=json.dumps(CFG, sort_keys=True)
    )
    print('Raw data saved:', raw_path, flush=True)
    dt=np.diff(times); delta=np.diff(states[:,:3],axis=0)
    # Reject discontinuities instead of silently teaching clipped large actions.
    period=1.0/CFG['rate_hz']
    timing_ok=(dt>=0.5*period)&(dt<=1.5*period)
    motion_ok=np.abs(delta).max(1)<=CFG['max_step_m']
    valid=timing_ok & motion_ok
    print("Timing errors:", np.sum(~timing_ok))
    print("Movement errors:", np.sum(~motion_ok))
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
        print('Manual gripper control enabled in record mode only.')
        opened = False
        while True:
            frame=cam.read(); now=time.monotonic(); s=None; error=''
            try: s=state.read()
            except Exception as e: error=str(e)
            if recording and s is None: recording=False; frames=[]; print('Discarded: missing/stale state',error)
            if state.result is not None and s is not None:
                result = state.result
                state.result = None
                pending = state.pending
                state.pending = None

                expected = {'o':'open', 'c':'grasp'}.get(pending)

                if len(result) == 3 and result[1] == expected and result[2] == '1':
                    if pending == 'o':
                        opened = True
                        grip = 0.
                    elif pending == 'c':
                        opened = False
                        grip = 1.
                else:
                    recording = False
                    frames = []
                    opened = False
                    print("Command failed; recording discarded")

            text=f'pick up the {colour} cube'; lines=[text,'UNIFIED | '+('REC' if recording else 'idle'),f'G label: {int(grip)}  samples: {len(frames)}',error[:80] if s is None else f'XYZ {s[:3].round(3)}']
            if recording and now>=next_sample and s is not None and state.sample_time != last_state_sample:
                frames.append((now,to_model_image(frame,CFG),s.copy(),grip)); next_sample=now+1/CFG['rate_hz']-.012; last_state_sample=state.sample_time
            if model is not None and s is not None:
                x=torch.from_numpy(to_model_image(frame,CFG)).permute(2,0,1)[None].float()/255
                with torch.inference_mode(): d,g=model(x,torch.tensor([tok(text)]),torch.from_numpy(s)[None])
                move=d[0].numpy()*ck['max_step_m']; prob=float(torch.sigmoid(g[0])); lines.append(f'Predicted mm {np.round(move*1000,1)} close {prob:.2f}')
                if now-last_print>1: print(text,move,prob,flush=True); last_print=now
            if a.mode == 'record':
                lines.append('O: Open | C: Grasp | ENTER: Save')
                lines.append('Ready' if opened else 'Open first')
                if s is not None:
                    lines.append(f'Width: {s[3]*80:.2f} mm')
                    lines.append(f'Actual grasp: {state.grasped}')

                if state.pending is not None:
                    lines.append('Gripper command active')
            view=frame.copy(); put_text(view,lines); cv2.imshow('MiniVLA unified capture',view); k=cv2.waitKey(1)&255
            if k in (ord('q'),27):
                if state.pending is not None:
                    print("Command active; use physical safety controls if necessary")
                    continue
                break
            if not recording and 49<=k<54: colour=COLOURS[k-49]
            if a.mode=='record':
                if k==ord('o') and s is not None and not recording:
                    if state.command('o'):
                        opened = False

                elif k==ord('c') and s is not None and recording and opened and colour in COLOURS:
                    if state.command('c'):
                        opened = False

                elif k==32 and not recording and s is not None and opened and state.pending is None and colour in COLOURS:
                    frames=[]; grip=0.; recording=True; next_sample=0.; last_state_sample=None

                elif k==ord('g'):
                    print("Automatic gripper label enabled")
                elif k in (10,13,ord('v')):
                    print("SAVE KEY DETECTED", flush=True)
                    if not recording:
                        print("Not recording")
                    elif state.pending is not None:
                        print("Gripper command still active")
                    elif s is None:
                        print("Robot feedback missing")
                    elif state.grasped != 1:
                        print("Object grasp not confirmed")
                    elif grip != 1:
                        print("Grasp label not confirmed")
                    else:
                        recording=False
                        try:
                            save_demo(frames,colour)
                            print("SAVE SUCCESSFUL")
                        except ValueError as e:
                            print("Discarded:", e)
                        frames=[]
                elif k==ord('x'): recording=False; frames=[]
                if recording and len(frames)>1200: recording=False; frames=[]; print('Discarded: 1200-sample recording limit')
except KeyboardInterrupt: pass
finally:
    if state is not None: state.close()
    if cam is not None: cam.close()
    cv2.destroyAllWindows()
