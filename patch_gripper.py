from pathlib import Path
import shutil

p = Path("7_real_capture.py")
src = p.read_text()

if "GRIPPER_CONTROL_ENABLED" in src:
    raise SystemExit("Patch already installed")

shutil.copy2(p, "7_real_capture_before_gripper.py")

def replace(old, new):
    global src
    if src.count(old) != 1:
        raise RuntimeError("Unexpected source: " + old)
    src = src.replace(old, new, 1)

replace(
    "import argparse, sys, time, json",
    """import argparse, sys, time, json
import subprocess
# GRIPPER_CONTROL_ENABLED"""
)

replace(
    "        while True:\n            frame=cam.read(); now=time.monotonic(); s=None; error=''",
    """        grip_proc = None
        grip_cmd = None
        opened = False
        print("O: open | C: grasp blue | SPACE: record | ENTER: save")
        while True:
            frame=cam.read(); now=time.monotonic(); s=None; error=''"""
)

replace(
    "            text=f'pick up the {colour} cube'; lines=",
    """            if grip_proc is not None and grip_proc.poll() is not None:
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

            text=f'pick up the {colour} cube'; lines="""
)

replace(
    "            view=frame.copy(); put_text(view,lines);",
    """            if a.mode == 'record':
                lines.append('O: Open | C: Grasp | ENTER: Save')
                if grip_proc is not None:
                    lines.append('Gripper command running')
            view=frame.copy(); put_text(view,lines);"""
)

replace(
    """            if k in (ord('q'),27): break
            if not recording and 49<=k<54:""",
    """            if k in (ord('q'),27):
                if grip_proc is not None:
                    print("Gripper command still running")
                    continue
                break
            if not recording and 49<=k<54:"""
)

replace(
    """                if k==32 and not recording and s is not None: frames=[]; grip=0.; recording=True; next_sample=0.; last_state_sample=None
                elif k==ord('g') and recording: grip=1.-grip""",
    """                if k in (ord('o'), ord('c')):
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
                    print("Grasp label now uses gripper feedback")"""
)

replace(
    "                elif k in (10,13) and recording:",
    "                elif k in (10,13) and recording and grip_proc is None:"
)

replace(
    "        print('NO ROBOT COMMANDS. 1–5 target, SPACE start, G annotate desired grip, ENTER save, X discard, Q quit.')",
    "        print('Manual gripper commands in record mode only; preview remains read-only.')"
)

src = src.replace(
    "MiniVLA real read-only",
    "MiniVLA real capture"
)

compile(src, str(p), "exec")
p.write_text(src)
print("PATCH SUCCESSFUL")
