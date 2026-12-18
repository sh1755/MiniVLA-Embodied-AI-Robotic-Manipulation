from pathlib import Path
import shutil

p = Path("7_real_capture.py")
src = p.read_text()

if "UNIFIED_BRIDGE_ENABLED" in src:
    raise SystemExit("Already patched")

shutil.copy2(p, "7_real_capture_unified_backup.py")

start = src.index("class State:")
end = src.index("def save_demo", start)

src = src[:start] + '''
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


''' + src[end:]

def replace(old, new):
    global src
    if src.count(old) != 1:
        raise RuntimeError("Source mismatch: " + old)
    src = src.replace(old, new, 1)

replace(
    "        while True:\\n            frame=cam.read(); now=time.monotonic(); s=None; error=''".replace("\\n", "\n"),
    """        opened = False
        while True:
            frame=cam.read(); now=time.monotonic(); s=None; error=''"""
)

replace(
    "            text=f'pick up the {colour} cube'; lines=",
    """            if state.result is not None and s is not None:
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

            text=f'pick up the {colour} cube'; lines="""
)

replace(
    "            view=frame.copy(); put_text(view,lines);",
    """            if a.mode == 'record':
                lines.append('O: Open | C: Grasp | ENTER: Save')
                lines.append('Ready' if opened else 'Open first')
                if state.pending is not None:
                    lines.append('Gripper command active')
            view=frame.copy(); put_text(view,lines);"""
)

replace(
    """            if k in (ord('q'),27): break
            if not recording and 49<=k<54:""",
    """            if k in (ord('q'),27):
                if state.pending is not None:
                    print("Command active; use physical safety controls if necessary")
                    continue
                break
            if not recording and 49<=k<54:"""
)

replace(
    """                if k==32 and not recording and s is not None: frames=[]; grip=0.; recording=True; next_sample=0.; last_state_sample=None
                elif k==ord('g') and recording: grip=1.-grip""",
    """                if k==ord('o') and s is not None and not recording:
                    if state.command('o'):
                        opened = False

                elif k==ord('c') and s is not None and recording and opened and colour=='blue':
                    if state.command('c'):
                        opened = False

                elif k==32 and not recording and s is not None and opened and state.pending is None and colour=='blue':
                    frames=[]; grip=0.; recording=True; next_sample=0.; last_state_sample=None

                elif k==ord('g'):
                    print("Automatic gripper label enabled")"""
)

replace(
    "                elif k in (10,13) and recording:",
    "                elif k in (10,13) and recording and state.pending is None and s is not None and state.grasped==1 and grip==1:"
)

src = src.replace(
    "READ ONLY | ",
    "UNIFIED | "
).replace(
    "MiniVLA real read-only",
    "MiniVLA unified capture"
)

src = src.replace(
    "NO ROBOT COMMANDS. 1–5 target, SPACE start, G annotate desired grip, ENTER save, X discard, Q quit.",
    "Manual gripper control enabled in record mode only."
)

compile(src, str(p), "exec")
p.write_text(src)
print("UNIFIED PATCH SUCCESSFUL")
