"""Run the learned MiniVLA in simulation only.
Examples: --fake --gui; --fake --auto 30 --seed 2027.
Use --gui with automatic evaluation to see both windows; omit it for headless testing.
"""
import argparse, csv, time, re
from pathlib import Path
import cv2, numpy as np, torch
from common import load_config, make_hardware, to_model_image, put_text
from model import load_policy

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--fake', action='store_true', help='Compatibility flag; all runs are simulated')
p.add_argument('--gui', action='store_true'); p.add_argument('--auto', type=int, default=0)
p.add_argument('--instruction', default=''); p.add_argument('--policy', default='policy.pt')
p.add_argument('--seed', type=int, default=2027); p.add_argument('--speed', type=float, default=1.0)
p.add_argument('--max-steps', type=int, default=101); p.add_argument('--log', default='run_results.csv')
a = p.parse_args()
if a.auto < 0 or a.max_steps < 1 or not 0 < a.speed <= 1: p.error('Use nonnegative --auto, positive --max-steps and 0 < --speed <= 1')
# make_hardware uses argv to select the seed and GUI; set default seed explicitly.
import sys
if '--seed' not in sys.argv: sys.argv += ['--seed', str(a.seed)]
cfg=load_config(); colours=cfg['colours']
if not cfg.get('workspace'): p.error('No workspace: train first or fetch the reference checkpoint and config.')
if not Path(a.policy).is_file(): p.error('Checkpoint missing: train first or run fetch_data.py --with-policy.')
lo,hi=np.array(cfg['workspace'])

def target_colour(text):
    words=re.findall(r'[a-z]+',text.lower()); matches=[c for c in colours if c in words]
    if len(matches)!=1: raise ValueError('Use exactly one supported colour: black, white, blue, orange or yellow.')
    return matches[0]

if a.instruction: target_colour(a.instruction)
model,tok,ck=load_policy(a.policy); step=ck['max_step_m']*a.speed
if ck.get('domain') != 'simulation' or ck.get('colours') != colours: p.error('Use a newly trained five-colour simulation checkpoint.')
if ck['image_size'] != cfg['image_size']: p.error('Checkpoint image size differs from config.')
robot,cam=make_hardware(cfg); rng=np.random.default_rng(a.seed)
window='MiniVLA camera'; display=a.gui or not a.auto
if display:
    cv2.namedWindow(window,cv2.WINDOW_NORMAL); cv2.resizeWindow(window,800,600)

def predict(frame,text,state):
    image=torch.from_numpy(to_model_image(frame,cfg)).permute(2,0,1)[None].float()/255
    with torch.no_grad():
        d,g=model(image,torch.tensor([tok(text)]),torch.from_numpy(state)[None])
    return d[0].numpy(),float(torch.sigmoid(g[0]))

stats={c:[0,0] for c in colours}; episode=0; quit_all=False
print('MiniVLA |',a.policy,'| seed',a.seed,'| simulation only')
try:
    new=not Path(a.log).exists() or Path(a.log).stat().st_size==0
    with open(a.log,'a',newline='') as f:
        writer=csv.writer(f)
        if new: writer.writerow(['time','policy','seed','episode','instruction','colour','result','steps','speed','max_steps'])
        while not quit_all and (not a.auto or episode<a.auto):
            colour=target_colour(a.instruction) if a.instruction else colours[episode%len(colours)]
            robot.set_task(colour); robot.home()
            if not a.auto:
                while True:
                    text=a.instruction or f'pick up the {colour} cube'
                    frame=cam.read(); put_text(frame,[text,'1–5 colour  SPACE start  Q quit'])
                    cv2.imshow(window,frame); robot.tick(); k=cv2.waitKey(30)&255
                    if k in (27,ord('q')): quit_all=True; break
                    if k==32: break
                    if not a.instruction and 49 <= k < 49+len(colours): colour=colours[k-49]
                if quit_all: break
            text=a.instruction or (rng.choice(cfg['templates']).format(c=colour) if a.auto else f'pick up the {colour} cube')
            colour=target_colour(text); robot.set_task(colour)  # fixes fixed-instruction mismatch
            target=robot.start_cartesian(); close_votes=open_votes=0; result='fail'
            for n in range(1,a.max_steps+1):
                frame=cam.read(); state=robot.state(); pos=state[:3]; d,prob=predict(frame,text,state)
                move=np.clip(d*step,-step,step)
                base=target if np.linalg.norm(target-pos)<0.03 else pos
                target=np.clip(base+move,lo,hi); robot.set_target(target)
                close_votes=close_votes+1 if prob>0.6 else 0
                open_votes=open_votes+1 if prob<0.2 else 0
                if not robot.grip_closed and close_votes>=2: robot.close_gripper()
                elif robot.grip_closed and open_votes>=3: robot.open_gripper()
                elif robot.grip_closed and robot.gripper_width()<0.008:
                    robot.open_gripper(); target=np.clip(pos+np.array([0,0,0.05]),lo,hi); robot.set_target(target)
                robot.tick()
                if display:
                    view=cv2.resize(frame,(640,480)); put_text(view,[text,f'Episode {episode+1} | step {n}',f'Move cm: {move[0]*100:+.1f}, {move[1]*100:+.1f}, {move[2]*100:+.1f}',f'P(close): {prob:.2f} | ESC/Q stop'])
                    cv2.imshow(window,view); k=cv2.waitKey(1)&255
                    if k in (27,ord('q')): result='stopped'; quit_all=True; break
                if robot.success() and robot.position()[2]>0.2: result='success'; break
            episode+=1
            if result in ('success','fail'): stats[colour][1]+=1; stats[colour][0]+=int(result=='success')
            print(f'Episode {episode}: {text!r} -> {result} after {n} steps',flush=True)
            writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S'),a.policy,a.seed,episode,text,colour,result,n,a.speed,a.max_steps]); f.flush()
except KeyboardInterrupt:
    print('Stopped by user; unfinished episode not counted.')
finally:
    robot.stop(); cam.close(); robot.close()
    if display: cv2.destroyAllWindows()
    success=sum(x[0] for x in stats.values()); total=sum(x[1] for x in stats.values())
    print(f'Completed: {total}; success: {success}; failed: {total-success}; rate: {100*success/total:.1f}%' if total else 'No completed episodes')
    for c,(s,t) in stats.items(): print(f'{c}: {s}/{t}')
    print('Log:',a.log)
