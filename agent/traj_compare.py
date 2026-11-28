"""离线比较 agent 的原分段走法和 v3 平滑轨迹（approach、carry），用手教表 20 个位置。

    $V agent/traj_compare.py [加速度上限，默认 1200]
"""

import sys
_A=sys.argv[1:] ; sys.argv=["x"]
import sys, json, time
import numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import robot, traj
from grasp_map import GraspMap, load
V, Vs, A = robot.VMAX, robot.VSLOW, float(_A[0]) if _A else 1200.0
gm=GraspMap(load())
pts=load()
rows=[]; keep=None
for p in pts:
    xy=np.array(p['box']['center_ref']); a=p['box']['angle_ref']
    st=dict(target=dict(center_ref=xy.tolist(),angle_ref=a),offset=[0,0])
    hover,grasp,_=robot._target_poses(st)
    park=np.array(robot.PARK,float)
    # approach：park → 高处 → 上方（原来：raised 用 VMAX，最后一段 VSLOW）
    wa=[park, robot.raised(hover), hover]
    old_a=traj.stop_and_go_time([wa[0],wa[1]],V)+traj.stop_and_go_time([wa[1],wa[2]],Vs)
    t0=time.perf_counter(); ta,qa=traj.plan(wa,V,A,seg_scale=[1.0,0.5]); ca=time.perf_counter()-t0
    # carry：夹取 → 离桌约 2 cm（检查点）→ 平移高度 → CARRY_MID → CARRY_PRE（抬高 0.3 UP 留余量）→ RELEASE
    g=1860; w=grasp[4]
    G=np.array([*grasp[:5],g],float)
    chk=G+0.4*robot.UP
    hi=np.array([*robot.raised(hover)[:5],g],float)
    mid=np.array([*robot.CARRY_MID,w,g],float); pre=np.array([*robot.CARRY_PRE,w,g],float)+0.3*robot.UP*np.array([1,1,1,1,0,0]); rel=np.array([*robot.RELEASE,w,g],float)
    wc=[G,chk,hi,mid,pre,rel]
    # 原来：lift(grasp→hover, VSLOW) + place(raised VSLOW, MID VMAX, PRE VMAX, RELEASE VSLOW)
    hv=np.array([*hover[:5],g],float)
    old_c=(traj.stop_and_go_time([G,hv],Vs)+traj.stop_and_go_time([hv,np.array([*robot.raised(hover)[:5],g])],Vs)
           +traj.stop_and_go_time([hi,mid,np.array([*robot.CARRY_PRE,w,g])],V)+traj.stop_and_go_time([np.array([*robot.CARRY_PRE,w,g]),rel],Vs))
    t0=time.perf_counter(); tc,qc=traj.plan(wc,V,A,seg_scale=[0.5,0.5,1,1,0.5]); cc=time.perf_counter()-t0
    dev_a=traj.deviation(wa,qa); dev_c=traj.deviation(wc,qc)
    vel=np.abs(np.diff(qc[:,:5],axis=0)).max()*traj.RATE
    acc=np.abs(np.diff(qc[:,:5],2,axis=0)).max()*traj.RATE**2
    rows.append((old_a,ta[-1],old_c,tc[-1],dev_a,dev_c,vel,acc,ca*1000,cc*1000))
    if keep is None: keep=dict(ta=ta,qa=qa,tc=tc,qc=qc,wa=np.array(wa),wc=np.array(wc))
R=np.array(rows)
names=['approach old s','approach new s','carry old s','carry new s','dev approach','dev carry','max vel','max acc','plan ms approach','plan ms carry']
for i,nm in enumerate(names): print(f"{nm:18s} median {np.median(R[:,i]):8.2f}  min {R[:,i].min():8.2f}  max {R[:,i].max():8.2f}")
np.savez(str(Path(__file__).resolve().parent.parent/'outputs'/'agent_traj_example.npz'),**keep)
