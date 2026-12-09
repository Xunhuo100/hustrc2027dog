"""Isaac Lab 2.0 viewer / simple contact probe. Run via isaaclab.sh -p."""
import argparse
from pathlib import Path
from isaaclab.app import AppLauncher

parser=argparse.ArgumentParser()
parser.add_argument('--probe',action='store_true',help='Drop balls on wall, bridge, platform and tire hole/tread')
parser.add_argument('--steps',type=int,default=1000)
AppLauncher.add_app_launcher_args(parser)
args=parser.parse_args()
launcher=AppLauncher(args)
app=launcher.app

import json
import numpy as np
import isaaclab.sim as sim_utils
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.api.objects import DynamicSphere

root=Path(__file__).resolve().parent
sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.005,device=args.device))
add_reference_to_stage(str(root/'rc2027_obstacle_map.usda'),'/World/Map')
# SimulationContext owns the one physics scene; map PhysicsScene is for direct GUI opening.
sim.stage.GetPrimAtPath('/World/Map/PhysicsScene').SetActive(False)
sim.set_camera_view([9,-12,12],[0,0,0])
probes=[]
if args.probe:
 # Tire coordinates are transformed from local mesh center; radius 20 mm fits 330 mm hole.
 from pxr import Usd, UsdGeom
 stage=sim.stage
 tire=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Map/Obstacles/tires/Visuals/part_0'))
 v=np.array(tire.GetPointsAttr().Get()); c=(v.min(0)+v.max(0))/2
 import math
 positions=[('wall',[.65,1.9,1],.32),('bridge',[-2.1,1.9,1],.12),
  ('stones',[2.9,1.9,1],.22),('tire_hole',[float(c[0]-1.85),float(c[1]-1.85),1],.02),
  ('tire_tread',[float(c[0]-1.85+.22),float(c[1]-1.85),1],.185)]
 for name,pos,expected in positions:
  ball=DynamicSphere(prim_path='/World/Probes/'+name,name=name,position=np.array(pos),radius=.02,mass=.1,color=np.array([.1,.3,.9]))
  probes.append((name,ball,expected))
try:
 sim.reset()
 for name,ball,expected in probes: ball.initialize()
 step=0
 while app.is_running() and (not args.headless or step<args.steps):
  sim.step(); step+=1
  if args.probe and step>=args.steps: break
 if args.probe:
  result=[]
  for name,ball,expected in probes:
   pos,_=ball.get_world_pose(); z=float(pos[2]); result.append({'probe':name,'z_m':z,'expected_z_m':expected,'passed':abs(z-expected)<.025})
  report={'passed':all(r['passed'] for r in result),'checks':result,'steps':step,'note':'Basic contact smoke test only; no robot/task acceptance.'}
  (root/'isaac_contact_result.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
  print(json.dumps(report,indent=2))
  if not report['passed']: raise RuntimeError('Map contact probe failed; inspect isaac_contact_result.json')
finally:
 app.close()
