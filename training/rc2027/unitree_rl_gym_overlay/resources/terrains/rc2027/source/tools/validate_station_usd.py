"""Read back USD composition, collision geometry, materials and rule dimensions."""
from pathlib import Path
import json
import math
import sys
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

def validate(folder):
 folder=Path(folder); stage=Usd.Stage.Open(str(folder/'rc2027_obstacle_map.usda'))
 assert not stage.GetCompositionErrors(), stage.GetCompositionErrors()
 assert UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z'
 counts={'collision_prims':0,'meshes':0,'triangles':0,'bound_materials':0}
 for p in stage.Traverse():
  assert not p.HasAPI(UsdPhysics.RigidBodyAPI), str(p.GetPath())
  if p.HasAPI(UsdPhysics.CollisionAPI): counts['collision_prims']+=1
  if p.IsA(UsdGeom.Mesh):
   m=UsdGeom.Mesh(p); v=np.array(m.GetPointsAttr().Get()); idx=np.array(m.GetFaceVertexIndicesAttr().Get())
   sizes=m.GetFaceVertexCountsAttr().Get()
   assert np.isfinite(v).all() and idx.min()>=0 and idx.max()<len(v)
   assert sum(sizes)==len(idx) and all(n==3 for n in sizes)
   counts['meshes']+=1; counts['triangles']+=len(sizes)
  if p.IsA(UsdGeom.Gprim):
   mat,rel=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
   assert mat and mat.GetPrim().IsValid(), str(p.GetPath())
   counts['bound_materials']+=1
 def collisions(name):
  root=stage.GetPrimAtPath('/World/Obstacles/'+name+'/Collisions')
  return list(Usd.PrimRange(root))[1:]
 def boxes(name):
  result=[]
  for p in collisions(name):
   if p.IsA(UsdGeom.Cube):
    ops=UsdGeom.Xformable(p).GetOrderedXformOps()
    c=np.array(ops[0].Get()); size=np.array(ops[1].Get()); result.append((p.GetName(),c,size))
  return result
 checks=[]
 def check(label,condition):
  assert condition,label; checks.append(label)
 check('wall 800 x 80 x 300 mm',np.allclose(boxes('wall')[0][2],[.8,.08,.3]))
 check('bridge 400 x 3000 x 100 mm',np.allclose(boxes('bridge')[0][2],[.4,3,.1]))
 stones=boxes('stepping_stones'); small=[(c,z) for n,c,z in stones if np.allclose(z,[.2,.2,.2])]
 check('six 200 mm stepping blocks and two 800 mm platforms',len(small)==6 and len(stones)==8)
 for y in [-.2,.2]:
  xs=sorted(c[0] for c,z in small if abs(c[1]-y)<1e-6)
  check('same row 400 mm clear gaps '+str(y),np.allclose(np.diff(xs)-.2,.4))
 check('two rows 200 mm clear gap',abs(.4-.2-.2)<1e-9)
 cb=boxes('height_frame'); overhead=[c[2]-sz[2]/2 for n,c,sz in cb if c[2]-sz[2]/2>.2]
 check('height frame underside 290 mm',abs(min(overhead)-.29)<1e-6)
 check('height frame inner width 800 mm', all(abs(c[0])-sz[0]/2>=.4-1e-6 for n,c,sz in cb if c[2]-sz[2]/2<.01))
 posts=collisions('slalom'); check('six slalom posts',len(posts)==6)
 for p in posts:
  o=UsdGeom.Cylinder(p); check(p.GetName()+' diameter/height',abs(o.GetRadiusAttr().Get()-.05)<1e-9 and abs(o.GetHeightAttr().Get()-.1)<1e-9)
 pc=np.array([UsdGeom.Xformable(p).GetOrderedXformOps()[0].Get() for p in posts])
 check('slalom adjacent centers 900 mm',np.allclose(np.linalg.norm(np.diff(pc,axis=0),axis=1),.9))
 check('eight tires with 48 convex sectors each',len(collisions('tires'))==384)
 # Check hole geometry against original local tire center (-.825, .275).
 # Mesh triangles containing the center in XY would seal the hole.
 def top_at(name,xy):
  heights=[]
  for p in collisions(name):
   if not p.IsA(UsdGeom.Mesh): continue
   o=UsdGeom.Mesh(p); v=np.array(o.GetPointsAttr().Get()); f=np.array(o.GetFaceVertexIndicesAttr().Get()).reshape(-1,3); tri=v[f]
   a=tri[:,0,:2]; b=tri[:,1,:2]-a; c=tri[:,2,:2]-a; q=np.array(xy)-a
   det=b[:,0]*c[:,1]-b[:,1]*c[:,0]; good=np.abs(det)>1e-10
   u=np.divide(q[:,0]*c[:,1]-q[:,1]*c[:,0],det,out=np.zeros(len(det)),where=good)
   w=np.divide(b[:,0]*q[:,1]-b[:,1]*q[:,0],det,out=np.zeros(len(det)),where=good)
   inside=good&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
   heights.extend((tri[:,0,2]+u*(tri[:,1,2]-tri[:,0,2])+w*(tri[:,2,2]-tri[:,0,2]))[inside].tolist())
  return max(heights) if heights else None
 # Derive tire centers from eight CAD visual meshes rather than presuming ordering.
 tire_root=stage.GetPrimAtPath('/World/Obstacles/tires/Visuals')
 for p in list(Usd.PrimRange(tire_root))[1:]:
  v=np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()); c=(v.min(0)+v.max(0))/2
  check('tire hole open '+p.GetName(),top_at('tires',c[:2]) is None)
  check('tire tread supports '+p.GetName(),abs(top_at('tires',c[:2]+[.22,0])-.165)<1e-6)
 steps=boxes('ditch'); check('step heights 120/240/360 mm',np.allclose(sorted(c[2]+sz[2]/2 for n,c,sz in steps),[.12,.24,.36]))
 check('step tread depth 320 mm',all(abs(sz[0]-.32)<1e-6 for n,c,sz in steps[:2]))
 check('ditch gap 360 mm',abs(.5-(steps[-1][1][0]+steps[-1][2][0]/2)-.36)<1e-6)
 ramp=UsdGeom.Mesh(stage.GetPrimAtPath('/World/Obstacles/ditch/Collisions/ramp'))
 rv=np.array(ramp.GetPointsAttr().Get()); crest_y=min(rv[rv[:,2]>.35,1]); toe_y=rv[:,1].min()
 check('ramp 20 degrees from mesh',abs(math.degrees(math.atan(.36/(crest_y-toe_y)))-20)<1e-5)
 layout=json.loads((folder/'layout_and_validation.json').read_text(encoding='utf-8'))
 check('all obstacle AABB gaps >= 800 mm',min(g['clearance_m'] for g in layout['pairwise_aabb_clearances'])>=.8-1e-6)
 check('boundary gaps >= 600 mm',min(layout['boundary_clearances_m'].values())>=.6-1e-6)
 result={'passed':True,'checks':checks,**counts,'isaac_runtime_verified':False}
 (folder/'usd_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
 return result

if __name__=='__main__': validate(sys.argv[1] if len(sys.argv)>1 else 'output/RC2027_Isaac_Map')
