"""Build portable OpenUSD obstacle assets and a rule-dimension training map.

Run with Python + numpy + usd-core. No Isaac/URDF importer is needed.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, UsdLux, Gf, Sdf

GREEN=(.22,.52,.12); RED=(.85,.035,.025); YELLOW=(.95,.82,.08)
LAYOUT={
 'rubble_pit':[-5.4,1.4,0], 'bridge':[-2.1,1.9,90],
 'wall':[.65,1.9,90], 'stepping_stones':[4.25,1.9,0],
 'ditch':[-5.1,-1.5,0], 'tires':[-1.85,-1.85,0],
 'height_frame':[.55,-1.8,0], 'slalom':[4.2,-1.05,0]}

def stage_new(path):
 s=Usd.Stage.CreateNew(str(path)); root=UsdGeom.Xform.Define(s,'/World')
 s.SetDefaultPrim(root.GetPrim()); UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
 UsdGeom.SetStageMetersPerUnit(s,1); UsdPhysics.SetStageKilogramsPerUnit(s,1)
 s.SetStartTimeCode(0); s.SetEndTimeCode(10800); s.SetTimeCodesPerSecond(60)
 s.GetRootLayer().customLayerData={'rules':'2027 legged V1.0, local PDF',
  'layoutStatus':'training proposal; competition arrangement unpublished',
  'runtimeStatus':'OpenUSD checked; Isaac contact tests pending'}
 return s

def material(s,name,color,friction=.8,metal=0):
 p=('/World/Obstacle/Looks/' if s.GetPrimAtPath('/World/Obstacle') else '/World/Looks/')+name; m=UsdShade.Material.Define(s,p)
 sh=UsdShade.Shader.Define(s,p+'/Surface'); sh.CreateIdAttr('UsdPreviewSurface')
 sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
 sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8 if not metal else .25)
 sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(metal))
 m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
 ph=UsdPhysics.MaterialAPI.Apply(m.GetPrim()); ph.CreateStaticFrictionAttr(friction)
 ph.CreateDynamicFrictionAttr(friction); ph.CreateRestitutionAttr(0)
 return m

def bind(obj,mat):
 api=UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()); api.Bind(mat)
 api.Bind(mat,materialPurpose='physics')

def collision(obj):
 UsdPhysics.CollisionAPI.Apply(obj.GetPrim()).CreateCollisionEnabledAttr(True)

def cube(s,path,center,size,mat,coll=True):
 o=UsdGeom.Cube.Define(s,path); o.CreateSizeAttr(1)
 o.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)))
 o.AddScaleOp().Set(Gf.Vec3f(*map(float,size))); bind(o,mat)
 if coll: collision(o)
 return o

def mesh(s,path,v,f,mat,coll=False,convex=False):
 o=UsdGeom.Mesh.Define(s,path); v=np.asarray(v,dtype=float); f=np.asarray(f,dtype=int)
 o.CreatePointsAttr([Gf.Vec3f(*p) for p in v]); o.CreateFaceVertexCountsAttr([3]*len(f))
 o.CreateFaceVertexIndicesAttr(f.ravel().tolist()); o.CreateSubdivisionSchemeAttr('none')
 o.CreateExtentAttr([Gf.Vec3f(*v.min(0)),Gf.Vec3f(*v.max(0))]); bind(o,mat)
 if coll:
  collision(o); UsdPhysics.MeshCollisionAPI.Apply(o.GetPrim()).CreateApproximationAttr('convexHull' if convex else 'none')
 return o

def read_stl(path):
 b=path.read_bytes(); dtype=np.dtype([('normal','<f4',3),('v','<f4',(3,3)),('attr','<u2')])
 a=np.frombuffer(b[84:],dtype=dtype); v=a['v'].reshape(-1,3).astype(float)
 return v,np.arange(len(v)).reshape(-1,3)

def plane(s,path,xy,z,mat):
 x0,y0,x1,y1=xy
 return mesh(s,path,[(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)],[(0,1,2),(0,2,3)],mat)

def dashed_rect(s,path,xy,z,mat):
 x0,y0,x1,y1=xy; k=0
 for a,b in [((x0,y0),(x1,y0)),((x1,y0),(x1,y1)),((x1,y1),(x0,y1)),((x0,y1),(x0,y0))]:
  a=np.array(a); b=np.array(b); length=np.linalg.norm(b-a); n=max(1,math.ceil(length/.12)); d=(b-a)/length
  for j in range(n):
   lo=a+(b-a)*j/n; hi=lo+d*min(.065,length/n*.65); side=np.array([-d[1],d[0]])*.006
   mesh(s,f'{path}/dash_{k}',[(p[0],p[1],z) for p in [lo-side,hi-side,hi+side,lo+side]],[(0,1,2),(0,2,3)],mat); k+=1

def circle(s,path,x,y,z,mat):
 v=[]; f=[]
 for k in range(24):
  if k%2: continue
  for j in range(4):
   a=2*math.pi*(k+j/4)/24; b=2*math.pi*(k+(j+1)/4)/24; i=len(v)
   v.extend([(x+r*math.cos(t),y+r*math.sin(t),z) for r,t in [(.144,a),(.15,a),(.15,b),(.144,b)]])
   f.extend([(i,i+1,i+2),(i,i+2,i+3)])
 mesh(s,path,v,f,mat)

def rubble(s,path,mats,fill_height):
 """Static sampled topography; fill and particle model are training assumptions."""
 rng=np.random.default_rng(2027); counts={}
 # Separate halves of the original CAD diagonal divider; no filling outside L.
 for typ,spacing in [('brick',.065),('bark',.015)]:
  verts=[]; faces=[]; n=0
  for x in np.arange(-.94,.94,spacing):
   for y in np.arange(-.94,.94,spacing):
    if not (x<-.065 or y>.065): continue
    # Stay clear of 50 mm outer fence and diagonal divider, including tile corners.
    half=spacing*.43
    corners=[(x+dx,y+dy) for dx in [-half,half] for dy in [-half,half]]
    if any(abs(a)>.945 or abs(b)>.945 or not(a<-.055 or b>.055) for a,b in corners): continue
    if typ=='brick' and any(a+b>-.045 for a,b in corners): continue
    if typ=='bark' and any(a+b<.045 for a,b in corners): continue
    z=fill_height+rng.uniform(-.018,.025) if typ=='brick' else fill_height+rng.uniform(-.006,.008)
    # Each top tile has vertical sides down to ground, fused into one static triangle mesh.
    h=half if typ=='brick' else rng.uniform(.005,.0074)
    i=len(verts); verts.extend([(x+dx*h,y+dy*h,zz) for zz in [0,z] for dx,dy in [(-1,-1),(1,-1),(1,1),(-1,1)]])
    for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
     faces.extend([(i+q[0],i+q[1],i+q[2]),(i+q[0],i+q[2],i+q[3])])
    n+=1
  mesh(s,path+'/'+typ,verts,faces,mats[typ],True); counts[typ]=n
 return counts

def build_asset(src,out,name,fill_height):
 s=stage_new(out/'obstacles'/f'{name}.usda'); base='/World/Obstacle'
 UsdGeom.Xform.Define(s,base)
 mats={k:material(s,k,c) for k,c in [('green',GREEN),('red',RED),('yellow',YELLOW),('rubber',(.025,.025,.025)),('brick',(.48,.17,.08)),('bark',(.19,.09,.035))]}
 mats['steel']=material(s,'steel',(.55,.58,.6),.6,1)
 link=ET.parse(src/name/f'{name}.urdf').getroot().find('link')
 for i,node in enumerate(link.findall('visual')):
  v,f=read_stl(src/name/node.find('geometry/mesh').attrib['filename'])
  mesh(s,f'{base}/Visuals/part_{i}',v,f,mats['rubber' if name=='tires' else 'green'])
 for i,node in enumerate(link.findall('collision')):
  path=f'{base}/Collisions/'+node.attrib.get('name',f'part_{i}')
  geo=node.find('geometry'); orig=node.find('origin')
  xyz=[float(x) for x in (orig.attrib.get('xyz','0 0 0') if orig is not None else '0 0 0').split()]
  if geo.find('box') is not None:
   obj=cube(s,path,xyz,[float(x) for x in geo.find('box').attrib['size'].split()],mats['green'])
  elif geo.find('cylinder') is not None:
   g=geo.find('cylinder'); obj=UsdGeom.Cylinder.Define(s,path)
   obj.CreateRadiusAttr(float(g.attrib['radius'])); obj.CreateHeightAttr(float(g.attrib['length'])); obj.CreateAxisAttr('Z')
   obj.AddTranslateOp().Set(Gf.Vec3d(*xyz)); bind(obj,mats['green']); collision(obj)
  else:
   v,f=read_stl(src/name/geo.find('mesh').attrib['filename'])
   obj=mesh(s,path,v+xyz,f,mats['green'],True,True)
  # Guide geometry stays available to physics while excluded from default rendering.
  obj.CreatePurposeAttr('guide')
  obj.GetPrim().CreateAttribute('rc:surfaceId',Sdf.ValueTypeNames.String).Set(node.attrib.get('name',str(i)))
 if name=='wall': plane(s,base+'/SteelCap',[-.4,-.04,.4,.04],.30002,mats['steel'])
 if name=='ditch':
  plane(s,base+'/Start2/Paint',[.5,.094545959,1.3,.894545959],.36002,mats['yellow'])
  dashed_rect(s,base+'/Start2/Outline',[.5,.094545959,1.3,.894545959],.36005,mats['red'])
 if name=='slalom':
  for i,(x,y) in enumerate([(-1.75,-.9),(1.65,-1.2),(1.35,1.3)]):
   circle(s,f'{base}/RequiredAreas/area_{i}',x,y,.0002,mats['red'])
 if name=='rubble_pit':
  counts=rubble(s,base+'/Fill',mats,fill_height)
  s.GetDefaultPrim().CreateAttribute('rc:fillAssumption',Sdf.ValueTypeNames.String).Set(json.dumps({'height_m':fill_height,'static_surface_counts':counts}))
 s.GetRootLayer().Save()

def transform_bounds(bounds,x,y,angle):
 lo,hi=np.array(bounds); pts=np.array(list(itertools.product(*zip(lo[:2],hi[:2]))))
 a=math.radians(angle); rot=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
 pts=pts@rot.T+[x,y]; return [*pts.min(0),*pts.max(0)]

def distance(a,b):
 return math.hypot(max(a[0]-b[2],b[0]-a[2],0),max(a[1]-b[3],b[1]-a[3],0))

def build(src,out,fill_height,rules=None):
 out.mkdir(parents=True,exist_ok=True); (out/'obstacles').mkdir(exist_ok=True)
 manifest=json.loads((src/'manifest.json').read_text(encoding='utf-8'))
 for row in manifest: build_asset(src,out,row['name'],fill_height)
 s=stage_new(out/'rc2027_obstacle_map.usda')
 ground=material(s,'Ground',(.85,.75,.16)); red=material(s,'Red',RED)
 cube(s,'/World/Ground',(0,0,-.05),(14,6,.1),ground)
 # Boundary is paint, not an invented physical wall.
 dashed_rect(s,'/World/Boundary',[-7,-3,7,3],.0002,red)
 dashed_rect(s,'/World/Start1',[-.4,-.4,.4,.4],.0002,red)
 scene=UsdPhysics.Scene.Define(s,'/World/PhysicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); scene.CreateGravityMagnitudeAttr(9.81)
 light=UsdLux.DomeLight.Define(s,'/World/Light'); light.CreateIntensityAttr(900)
 camera=UsdGeom.Camera.Define(s,'/World/Overview'); camera.AddTranslateOp().Set(Gf.Vec3d(0,-.01,17)); camera.CreateFocalLengthAttr(22)
 boxes={}; asset_bounds={}; cache=UsdGeom.BBoxCache(0,['default','guide','render'])
 for name,(x,y,angle) in LAYOUT.items():
  asset=Usd.Stage.Open(str(out/'obstacles'/f'{name}.usda'))
  r=cache.ComputeWorldBound(asset.GetPrimAtPath('/World/Obstacle')).ComputeAlignedRange()
  bounds=[list(r.GetMin()),list(r.GetMax())]; asset_bounds[name]=bounds
  obj=UsdGeom.Xform.Define(s,'/World/Obstacles/'+name)
  obj.GetPrim().GetReferences().AddReference(f'./obstacles/{name}.usda','/World/Obstacle')
  obj.AddTranslateOp().Set(Gf.Vec3d(x,y,0)); obj.AddRotateZOp().Set(angle)
  boxes[name]=transform_bounds(bounds,x,y,angle)
 s.GetRootLayer().Save()
 gaps=[{'a':a,'b':b,'clearance_m':distance(boxes[a],boxes[b])} for a,b in itertools.combinations(boxes,2)]
 boundary={n:min(b[0]+7,7-b[2],b[1]+3,3-b[3]) for n,b in boxes.items()}
 assert min(g['clearance_m'] for g in gaps)>=.8-1e-6,gaps
 assert min(boundary.values())>=.6-1e-6,boundary
 rules=rules or Path('2027-legged-rules-v1.pdf')
 if not rules.exists(): rules=Path(__file__).resolve().parents[1]/'rules_reference'/'2027-legged-rules-v1.pdf'
 report={'rules_pdf_sha256':hashlib.sha256(rules.read_bytes()).hexdigest(),
  'rule_version':'2027 V1.0 / 2026-10-08','layout_is_official':False,'units':'metres, Z up',
  'obstacle_count':8,'layout_xyz_yaw':{n:[x,y,0,a] for n,(x,y,a) in LAYOUT.items()},
  'asset_bounds_m':asset_bounds,'world_aabb_m':boxes,'pairwise_aabb_clearances':gaps,
  'boundary_clearances_m':boundary,'min_obstacle_clearance_m':min(g['clearance_m'] for g in gaps),
  'min_boundary_clearance_m':min(boundary.values()),'isaac_runtime_verified':False,
  'assumptions':{'fill_height_m':fill_height,'fill_model':'static rigid surface, no movable fragments',
   'tires':'rigid 48-sector collision per tire, simplified cross-section',
   'friction':.8,'start1_size_m':[.8,.8],
   'start1_size_source':'training choice; obstacle rules do not dimension Start1',
   'slalom_terminal_top_offset_m':.4,'slalom_top_offset_source':'training choice; diagram does not dimension upper endpoint offset',
   'steel_cap':'visual surface, no added collision thickness'}}
 (out/'layout_and_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return report

if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=Path('D:/2027RC/station/RC2027_obstacles'))
 p.add_argument('--output',type=Path,default=Path('output/RC2027_Isaac_Map')); p.add_argument('--fill-height',type=float,default=.10)
 p.add_argument('--rules',type=Path)
 a=p.parse_args(); assert .03<=a.fill_height<=.12
 r=build(a.source,a.output,a.fill_height,a.rules); print(json.dumps({k:r[k] for k in ['obstacle_count','min_obstacle_clearance_m','min_boundary_clearance_m']},indent=2))
