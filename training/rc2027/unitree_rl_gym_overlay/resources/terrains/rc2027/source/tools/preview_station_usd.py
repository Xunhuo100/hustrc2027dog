"""CPU geometry preview from composed USD, not an Isaac render."""
from pathlib import Path
import sys
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom, UsdShade, Gf

def preview(folder):
 folder=Path(folder); s=Usd.Stage.Open(str(folder/'rc2027_obstacle_map.usda'))
 cache=UsdGeom.XformCache(); polys=[]
 for p in s.Traverse():
  if not p.IsA(UsdGeom.Gprim) or UsdGeom.Imageable(p).ComputePurpose()=='guide': continue
  mat,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
  shader=UsdShade.Shader(s.GetPrimAtPath(str(mat.GetPath())+'/Surface'))
  rgb=shader.GetInput('diffuseColor').Get(); color=tuple(int(255*x) for x in rgb)
  if p.IsA(UsdGeom.Mesh):
   o=UsdGeom.Mesh(p); v=np.array(o.GetPointsAttr().Get()); faces=np.array(o.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
  elif p.IsA(UsdGeom.Cube):
   v=np.array([(x,y,z) for z in [-.5,.5] for x,y in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]])
   faces=np.array([(0,1,2),(0,2,3),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
  else: continue
  m=np.array(cache.GetLocalToWorldTransform(p)); world=np.c_[v,np.ones(len(v))]@m; v=world[:,:3]
  for face in faces:
   tri=v[face]; normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]); norm=np.linalg.norm(normal)
   if norm<1e-12: continue
   shade=.65+.35*abs(normal[2])/norm
   polys.append((tri,tuple(int(c*shade) for c in color)))
 im=Image.new('RGB',(1800,950),(242,244,239)); d=ImageDraw.Draw(im)
 def xy(p):return (int(900+p[0]*115),int(475-p[1]*115))
 for tri,c in sorted(polys,key=lambda x:x[0][:,2].mean()): d.polygon([xy(p) for p in tri],fill=c)
 fontpath=Path('C:/Windows/Fonts/msyh.ttc'); font=ImageFont.truetype(str(fontpath),24) if fontpath.exists() else ImageFont.load_default()
 labels={'rubble_pit':'砖木坑','bridge':'单木桥','wall':'高墙','stepping_stones':'梅花桩','ditch':'沟壑组合','tires':'轮胎阵','height_frame':'限高架','slalom':'绕桩'}
 layout=__import__('json').loads((folder/'layout_and_validation.json').read_text(encoding='utf-8'))
 for n,(x,y,z,yaw) in layout['layout_xyz_yaw'].items():
  a,b=xy((x,y)); d.text((a,b-42),labels[n],fill=(20,45,65),font=font,anchor='mm',stroke_width=1,stroke_fill=(250,250,240))
 d.text((900,48),'RC2027  障碍赛训练布局 · 14 m × 6 m',font=font,fill=(25,40,50),anchor='mm')
 d.text((900,90),'按 V1.0 名义尺寸制作；障碍位置为训练方案，非赛前公布布局',font=font,fill=(70,80,90),anchor='mm')
 d.text(xy((0,0)),'启动区1',font=font,fill=(80,20,20),anchor='mm')
 d.text((900,895),'USD 几何俯视预览（非 Isaac 渲染）；砖木填料与轮胎采用静态近似',font=font,fill=(70,80,90),anchor='mm')
 im.save(folder/'map_preview.png')

if __name__=='__main__':preview(sys.argv[1] if len(sys.argv)>1 else 'output/RC2027_Isaac_Map')
