"""Windows MuJoCo preview of the official repository's Go2 URDF (no policy)."""
from pathlib import Path
import time
import os
import xml.etree.ElementTree as ET
import mujoco
import mujoco.viewer
import trimesh

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'unitree_rl_gym-main/resources/robots/go2'
OUT = ROOT / '.go2-mujoco-preview'
OUT.mkdir(exist_ok=True)
urdf = ET.parse(SOURCE / 'urdf/go2.urdf').getroot()
for mesh in urdf.findall('.//mesh'):
    source = (SOURCE / 'urdf' / mesh.attrib['filename']).resolve()
    target = OUT / (source.stem + '.stl')
    if not target.exists():
        trimesh.load(source, force='mesh').export(target)
    mesh.set('filename', target.name)
extension = ET.SubElement(urdf, 'mujoco')
ET.SubElement(extension, 'compiler', discardvisual='false', fusestatic='false')
urdf_path = OUT / 'go2.urdf'
ET.ElementTree(urdf).write(urdf_path, encoding='utf-8')
os.chdir(OUT)
model = mujoco.MjModel.from_xml_path(urdf_path.name)
converted = OUT / 'go2.xml'
mujoco.mj_saveLastXML(converted.name, model)
xml = ET.parse(converted)
world = xml.getroot().find('worldbody')
base = ET.Element('body', name='preview_mount', pos='0 0 0.38')
for child in list(world):
    world.remove(child)
    base.append(child)
world.append(base)
ET.SubElement(world, 'geom', name='floor', type='plane', size='4 4 .1', rgba='.32 .36 .4 1', group='1')
ET.SubElement(world, 'light', pos='0 -2 3', dir='0 0 -1')
xml.write(converted, encoding='utf-8')
model = mujoco.MjModel.from_xml_path(converted.name)
data = mujoco.MjData(model)
for i in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ''
    data.qpos[model.jnt_qposadr[i]] = -1.5 if 'calf' in name else .8 if 'thigh' in name else 0
mujoco.mj_forward(model, data)
print('Official Go2 model loaded; opening Windows MuJoCo viewer.', flush=True)
with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0, .25]
    viewer.cam.distance = 1.6
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20
    viewer.opt.geomgroup[0] = 0
    frames = 0
    while viewer.is_running():
        viewer.sync()
        frames += 1
        if frames == 100:
            print('Viewer healthy: 100 refreshes completed.', flush=True)
        time.sleep(.02)
