"""Windows rendering of live Isaac Gym state. Never steps MuJoCo physics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT/'unitree_rl_gym-main/resources/terrains/rc2027'
VIEW_ASSET = ROOT/'.rc2027-live/viewer-assets'


def build_model():
    VIEW_ASSET.mkdir(parents=True,exist_ok=True)
    preview = ROOT/'.go2-mujoco-preview'
    tree = ET.parse(preview/'go2.xml')
    xml = tree.getroot()
    xml.set('model','RC2027 Live Isaac Gym Training')
    world = xml.find('worldbody')
    base = world.find("body[@name='preview_mount']/body[@name='base']")
    if base is None:
        raise ValueError('Official Go2 preview base body not found')
    for child in list(world):
        world.remove(child)
    world.append(base)
    ET.SubElement(base,'freejoint',name='live_root')
    for mesh in xml.findall('asset/mesh'):
        shutil.copy2(preview/mesh.get('file'),VIEW_ASSET/mesh.get('file'))
    # Rendering only: contacts, actuation and integration are performed by Gym.
    for geom in xml.findall('.//geom'):
        geom.set('contype','0')
        geom.set('conaffinity','0')
    option = ET.SubElement(xml,'option')
    ET.SubElement(option,'flag',contact='disable')
    visual = ET.SubElement(xml,'visual')
    ET.SubElement(visual,'global',offwidth='1280',offheight='800')
    ET.SubElement(visual,'headlight',diffuse='.7 .7 .7',ambient='.35 .35 .35')
    ET.SubElement(world,'light',pos='0 0 8',dir='0 0 -1',directional='true')
    materials = {'ground':'.78 .69 .20 1','tires':'.045 .045 .045 1',
                 'rubble_pit':'.38 .22 .10 1','wall':'.55 .62 .45 1',
                 'height_frame':'.35 .55 .18 1'}
    manifest = json.loads((ASSET/'manifest.json').read_text())
    asset = xml.find('asset')
    with np.load(ASSET/'collision_meshes.npz',allow_pickle=False) as data:
        for mesh in manifest['meshes']:
            key = mesh['key']
            vertices = data[key+'_vertices'].astype('<f4')
            faces = data[key+'_triangles'].astype('<i4')
            file = VIEW_ASSET/(key+'.msh')
            with file.open('wb') as handle:
                handle.write(struct.pack('<4i',len(vertices),0,0,len(faces)))
                handle.write(vertices.tobytes())
                handle.write(faces.tobytes())
            ET.SubElement(asset,'mesh',name=key,file=file.name,maxhullvert='64')
            ET.SubElement(world,'geom',name='course_'+mesh['name'],type='mesh',mesh=key,
                          rgba=materials.get(mesh['name'],'.25 .52 .12 1'),
                          group='2',contype='0',conaffinity='0')
    path = VIEW_ASSET/'live_course.xml'
    tree.write(path,encoding='utf-8')
    os.chdir(VIEW_ASSET)
    model = mujoco.MjModel.from_xml_path(path.name)
    if model.nq != 19:
        raise ValueError('Expected free Go2 root + 12 joints, got nq='+str(model.nq))
    return model


def apply_snapshot(model, data, snapshot, index):
    root = snapshot['root_states_xyzw'][index]
    if not np.isfinite(root).all():
        raise ValueError('Invalid live base pose')
    data.qpos[:3] = root[:3]
    data.qpos[3:7] = [root[6],root[3],root[4],root[5]]
    for name,value in zip(snapshot['dof_names'],snapshot['joint_positions'][index]):
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if joint < 0:
            raise ValueError('Unknown live joint '+name)
        data.qpos[model.jnt_qposadr[joint]] = value
    data.time = snapshot['sim_time']
    mujoco.mj_forward(model,data)


def run_viewer(state_path, seconds=0, request_stop=True, trainer=None):
    state_path = Path(state_path).resolve()
    model = build_model()
    data = mujoco.MjData(model)
    data.qpos[2] = .42
    data.qpos[3] = 1
    mujoco.mj_forward(model,data)
    controls = {'environment':0,'follow':True,'overview':False}

    def key_callback(key):
        if 49 <= key <= 56:
            controls['environment'] = key-49
            controls['follow'] = True
            controls['overview'] = False
        elif key == 77:  # M
            controls['follow'] = False
            controls['overview'] = True
        elif key == 70:  # F
            controls['follow'] = True
            controls['overview'] = False

    snapshot, sequence, frames = None, -1, 0
    start = time.monotonic()
    report = state_path.with_suffix('.viewer.json')
    print('Opening Windows live monitor; poses come from Isaac Gym, no MuJoCo stepping.',flush=True)
    try:
        with mujoco.viewer.launch_passive(model,data,key_callback=key_callback,
                                         show_left_ui=False,show_right_ui=False) as viewer:
            viewer.cam.distance = 3.2
            viewer.cam.azimuth = 130
            viewer.cam.elevation = -30
            viewer.opt.geomgroup[0] = 0
            while viewer.is_running() and (not seconds or time.monotonic()-start < seconds):
                tick = time.monotonic()
                try:
                    incoming = json.loads(state_path.read_text(encoding='utf-8'))
                    if incoming['schema'] != 1:
                        raise ValueError('Unknown live-state schema')
                    snapshot = incoming
                except (OSError,json.JSONDecodeError):
                    pass
                if trainer is not None and trainer.poll() is not None:
                    if snapshot is None:
                        raise RuntimeError('Trainer exited before publishing state; inspect training.log beside the state file')
                    if snapshot['status'] == 'running':
                        snapshot['status'] = 'error: trainer exited'
                if snapshot:
                    index = min(controls['environment'],snapshot['num_envs']-1)
                    with viewer.lock():
                        apply_snapshot(model,data,snapshot,index)
                        if controls['overview']:
                            viewer.cam.lookat[:] = [0,0,.1]
                            viewer.cam.distance = 14
                            viewer.cam.azimuth = 90
                            viewer.cam.elevation = -65
                            controls['overview'] = False
                        elif controls['follow']:
                            viewer.cam.lookat[:] = data.qpos[:3]
                            if viewer.cam.distance > 10:
                                viewer.cam.distance = 3.2
                                viewer.cam.elevation = -30
                    metric = snapshot['metrics']
                    age = max(0,time.time()-snapshot['timestamp'])
                    state = snapshot['status'].upper()
                    if state == 'RUNNING' and age > 5:
                        state = 'WAITING FOR TRAINER'
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                                      mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      'RC2027 LIVE TRAINING\nPhysics / PPO\nStatus\nIteration\nEnvironment\nStation\nState age\nView controls',
                                      'Actual Isaac Gym poses\nIsaac Gym / rsl_rl (CPU)\n'+state+
                                      '\n'+str(metric.get('iteration',0))+
                                      '\n'+str(index+1)+' / '+str(snapshot['num_envs'])+
                                      '\n'+snapshot['stations'][index]+
                                      '\n%.2f s\n1-8 select | M map | F follow'%age))
                    if sequence != snapshot['sequence']:
                        sequence = snapshot['sequence']
                        if frames % 30 == 0:
                            report.write_text(json.dumps({'frames':frames,'sequence':sequence,
                                'iteration':metric.get('iteration',0),'state_age_s':age,
                                'status':state,'pose_applied':data.qpos.tolist()}),encoding='utf-8')
                else:
                    viewer.set_texts((None,None,'RC2027 live monitor','Waiting for Isaac Gym training to start...'))
                viewer.sync()
                frames += 1
                if frames == 100:
                    print('Live viewer healthy: 100 frames; state sequence='+str(sequence),flush=True)
                time.sleep(max(0,1/30-(time.monotonic()-tick)))
    finally:
        if request_stop:
            state_path.with_suffix('.stop').write_text('Live window closed',encoding='utf-8')
    return {'frames':frames,'sequence':sequence,'snapshot_received':snapshot is not None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state',type=Path)
    parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--no-stop',action='store_true')
    args = parser.parse_args()
    print(run_viewer(args.state,args.seconds,not args.no_stop),flush=True)
