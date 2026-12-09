"""NumPy-only runtime asset loader; OpenUSD is only needed for conversion."""
import hashlib
import json
from pathlib import Path

import numpy as np
from isaacgym import gymapi

from legged_gym import LEGGED_GYM_ROOT_DIR

ASSET_DIR = Path(LEGGED_GYM_ROOT_DIR)/'resources/terrains/rc2027'


def load_meshes():
    manifest = json.loads((ASSET_DIR/'manifest.json').read_text(encoding='utf-8'))
    asset = ASSET_DIR/'collision_meshes.npz'
    if hashlib.sha256(asset.read_bytes()).hexdigest() != manifest['mesh_sha256']:
        raise ValueError('RC2027 mesh checksum mismatch; re-export the map')
    result = []
    with np.load(str(asset), allow_pickle=False) as data:
        for meta in manifest['meshes']:
            v = np.ascontiguousarray(data[meta['key']+'_vertices'],dtype=np.float32)
            f = np.ascontiguousarray(data[meta['key']+'_triangles'],dtype=np.uint32)
            if not np.isfinite(v).all() or f.max() >= len(v):
                raise ValueError('Invalid RC2027 triangles')
            result.append((meta,v,f))
    return result


def add_map(gym, sim, meshes, origin):
    for meta, vertices, triangles in meshes:
        params = gymapi.TriangleMeshParams()
        params.nb_vertices, params.nb_triangles = len(vertices),len(triangles)
        params.transform.p = gymapi.Vec3(*[float(x) for x in origin])
        params.static_friction = meta['static_friction']
        params.dynamic_friction = meta['dynamic_friction']
        params.restitution = meta['restitution']
        gym.add_triangle_mesh(sim,vertices.ravel(),triangles.ravel(),params)
