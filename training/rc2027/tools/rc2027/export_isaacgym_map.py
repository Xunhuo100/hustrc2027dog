"""Export composed USD static colliders; run in the separate map-tools venv."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade


def geometry(prim):
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        triangles, offset = [], 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            for j in range(1, count - 1):
                triangles.append((indices[offset], indices[offset+j], indices[offset+j+1]))
            offset += count
        faces = np.asarray(triangles, dtype=np.int64)
        if mesh.GetOrientationAttr().Get() == 'leftHanded':
            faces = faces[:, ::-1]
    elif prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        vertices = np.array([(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
                             (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)], dtype=float)*size/2
        faces = np.array([(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
                          (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)])
    elif prim.IsA(UsdGeom.Cylinder):
        shape = UsdGeom.Cylinder(prim)
        radius, height = shape.GetRadiusAttr().Get(), shape.GetHeightAttr().Get()
        n = 64
        angle = np.arange(n)*2*np.pi/n
        ring = np.column_stack((radius*np.cos(angle), radius*np.sin(angle)))
        vertices = np.concatenate((np.column_stack((ring, np.full(n,-height/2))),
                                   np.column_stack((ring, np.full(n,height/2))),
                                   [[0,0,-height/2],[0,0,height/2]]))
        faces = []
        for i in range(n):
            j = (i+1)%n
            faces.extend([(i,j,n+j),(i,n+j,n+i),(2*n,j,i),(2*n+1,n+i,n+j)])
        faces = np.array(faces)
        axis = shape.GetAxisAttr().Get()
        if axis == 'X':
            vertices = vertices[:, [2,0,1]]
        elif axis == 'Y':
            vertices = vertices[:, [1,2,0]]
    else:
        raise ValueError('Unsupported collider: '+str(prim.GetPath()))
    return vertices, faces


def _export(source, output):
    stage = Usd.Stage.Open(str(source/'rc2027_obstacle_map.usda'))
    if stage is None or stage.GetCompositionErrors():
        raise ValueError('Cannot compose USD stage')
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert UsdGeom.GetStageUpAxis(stage) == 'Z'
    cache = UsdGeom.XformCache()
    groups, colliders = {}, []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        path = str(prim.GetPath())
        name = path.split('/')[3] if path.startswith('/World/Obstacles/') else 'ground'
        vertices, triangles = geometry(prim)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        vertices = (np.column_stack((vertices, np.ones(len(vertices)))) @ matrix)[:, :3]
        if np.linalg.det(matrix[:3,:3]) < 0:
            triangles = triangles[:, ::-1]
        assert np.isfinite(vertices).all()
        assert triangles.min() >= 0 and triangles.max() < len(vertices)
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        physics = UsdPhysics.MaterialAPI(material.GetPrim())
        friction = (float(physics.GetStaticFrictionAttr().Get()),
                    float(physics.GetDynamicFrictionAttr().Get()),
                    float(physics.GetRestitutionAttr().Get()))
        key = (name, friction)
        groups.setdefault(key, []).append((vertices, triangles))
        colliders.append({'path':path, 'obstacle':name,
                          'bounds':[vertices.min(0).tolist(),vertices.max(0).tolist()]})
    output.mkdir(parents=True, exist_ok=True)
    arrays, meshes = {}, []
    for index, ((name, friction), parts) in enumerate(sorted(groups.items())):
        verts, faces, offset = [], [], 0
        for v, f in parts:
            verts.append(v); faces.append(f+offset); offset += len(v)
        v = np.concatenate(verts).astype(np.float32)
        f = np.concatenate(faces).astype(np.uint32)
        prefix = 'mesh_'+str(index)
        arrays[prefix+'_vertices'], arrays[prefix+'_triangles'] = v, f
        meshes.append({'key':prefix, 'name':name, 'static_friction':friction[0],
                       'dynamic_friction':friction[1], 'restitution':friction[2],
                       'vertices':len(v), 'triangles':len(f),
                       'bounds':[v.min(0).tolist(),v.max(0).tolist()]})
    np.savez_compressed(output/'collision_meshes.npz', **arrays)
    manifest = {'units':'metres', 'up_axis':'Z', 'layout_is_official':False,
                'collider_count':len(colliders), 'meshes':meshes, 'colliders':colliders,
                'sources':{str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(source.rglob('*.usda'))}}
    manifest['mesh_sha256'] = hashlib.sha256((output/'collision_meshes.npz').read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'colliders':len(colliders), 'mesh_groups':len(meshes),
                      'triangles':sum(m['triangles'] for m in meshes), 'output':str(output)},indent=2))


def export(source, output):
    # Some Windows OpenUSD builds fail under a Unicode working directory even
    # with a relative filename. Compose from an ASCII temporary directory;
    # Python/NumPy can still write the final asset into the original workspace.
    with tempfile.TemporaryDirectory(prefix='rc2027-usd-') as staging:
        staged = Path(staging)/'source'
        shutil.copytree(source,staged)
        _export(staged,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
