"""Renders head.obj (from photo_to_textured_head.py) from several angles.

Usage: python tools/render_textured_head.py <dir_with_head.obj> [out.png]
"""

import pathlib
import sys

import mitsuba as mi
import numpy as np

mi.set_variant('llvm_ad_rgb')


def render(mesh_dir, angles=(-60, -30, 0, 30, 60, 180), size=512):
  mesh_dir = pathlib.Path(mesh_dir)
  verts = np.array([list(map(float, l.split()[1:])) for l in
                    open(mesh_dir / 'head.obj') if l.startswith('v ')])
  radius = np.linalg.norm(verts - verts.mean(0), axis=1).max()
  target = verts.mean(0)
  images = []
  for angle in angles:
    a = np.radians(angle)
    dist = radius * 4.2
    origin = target + dist * np.array([np.sin(a), 0.05, np.cos(a)])
    scene = mi.load_dict({
        'type': 'scene',
        'integrator': {'type': 'path', 'max_depth': 3},
        'sensor': {
            'type': 'perspective', 'fov': 30,
            'to_world': mi.ScalarTransform4f().look_at(
                origin=origin.tolist(), target=target.tolist(), up=[0, 1, 0]),
            'film': {'type': 'hdrfilm', 'width': size, 'height': size},
            'sampler': {'type': 'independent', 'sample_count': 32},
        },
        'head': {
            'type': 'obj', 'filename': str(mesh_dir / 'head.obj'),
            'face_normals': False,
            'bsdf': {'type': 'diffuse', 'reflectance': {
                'type': 'bitmap',
                'filename': str(mesh_dir / 'head_texture.png')}},
        },
        'light': {'type': 'constant', 'radiance': 0.9},
        'key': {'type': 'directional', 'direction': [-0.4, -0.3, -1],
                'irradiance': 0.6},
    })
    img = np.asarray(mi.render(scene))
    img = np.clip(img, 0, 1) ** (1 / 2.2)
    images.append((img * 255).astype(np.uint8))
  return np.concatenate(images, axis=1)


if __name__ == '__main__':
  out = sys.argv[2] if len(sys.argv) > 2 else str(
      pathlib.Path(sys.argv[1]) / 'preview.png')
  mi.util.write_bitmap(out, render(sys.argv[1]))
  print('Saved', out)
