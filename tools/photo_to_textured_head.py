r"""Builds a textured 3D GNM Head from a single photo.

Fits GNM Head to the photo with the default single-image Fitter pipeline, then
projects the photo onto the fitted mesh to bake a UV texture (all UDIM tiles
packed side by side into one atlas). Regions the camera cannot see are filled
with the average skin color, blended smoothly into the visible area.

Example:
  python tools/photo_to_textured_head.py --input=me.jpg --output_dir=out/me
Outputs: head.obj / head.mtl / head_texture.png / head.glb / fit_overlay.png
"""

from collections.abc import Sequence

from absl import app
from absl import flags
from absl import logging
import cv2
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.fitter.visualization import gnm_mesh
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import mediapy as media
import numpy as np
import pathlib
import trimesh

_INPUT = flags.DEFINE_string('input', None, 'Path to the input photo.')
_OUTPUT_DIR = flags.DEFINE_string('output_dir', 'out', 'Output directory.')
_TILE = flags.DEFINE_integer('tile_size', 2048, 'Texture size of one UDIM tile.')

_NUM_TILES = 7
_CORNEA_TILES = (1003, 1005)  # Transparent eye exteriors: dropped from export.
# Fallback colors (RGB 0..1) for regions the photo does not show.
_FALLBACK = {1002: (0.92, 0.9, 0.88), 1004: (0.92, 0.9, 0.88),
             1006: (0.9, 0.86, 0.8), 1007: (0.75, 0.42, 0.42)}


def fit(input_path):
  """Runs the default single-image fitting pipeline (as in the example)."""
  sample = sample_data_loader.load_sample(input_path)
  version, variant = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=version, variant=variant,
      preset=catalog.LandmarkModelPreset.VIT_LARGE)
  gmr_model = gmr.GMRModel.from_remote(
      version=version, variant=variant, preset=catalog.GMRModelPreset.VIT_LARGE,
      signature='inference_with_camera_to_image')
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM, version=version, variant=variant)
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
  detector = iterative_detector.IterativeDetector(model=landmark_model)
  builder = collection_builder.CollectionBuilder.from_scenario(
      scenario.Scenario.SINGLE_PERSON_IMAGE, gnm_np=gnm_np,
      image_processor=sample.image_processor)
  fitter = first_order_fitter.FirstOrderFitter(
      stages=presets.single_image_preset(),
      forward_fn=lambda p, c: forward.landmark_fitting_forward(
          gnm_jnp=gnm_jnp, parameters=p, collection=c),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=False)
  pipeline = pipeline_module.ProcessorPipeline(processors=(
      builder.processors[0],
      box_processor.IndependentImageBoxProcessor(detector=detector),
      landmarks_processor.DenseLandmarksProcessor(
          model=landmark_model, refinement_steps=0),
      *builder.processors[1:],
      landmark_weights.OutOfFrameWeightsProcessor(),
      intrinsics.IntrinsicsFromImageSizeProcessor(),
      gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
      pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
      fitter,
  ))
  observations, params = pipeline.process(
      collection_module.Collection(), parameters_module.FittingParameters())
  return sample, gnm_np, observations, params


def rasterize(tri_xy, values, height, width):
  """Z-less scanline rasterizer: for each pixel, (triangle id, barycentrics).

  tri_xy: (T, 3, 2) pixel coords. Returns tri_id (H, W) (-1 = empty) and
  bary (H, W, 3). Later triangles overwrite earlier ones (no overlap in UV).
  `values` is unused here but kept for symmetry with the depth rasterizer.
  """
  del values
  tri_id = -np.ones((height, width), np.int32)
  bary = np.zeros((height, width, 3), np.float32)
  for t, (a, b, c) in enumerate(tri_xy):
    x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, width - 1), min(y1, height - 1)
    if x1 < x0 or y1 < y0:
      continue
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                         np.arange(y0, y1 + 1) + 0.5)
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-12:
      continue
    w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
    w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    if not inside.any():
      continue
    sub_id = tri_id[y0:y1 + 1, x0:x1 + 1]
    sub_b = bary[y0:y1 + 1, x0:x1 + 1]
    sub_id[inside] = t
    sub_b[inside] = np.stack([w0, w1, w2], -1)[inside]
  return tri_id, bary


def depth_buffer(tri_xy, tri_z, height, width):
  """Per-pixel nearest depth of the projected mesh (inf where empty)."""
  zbuf = np.full((height, width), np.inf, np.float32)
  for (a, b, c), z in zip(tri_xy, tri_z):
    x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, width - 1), min(y1, height - 1)
    if x1 < x0 or y1 < y0:
      continue
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5,
                         np.arange(y0, y1 + 1) + 0.5)
    den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(den) < 1e-12:
      continue
    w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
    w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
    w2 = 1 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    d = w0 * z[0] + w1 * z[1] + w2 * z[2]
    sub = zbuf[y0:y1 + 1, x0:x1 + 1]
    np.minimum(sub, np.where(inside, d, np.inf), out=sub)
  return zbuf


def bilinear(img, x, y):
  """Samples `img` (H, W, C) at float pixel coords with edge clamping."""
  h, w = img.shape[:2]
  x = np.clip(x, 0, w - 1.001)
  y = np.clip(y, 0, h - 1.001)
  x0, y0 = x.astype(int), y.astype(int)
  fx, fy = (x - x0)[:, None], (y - y0)[:, None]
  return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
          + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def bake(gnm_np, vertices, image, k_mat, w2c, tile_size):
  """Projects `image` onto the mesh and returns (atlas RGB float, valid mask)."""
  height, width = image.shape[:2]
  tris = gnm_np.triangles
  cam = vertices @ w2c[:3, :3].T + w2c[:3, 3]
  proj = cam @ k_mat.T
  pix = proj[:, :2] / proj[:, 2:3]
  depth = cam[:, 2]

  # Visibility: depth test against the mesh's own z-buffer (skip corneas,
  # which would otherwise hide the iris behind them).
  keep = ~np.isin(gnm_np.triangle_udim_tiles, _CORNEA_TILES)
  zbuf = depth_buffer(pix[tris[keep]], depth[tris[keep]], height, width)

  # Per-vertex facing weight: how directly the surface looks at the camera.
  mesh = trimesh.Trimesh(cam, tris, process=False)
  normals = mesh.vertex_normals
  view_dir = -cam / np.linalg.norm(cam, axis=1, keepdims=True)
  facing = np.clip((normals * view_dir).sum(1), 0, 1)

  # Only trust the photo on the face (hockey mask) and the inner parts (eyes,
  # mouth); hair and clothes cover the scalp and neck. Soften the border by
  # diffusing the mask over the mesh edges.
  names = list(gnm_np.vertex_group_names)
  group = lambda n: gnm_np.vertex_groups[names.index(n)]
  skin = group('skin') > 0.5
  trust = np.where(skin, group('hockey_mask'), 1.0).astype(np.float32)
  trust = np.where(skin & (group('forehead_region') > 0.5), 0.6 * trust, trust)
  e = gnm_np.edge_list
  deg = np.bincount(e.ravel(), minlength=len(trust)).astype(np.float32)
  for _ in range(25):
    acc = np.bincount(e[:, 0], trust[e[:, 1]], len(trust)) + np.bincount(
        e[:, 1], trust[e[:, 0]], len(trust))
    smoothed = acc / np.maximum(deg, 1)
    trust = np.where(skin, np.minimum(trust, smoothed) * 0.5 + 0.5 * smoothed,
                     1.0)
  trust = np.clip((trust - 0.35) / 0.5, 0, 1)
  cheeks = (group('left_cheek_region') + group('right_cheek_region')
            + group('left_zygomatic_region') + group('right_zygomatic_region'))

  # Rasterize all triangles in atlas UV space.
  uv = gnm_np.triangle_uvs_udim.copy()  # (T, 3, 2), u in [0, 7].
  atlas_w, atlas_h = tile_size * _NUM_TILES, tile_size
  tri_px = np.stack([uv[..., 0] / _NUM_TILES * atlas_w,
                     (1 - uv[..., 1]) * atlas_h], -1)
  logging.info('Rasterizing %d triangles into the UV atlas...', len(tris))
  tri_id, bary = rasterize(tri_px, None, atlas_h, atlas_w)
  covered = tri_id >= 0
  ids = tri_id[covered]
  w = bary[covered]
  corner = tris[ids]  # (N, 3) vertex indices.

  def interp(attr):
    return (attr[corner] * w[..., None]).sum(1) if attr.ndim == 2 else (
        attr[corner] * w).sum(1)

  p = interp(pix)
  d = interp(depth)
  f = interp(facing)
  tr = interp(trust)
  ck = interp(cheeks.astype(np.float32))
  xi = np.clip(p[:, 0].astype(int), 0, width - 1)
  yi = np.clip(p[:, 1].astype(int), 0, height - 1)
  in_frame = (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (
      p[:, 1] < height)
  visible = in_frame & (d <= zbuf[yi, xi] + 2e-3 * np.abs(d)) & (f > 0.15)
  colors = bilinear(image.astype(np.float32), p[:, 0] - 0.5, p[:, 1] - 0.5)

  atlas = np.zeros((atlas_h, atlas_w, 3), np.float32)
  weight = np.zeros((atlas_h, atlas_w), np.float32)
  rows, cols = np.nonzero(covered)
  atlas[rows, cols] = colors
  # Smooth confidence: fades out at grazing angles so seams are soft.
  weight[rows, cols] = np.where(
      visible, np.clip((f - 0.15) / 0.35, 0, 1) * tr, 0)
  # Reference skin tone: well-lit face skin (shadowed side and highlights
  # dropped by taking the 50th-90th luminance percentile band).
  skin_tile = gnm_np.triangle_udim_tiles[ids] == 1001
  skin_ref = visible & skin_tile & (tr > 0.8) & (f > 0.6) & (ck > 0.3)
  skin_color = None
  if skin_ref.sum() > 50:
    ref = colors[skin_ref]
    lum = ref @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.percentile(lum, [50, 90])
    skin_color = ref[(lum >= lo) & (lum <= hi)].mean(0)
  tile_of = np.zeros((atlas_h, atlas_w), np.int32)
  tile_of[rows, cols] = gnm_np.triangle_udim_tiles[ids]
  return atlas, weight, covered, tile_of, skin_color


def fill_unseen(atlas, weight, covered, tile_of, tile_size, skin_color):
  """Blends visible texels into a smooth fill for the unseen parts."""
  out = atlas.copy()
  for t in range(_NUM_TILES):
    tile_id = 1001 + t
    sl = slice(t * tile_size, (t + 1) * tile_size)
    a, wt, cov = atlas[:, sl], weight[:, sl], covered[:, sl]
    seen = wt > 0.5
    if tile_id in _FALLBACK and seen.sum() < 0.2 * max(cov.sum(), 1):
      base = np.broadcast_to(np.array(_FALLBACK[tile_id], np.float32) * 255,
                             a.shape)
    else:
      mean = (skin_color if tile_id == 1001 and skin_color is not None
              else a[seen].mean(0) if seen.any()
              else np.array(_FALLBACK.get(tile_id, (0.7, 0.55, 0.45))) * 255)
      # Push colors outward from the seen area by repeated blur-normalize,
      # which gives a soft extrapolation of the nearby skin tone.
      small = 256
      sa = cv2.resize(a * wt[..., None], (small, small),
                      interpolation=cv2.INTER_AREA)
      sw = cv2.resize(wt, (small, small), interpolation=cv2.INTER_AREA)
      acc, accw = sa.copy(), sw.copy()
      for sigma in (2, 4, 8, 16, 32, 64):
        acc_b = cv2.GaussianBlur(sa, (0, 0), sigma)
        w_b = cv2.GaussianBlur(sw, (0, 0), sigma)
        need = accw < 0.5
        acc[need] += acc_b[need]
        accw[need] += w_b[need]
      far = accw[..., None] > 1e-4
      ext = np.where(far, acc / np.maximum(accw[..., None], 1e-4), mean)
      # Far from the seen area, use one uniform tone (no seams at the back).
      near = cv2.GaussianBlur(sw, (0, 0), 6)
      near = np.clip(near / max(near.max(), 1e-6) * 3, 0, 1)[..., None]
      ext = near * ext + (1 - near) * mean
      base = cv2.resize(ext.astype(np.float32), (tile_size, tile_size),
                        interpolation=cv2.INTER_CUBIC)
    wt3 = np.clip(wt, 0, 1)[..., None]
    out[:, sl] = wt3 * a + (1 - wt3) * base
  # Dilate past UV island borders so mip-mapping does not bleed black.
  out_u8 = np.clip(out, 0, 255).astype(np.uint8)
  mask = (~covered).astype(np.uint8)
  small = cv2.resize(out_u8, None, fx=0.25, fy=0.25,
                     interpolation=cv2.INTER_AREA)
  small_m = cv2.resize(mask, None, fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_NEAREST)
  small = cv2.inpaint(small, small_m, 3, cv2.INPAINT_TELEA)
  big = cv2.resize(small, (out_u8.shape[1], out_u8.shape[0]))
  out_u8[~covered] = big[~covered]
  return out_u8


def export(gnm_np, vertices, texture, out_dir):
  """Writes OBJ/MTL/PNG and GLB, dropping the transparent corneas."""
  keep = ~np.isin(gnm_np.triangle_udim_tiles, _CORNEA_TILES)
  tris = gnm_np.triangles[keep]
  uvs = gnm_np.triangle_uvs_udim[keep].copy()
  uvs[..., 0] /= _NUM_TILES
  # Un-index so each face corner has its own UV (UDIM seams split vertices).
  verts = vertices[tris].reshape(-1, 3)
  faces = np.arange(len(verts)).reshape(-1, 3)
  uv_flat = uvs.reshape(-1, 2)
  # Center the head at the origin, Y up, facing +Z (OpenCV cam -> GL world).
  center = vertices.mean(0)
  verts = verts - center
  media.write_image(str(out_dir / 'head_texture.png'), texture)
  from PIL import Image  # pylint: disable=g-import-not-at-top
  material = trimesh.visual.material.PBRMaterial(
      baseColorTexture=Image.fromarray(texture), metallicFactor=0.0,
      roughnessFactor=0.8)
  mesh = trimesh.Trimesh(verts, faces, process=False,
                         visual=trimesh.visual.TextureVisuals(
                             uv=uv_flat, material=material))
  mesh.merge_vertices(merge_tex=False, merge_norm=True)
  mesh.export(str(out_dir / 'head.glb'))
  # OBJ written by hand so the MTL points at our PNG name.
  with open(out_dir / 'head.mtl', 'w') as f:
    f.write('newmtl head\nKd 1 1 1\nmap_Kd head_texture.png\n')
  with open(out_dir / 'head.obj', 'w') as f:
    f.write('mtllib head.mtl\nusemtl head\n')
    for v in verts:
      f.write(f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n')
    for t in uv_flat:
      f.write(f'vt {t[0]:.6f} {t[1]:.6f}\n')
    for a, b, c in faces + 1:
      f.write(f'f {a}/{a} {b}/{b} {c}/{c}\n')
  return center


def main(argv: Sequence[str]) -> None:
  del argv
  out_dir = pathlib.Path(_OUTPUT_DIR.value)
  out_dir.mkdir(parents=True, exist_ok=True)
  cache = out_dir / 'fit_cache.npz'
  if cache.exists():
    data = np.load(cache)
    vertices, k_mat, w2c, image = (data['vertices'], data['k'], data['w2c'],
                                   data['image'])
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM, version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD)
  else:
    sample, gnm_np, observations, params = fit(_INPUT.value)
    vertices = gnm_mesh._evaluate_posed_vertices(  # pylint: disable=protected-access
        gnm_np=gnm_np, gnm_parameters=params.gnm, num_people=1,
        num_frames=1, batch_size=None)[0, 0]
    camera = params.camera
    k_mat = np.asarray(camera.intrinsic_matrix).reshape(-1, 3, 3)[0]
    w2c = np.asarray(camera.world_to_camera_matrix).reshape(-1, 4, 4)[0]
    image = np.asarray(sample.images)
    image = image.reshape(-1, *image.shape[-3:])[0]
    if image.dtype != np.uint8:
      image = np.clip(image * (255 if image.max() <= 1.0 else 1), 0, 255)
    image = image[..., :3].astype(np.uint8)
    np.savez(cache, vertices=vertices, k=k_mat, w2c=w2c, image=image)
    visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=gnm_np)
    try:
      rendered = visualizer.visualize(observations, params)
    finally:
      visualizer.close()
    media.write_image(str(out_dir / 'fit_overlay.png'),
                      np.asarray(rendered[0, 0, 0]))

  atlas, weight, covered, tile_of, skin_color = bake(
      gnm_np, vertices, image, k_mat, w2c, _TILE.value)
  texture = fill_unseen(atlas, weight, covered, tile_of, _TILE.value,
                        skin_color)

  # Export in camera space so the head faces the viewer (rotate OpenCV -> GL).
  cam_vertices = vertices @ w2c[:3, :3].T + w2c[:3, 3]
  gl_vertices = cam_vertices * np.array([1, -1, -1], np.float32)
  export(gnm_np, gl_vertices, texture, out_dir)

  print(f'Done. Files in {out_dir.resolve()}')


if __name__ == '__main__':
  flags.mark_flag_as_required('input')
  app.run(main)
