# flexporter-flx-blender

Import and export of the FLEXPORTER text-based 3D model format by Pierre Terdiman
(http://www.codercorner.com/Flexporter.htm), as used by e.g. *Micro Commandos* (2002).

Requires Blender 4.2+ (tested on 5.0).

## Import (`File > Import > Flexporter FLX`)

- Meshes with submeshes/materials, UVs, custom split normals, vertex colors + alpha
- Full scene hierarchy (objects parented per ParentNodeID, local PRS transforms)
- Materials (Principled BSDF) with diffuse / opacity / bump textures
  (recursive texture search next to the .flx file)
- Cameras, lights, helpers (as empties)
- Sampled PRS node animation (batched LINEAR fcurves, quaternion-continuity fixed)
- **Skinned characters**: armature built from the skeletal hierarchy, bind-pose
  geometry reconstructed from bone offset vectors (the file stores zeros for skin
  vertices), vertex groups from skin weights, and MOTIONS bone animation keyed on
  the pose bones. Optionally also imports the skeleton's bone-box meshes.
- Mirrored (negative-scale) nodes import with correct outward shading normals

Notes on format semantics (verified against the Flexporter 1.18 SDK source):

- `Position/Rotation/Scale` come from Max's ObjectTM and already include the
  object-offset; the `Pivot *` lines are world-NodeTM metadata and are deliberately
  **not** applied to geometry.
- CONSOLIDATION face winding is already parity-corrected by Flexporter; no face
  reordering is needed on import.

## Export (`File > Export > Flexporter FLX`)

- Triangulated meshes with per-corner render-vertex splitting (UV seams and hard
  edges survive round-trips), object transforms and parent hierarchy, empties as
  helpers, materials with diffuse/opacity/bump map references, vertex colors
- Cameras (perspective/ortho, FOV, clip planes) and lights (omni/spot/directional,
  color, intensity, hotspot/falloff)
- Sampled PRS object animation (CONTROLLERS section, one sample per scene frame)
- **Skinned characters**: any mesh with an Armature modifier exports as a
  `(Skin)` record (weights from vertex groups, offset vectors in bone space,
  zeroed consolidated vertices as Flexporter does), the armature's bones as
  `(Skeleton object)` node records, and the armature's animation as a MOTIONS
  block. CSIDs/CharIDs stashed by the importer are preserved on round-trip.

Verified by round-trip tests (import → export → re-import): character
deformation bounding boxes match per-frame, object animation world positions
match to <0.001, camera/light parameters exact.

Not yet handled: keyframed (non-sampled) controllers, instances, SHAPES,
space warps, morph targets — none of which appear in any known FLX file.
