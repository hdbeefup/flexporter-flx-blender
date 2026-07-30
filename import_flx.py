"""FLX importer — creates Blender meshes, materials, textures, hierarchy,
animation and skinned characters from an FLX scene."""

import os
import math
import bpy
import mathutils
from .flx_parser import parse_flx


def find_texture_file(tex_filename, search_dir):
    """Search for a texture file in the directory and subdirectories."""
    candidate = os.path.join(search_dir, tex_filename)
    if os.path.isfile(candidate):
        return candidate
    lower = tex_filename.lower()
    try:
        for f in os.listdir(search_dir):
            if f.lower() == lower:
                return os.path.join(search_dir, f)
        for d in os.listdir(search_dir):
            sub = os.path.join(search_dir, d)
            if os.path.isdir(sub):
                for f in os.listdir(sub):
                    if f.lower() == lower:
                        return os.path.join(sub, f)
    except OSError:
        pass
    return None


def load_image(tex_path):
    """Load an image, reusing an existing datablock for the same file."""
    return bpy.data.images.load(tex_path, check_existing=True)


def create_blender_material(mat, scene_textures, search_dir, search_textures):
    """Create a Blender material with Principled BSDF from an FLX Material."""
    bl_mat = bpy.data.materials.new(name=mat.name or f"mat_{mat.material_id}")
    bl_mat.use_nodes = True
    nodes = bl_mat.node_tree.nodes
    links = bl_mat.node_tree.links

    bsdf = None
    output = None
    for node in nodes:
        if node.type == 'BSDF_PRINCIPLED':
            bsdf = node
        elif node.type == 'OUTPUT_MATERIAL':
            output = node
    if bsdf is None:
        nodes.clear()
        bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
        output = nodes.new(type='ShaderNodeOutputMaterial')
        links.new(bsdf.outputs[0], output.inputs[0])

    dc = mat.diffuse_color
    bsdf.inputs['Base Color'].default_value = (dc[0], dc[1], dc[2], 1.0)
    bsdf.inputs['Roughness'].default_value = max(0.0, 1.0 - mat.shininess)

    if mat.opacity < 1.0:
        if hasattr(bl_mat, 'blend_method'):
            bl_mat.blend_method = 'BLEND'
        bsdf.inputs['Alpha'].default_value = mat.opacity

    if mat.self_illum > 0:
        ec = mat.self_illum
        bsdf.inputs['Emission Color'].default_value = (dc[0] * ec, dc[1] * ec, dc[2] * ec, 1.0)
        bsdf.inputs['Emission Strength'].default_value = 1.0

    # Max materials are one-sided unless TwoSided is set
    bl_mat.use_backface_culling = not mat.two_sided

    if search_textures and mat.diffuse_map_id >= 0 and mat.diffuse_map_id in scene_textures:
        tex_info = scene_textures[mat.diffuse_map_id]
        tex_path = find_texture_file(tex_info.filename, search_dir)
        if tex_path:
            img = load_image(tex_path)
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.image = img
            tex_node.location = (-300, 300)
            links.new(tex_node.outputs['Color'], bsdf.inputs['Base Color'])

            if mat.opacity_map_id == mat.diffuse_map_id:
                links.new(tex_node.outputs['Alpha'], bsdf.inputs['Alpha'])
                if hasattr(bl_mat, 'blend_method'):
                    bl_mat.blend_method = 'CLIP'

    if (search_textures and mat.opacity_map_id >= 0
            and mat.opacity_map_id != mat.diffuse_map_id
            and mat.opacity_map_id in scene_textures):
        tex_info = scene_textures[mat.opacity_map_id]
        tex_path = find_texture_file(tex_info.filename, search_dir)
        if tex_path:
            img = load_image(tex_path)
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.image = img
            tex_node.location = (-300, 0)
            links.new(tex_node.outputs['Color'], bsdf.inputs['Alpha'])
            if hasattr(bl_mat, 'blend_method'):
                bl_mat.blend_method = 'CLIP'

    if (search_textures and mat.bump_map_id >= 0
            and mat.bump_map_id in scene_textures):
        tex_info = scene_textures[mat.bump_map_id]
        tex_path = find_texture_file(tex_info.filename, search_dir)
        if tex_path:
            img = load_image(tex_path)
            img.colorspace_settings.name = 'Non-Color'
            tex_node = nodes.new(type='ShaderNodeTexImage')
            tex_node.image = img
            tex_node.location = (-500, -200)
            bump_node = nodes.new(type='ShaderNodeBump')
            bump_node.location = (-200, -200)
            links.new(tex_node.outputs['Color'], bump_node.inputs['Height'])
            links.new(bump_node.outputs['Normal'], bsdf.inputs['Normal'])

    return bl_mat


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
def flx_quat(q):
    """FLX (x,y,z,w) Max row-vector quat -> Blender Quaternion (conjugated)."""
    return mathutils.Quaternion((q[3], -q[0], -q[1], -q[2]))


def build_local_matrix(xform):
    """Local (parent-relative) matrix from a node PRS.

    The FLX Position/Rotation/Scale already include the Max object-offset
    (pivot); the 'Pivot *' lines are world-NodeTM metadata and must NOT be
    applied to geometry.
    """
    mat_t = mathutils.Matrix.Translation(mathutils.Vector(xform.position))
    mat_r = flx_quat(xform.rotation).to_matrix().to_4x4()
    mat_s = mathutils.Matrix.Diagonal((*xform.scale, 1.0))
    return mat_t @ mat_r @ mat_s


def prs_matrix(pos, quat):
    """Matrix from a motion sample (translation + rotation, unit scale)."""
    return (mathutils.Matrix.Translation(mathutils.Vector(pos))
            @ flx_quat(quat).to_matrix().to_4x4())


def compute_world_matrices(scene):
    """World matrix for every node, chained through ParentNodeID."""
    node_matrices = {}
    parent_map = {}

    for node in (scene.objects + scene.helpers + scene.cameras + scene.lights):
        node_matrices[node.node_id] = build_local_matrix(node.transform)
        parent_map[node.node_id] = node.parent_node_id

    world_matrices = {}

    def get_world(node_id):
        if node_id in world_matrices:
            return world_matrices[node_id]
        if node_id not in node_matrices:
            return mathutils.Matrix.Identity(4)
        parent_id = parent_map[node_id]
        if parent_id == 0 or parent_id not in node_matrices:
            world_matrices[node_id] = node_matrices[node_id]
        else:
            world_matrices[node_id] = get_world(parent_id) @ node_matrices[node_id]
        return world_matrices[node_id]

    for node_id in node_matrices:
        get_world(node_id)

    return world_matrices


# ─────────────────────────────────────────────
# Animation helpers
# ─────────────────────────────────────────────
def make_fcurve_writer(id_data, action_name):
    """Return add(data_path, index, keys) writing batched LINEAR fcurves.

    Handles both the legacy (Blender 4.x) and layered/slotted (5.0+) action
    APIs. `keys` is a list of (frame, value) pairs.
    """
    anim = id_data.animation_data_create()
    action = bpy.data.actions.new(action_name)
    anim.action = action

    try:
        fcurves = action.fcurves  # legacy API
        _ = len(fcurves)
    except (AttributeError, TypeError):
        slot = action.slots.new(id_type='OBJECT', name=id_data.name)
        layer = action.layers.new("Layer")
        strip = layer.strips.new(type='KEYFRAME')
        try:
            bag = strip.channelbag(slot, ensure=True)
        except TypeError:
            bag = strip.channelbags.new(slot)
        anim.action_slot = slot
        fcurves = bag.fcurves

    def add(data_path, index, keys):
        fc = fcurves.new(data_path, index=index)
        n = len(keys)
        fc.keyframe_points.add(n)
        flat = [0.0] * (2 * n)
        for i, (frame, value) in enumerate(keys):
            flat[2 * i] = frame
            flat[2 * i + 1] = value
        fc.keyframe_points.foreach_set('co', flat)
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        fc.update()

    return add


def continuous_quats(quats):
    """Flip quaternion signs for shortest-path interpolation continuity."""
    result = []
    prev = None
    for q in quats:
        if prev is not None and prev.dot(q) < 0.0:
            q = -q
        result.append(q)
        prev = q
    return result


def write_prs_animation(bl_obj, ctrl, first_frame):
    """Write a sampled PRS controller onto an object's local transform."""
    bl_obj.rotation_mode = 'QUATERNION'
    frames = [first_frame + i * ctrl.sampling_rate for i in range(len(ctrl.samples))]
    quats = continuous_quats([flx_quat(s.rotation) for s in ctrl.samples])

    add = make_fcurve_writer(bl_obj, f"{bl_obj.name}_FLX")
    for axis in range(3):
        add('location', axis, [(f, s.position[axis]) for f, s in zip(frames, ctrl.samples)])
    for axis in range(4):
        add('rotation_quaternion', axis, [(f, q[axis]) for f, q in zip(frames, quats)])
    for axis in range(3):
        add('scale', axis, [(f, s.scale[axis]) for f, s in zip(frames, ctrl.samples)])


# ─────────────────────────────────────────────
# Characters (skin + skeleton + motion)
# ─────────────────────────────────────────────
def reconstruct_skin_positions(skin_obj, bind_matrices, world_matrices):
    """Rebuild bind-pose vertex positions from bone offsets.

    Flexporter writes all-zero consolidated vertices for skins — the real
    positions are world = sum(weight * BoneBindWorld @ offset), converted
    here into the skin object's local space.
    """
    skin = skin_obj.skin
    skin_world = world_matrices.get(skin_obj.node_id, mathutils.Matrix.Identity(4))
    inv = skin_world.inverted_safe()

    positions = []
    idx = 0
    for nb in skin.bones_per_vertex:
        acc = mathutils.Vector((0.0, 0.0, 0.0))
        for k in range(nb):
            csid = skin.bone_ids[idx + k]
            weight = skin.weights[idx + k]
            bind = bind_matrices.get(csid)
            if bind is not None:
                acc += weight * (bind @ mathutils.Vector(skin.offsets[idx + k]))
        idx += nb
        v = inv @ acc
        positions.append((v.x, v.y, v.z))
    return positions


def build_armature(context, collection, char_id, skeleton_pairs, csid_nodes,
                   world_matrices):
    """Create an armature whose rest pose is the bind pose (bone node worlds).

    Returns (armature_object, rest_matrices: csid -> 4x4 armature-space bind).
    """
    arm_data = bpy.data.armatures.new(f"FLX_Character_{char_id}")
    arm_obj = bpy.data.objects.new(f"FLX_Character_{char_id}", arm_data)
    collection.objects.link(arm_obj)

    # Bind matrices in armature space (armature object stays at identity),
    # orthonormalized: edit bones cannot carry scale.
    rest = {}
    for csid, _parent in skeleton_pairs:
        node = csid_nodes.get(csid)
        if node is None:
            continue
        world = world_matrices.get(node.node_id, mathutils.Matrix.Identity(4))
        loc, rot, _scale = world.decompose()
        rest[csid] = mathutils.Matrix.Translation(loc) @ rot.to_matrix().to_4x4()

    prev_active = context.view_layer.objects.active
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        edit_bones = {}
        child_heads = {}
        for csid, parent in skeleton_pairs:
            if csid in rest and parent in rest:
                child_heads.setdefault(parent, []).append(rest[csid].to_translation())

        for csid, parent in skeleton_pairs:
            if csid not in rest:
                continue
            node = csid_nodes.get(csid)
            eb = arm_data.edit_bones.new(node.name if node else f"CSID_{csid}")
            head = rest[csid].to_translation()
            length = 0.25
            for ch in child_heads.get(csid, []):
                d = (ch - head).length
                if d > 1e-4:
                    length = d
                    break
            eb.head = (0.0, 0.0, 0.0)
            eb.tail = (0.0, length, 0.0)
            eb.matrix = rest[csid]
            edit_bones[csid] = eb

        for csid, parent in skeleton_pairs:
            if csid in edit_bones and parent in edit_bones:
                edit_bones[csid].parent = edit_bones[parent]

        bone_names = {csid: eb.name for csid, eb in edit_bones.items()}
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
        context.view_layer.objects.active = prev_active

    # Stash FLX identifiers so a later export can round-trip the character
    arm_obj['flx_char_id'] = char_id
    for csid, name in bone_names.items():
        bone = arm_data.bones.get(name)
        if bone is not None:
            bone['flx_csid'] = csid

    return arm_obj, rest, bone_names


def animate_armature(arm_obj, motion, skeleton_pairs, rest, bone_names, first_frame):
    """Key pose bones so each bone's armature-space matrix follows the motion.

    Motion samples are local-to-parent-bone PRS (Local PRS: true). Blender
    accumulates pose_b = pose_parent @ rest_parent^-1 @ rest_b @ basis_b, so
    basis_b = rest_b^-1 @ rest_parent @ L_b(t)   (root: rest_b^-1 @ L_b(t)).
    """
    parent_of = dict(skeleton_pairs)
    n_frames = max((len(f) for f in motion.bones.values()), default=0)
    if n_frames == 0:
        return 0

    # Per-bone basis loc/quat tracks
    tracks = {}
    for csid, frames in motion.bones.items():
        if csid not in rest or csid not in bone_names:
            continue
        parent = parent_of.get(csid, -1)
        pre = rest[csid].inverted() @ rest[parent] if parent in rest else rest[csid].inverted()
        locs, quats = [], []
        for pos, quat in frames:
            basis = pre @ prs_matrix(pos, quat)
            loc, rot, _ = basis.decompose()
            locs.append(loc)
            quats.append(rot)
        tracks[csid] = (locs, continuous_quats(quats))

    add = make_fcurve_writer(arm_obj, f"{arm_obj.name}_Motion")
    for csid, (locs, quats) in tracks.items():
        name = bone_names[csid]
        pb = arm_obj.pose.bones.get(name)
        if pb is None:
            continue
        pb.rotation_mode = 'QUATERNION'
        base = f'pose.bones["{name}"]'
        frames = [first_frame + i for i in range(len(locs))]
        for axis in range(3):
            add(base + '.location', axis, [(f, v[axis]) for f, v in zip(frames, locs)])
        for axis in range(4):
            add(base + '.rotation_quaternion', axis, [(f, q[axis]) for f, q in zip(frames, quats)])
    return n_frames


# ─────────────────────────────────────────────
# Main import
# ─────────────────────────────────────────────
def load(context, filepath, search_textures=True, import_bone_meshes=False,
         operator=None):
    """Main import function."""
    def report(kind, msg):
        if operator is not None:
            operator.report({kind}, msg)

    try:
        scene = parse_flx(filepath)
    except Exception as exc:
        report('ERROR', f"Failed to parse {os.path.basename(filepath)}: {exc}")
        return {'CANCELLED'}

    if not scene.has_banner:
        report('ERROR', f"{os.path.basename(filepath)} is not a Flexporter FLX "
                        "file (missing FLEXPORTER banner)")
        return {'CANCELLED'}

    search_dir = os.path.dirname(filepath)

    bl_materials = {}
    for mat_id, mat in scene.materials.items():
        bl_materials[mat_id] = create_blender_material(
            mat, scene.textures, search_dir, search_textures
        )

    fallback_mat = None
    collection = context.collection or context.scene.collection
    world_matrices = compute_world_matrices(scene)

    # Characters: skins grouped by CharID, their skeleton nodes become bones
    skins = [o for o in scene.objects if o.is_skin and o.skin]
    characters = {}  # char_id -> dict
    bone_node_ids = set()
    for skin_obj in skins:
        char_id = skin_obj.char_id
        csid_nodes = {o.csid: o for o in scene.objects
                      if o.is_skeleton and o.char_id == char_id}
        pairs = skin_obj.skeleton_pairs
        if not pairs:
            pairs = sorted((csid, -1) for csid in csid_nodes)
        if not csid_nodes:
            report('WARNING', f"Skin '{skin_obj.name}' has no skeleton nodes — "
                              "importing as static mesh")
            continue
        characters[char_id] = {'skin': skin_obj, 'pairs': pairs, 'nodes': csid_nodes}
        if not import_bone_meshes:
            bone_node_ids.update(o.node_id for o in csid_nodes.values())

    # Bind matrices per character (csid -> world at bind)
    for char in characters.values():
        char['bind'] = {
            csid: world_matrices.get(node.node_id, mathutils.Matrix.Identity(4))
            for csid, node in char['nodes'].items()
        }

    bl_objects = {}   # node_id -> blender object
    node_info = {}    # node_id -> parsed node (for parenting pass)
    n_warn_faces = 0

    for geom_obj in scene.objects:
        if geom_obj.node_id in bone_node_ids:
            continue

        geom = geom_obj.geometry
        char = characters.get(geom_obj.char_id) if geom_obj.is_skin else None

        positions = geom.positions
        if char is not None and char['skin'] is geom_obj:
            positions = reconstruct_skin_positions(geom_obj, char['bind'], world_matrices)

        if not positions or not geom_obj.submeshes:
            # Mesh-less node (camera target, zero-face record): keep the node
            # as an empty so hierarchy and controllers still resolve.
            empty = bpy.data.objects.new(geom_obj.name, None)
            empty.empty_display_type = 'PLAIN_AXES'
            empty.empty_display_size = 0.5
            collection.objects.link(empty)
            bl_objects[geom_obj.node_id] = empty
            node_info[geom_obj.node_id] = geom_obj
            continue

        n_render_verts = len(geom.geom_indices) if geom.geom_indices else len(positions)

        verts = []
        for rv in range(n_render_verts):
            pi = geom.geom_indices[rv] if geom.geom_indices and rv < len(geom.geom_indices) else rv
            verts.append(positions[pi] if pi < len(positions) else (0.0, 0.0, 0.0))

        faces = []
        face_mat_indices = []
        used_mat_ids = []
        for sm in geom_obj.submeshes:
            if sm.material_id not in used_mat_ids:
                used_mat_ids.append(sm.material_id)
        for sm in geom_obj.submeshes:
            local_mat_idx = used_mat_ids.index(sm.material_id)
            for face in sm.faces:
                faces.append(face)
                face_mat_indices.append(local_mat_idx)

        if not faces:
            n_warn_faces += 1
            continue

        mesh = bpy.data.meshes.new(geom_obj.name)
        mesh.from_pydata(verts, [], faces)

        for mat_id in used_mat_ids:
            if mat_id in bl_materials:
                mesh.materials.append(bl_materials[mat_id])
            else:
                if fallback_mat is None:
                    fallback_mat = bpy.data.materials.new(name="FLX_NoMaterial")
                    fallback_mat.use_nodes = True
                mesh.materials.append(fallback_mat)

        for i, poly in enumerate(mesh.polygons):
            if i < len(face_mat_indices):
                poly.material_index = face_mat_indices[i]

        if geom.uvs and geom.uv_indices:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            for poly in mesh.polygons:
                for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
                    vi = mesh.loops[li].vertex_index
                    ui = geom.uv_indices[vi] if vi < len(geom.uv_indices) else vi
                    uv_layer.data[li].uv = geom.uvs[ui] if ui < len(geom.uvs) else (0.0, 0.0)

        if geom.vertex_colors:
            color_attr = mesh.color_attributes.new(
                name="Color", type='FLOAT_COLOR', domain='POINT'
            )
            for vi in range(min(n_render_verts, len(geom.vertex_colors))):
                r, g, b = geom.vertex_colors[vi]
                a = geom.vertex_alpha[vi] if vi < len(geom.vertex_alpha) else 1.0
                color_attr.data[vi].color = (r, g, b, a)

        # Validate/update BEFORE custom normals — validate() may drop them
        mesh.validate()
        mesh.update()

        if geom.normals and len(geom.normals) >= n_render_verts:
            world = world_matrices.get(geom_obj.node_id, mathutils.Matrix.Identity(4))
            # Mirrored transforms (negative determinant) flip geometric
            # orientation; stored normals must be negated to stay outward.
            sign = -1.0 if world.to_3x3().determinant() < 0.0 else 1.0
            mesh.normals_split_custom_set_from_vertices(
                [(sign * n[0], sign * n[1], sign * n[2])
                 for n in geom.normals[:n_render_verts]]
            )

        obj = bpy.data.objects.new(geom_obj.name, mesh)
        collection.objects.link(obj)
        bl_objects[geom_obj.node_id] = obj
        node_info[geom_obj.node_id] = geom_obj

    # Helpers as empties
    for helper in scene.helpers:
        empty = bpy.data.objects.new(helper.name, None)
        empty.empty_display_type = 'PLAIN_AXES'
        empty.empty_display_size = 1.0
        collection.objects.link(empty)
        bl_objects[helper.node_id] = empty
        node_info[helper.node_id] = helper

    # Cameras
    for cam_node in scene.cameras:
        cam_data = bpy.data.cameras.new(cam_node.name)
        cam_data.lens_unit = 'FOV'
        cam_data.angle = math.radians(cam_node.fov)
        cam_data.clip_start = cam_node.near_clip
        cam_data.clip_end = cam_node.far_clip
        if cam_node.ortho:
            cam_data.type = 'ORTHO'
        cam_obj = bpy.data.objects.new(cam_node.name, cam_data)
        collection.objects.link(cam_obj)
        bl_objects[cam_node.node_id] = cam_obj
        node_info[cam_node.node_id] = cam_node

    # Lights
    for light_node in scene.lights:
        lt = light_node.light_type
        if lt in ('tspot', 'fspot'):
            bl_type = 'SPOT'
        elif lt in ('dir', 'tdir', 'directional'):
            bl_type = 'SUN'
        else:
            bl_type = 'POINT'

        light_data = bpy.data.lights.new(light_node.name, bl_type)
        light_data.color = light_node.color
        if bl_type == 'SUN':
            light_data.energy = light_node.intensity  # irradiance, W/m²
        else:
            light_data.energy = light_node.intensity * 100  # watts
        light_data.use_shadow = light_node.cast_shadows
        if bl_type == 'SPOT':
            light_data.spot_size = math.radians(light_node.falloff)
            if light_node.falloff > 0:
                blend = 1.0 - (light_node.hotspot / light_node.falloff)
                light_data.spot_blend = max(0.0, min(1.0, blend))

        light_obj = bpy.data.objects.new(light_node.name, light_data)
        collection.objects.link(light_obj)
        bl_objects[light_node.node_id] = light_obj
        node_info[light_node.node_id] = light_node

    # Hierarchy: parent objects, then set local transforms. World placement is
    # entirely PRS-chain based; controller keys later replace the same values.
    for node_id, obj in bl_objects.items():
        parent_id = node_info[node_id].parent_node_id
        if parent_id and parent_id in bl_objects:
            obj.parent = bl_objects[parent_id]
    for node_id, obj in bl_objects.items():
        obj.matrix_basis = build_local_matrix(node_info[node_id].transform)

    # Characters: armature, vertex groups, motion
    n_bones_animated = 0
    for char_id, char in characters.items():
        skin_obj = char['skin']
        bl_skin = bl_objects.get(skin_obj.node_id)
        if bl_skin is None:
            continue

        arm_obj, rest, bone_names = build_armature(
            context, collection, char_id, char['pairs'], char['nodes'], world_matrices
        )

        # Vertex groups: weights are per geom point; mesh verts are render
        # verts that map back through geom_indices.
        skin = skin_obj.skin
        geom = skin_obj.geometry
        n_render_verts = len(geom.geom_indices) if geom.geom_indices else len(skin.bones_per_vertex)
        vert_influences = []  # per geom point: list of (csid, weight)
        idx = 0
        for nb in skin.bones_per_vertex:
            vert_influences.append(
                [(skin.bone_ids[idx + k], skin.weights[idx + k]) for k in range(nb)]
            )
            idx += nb

        groups = {}
        for csid, name in bone_names.items():
            groups[csid] = bl_skin.vertex_groups.new(name=name)
        for rv in range(n_render_verts):
            pi = geom.geom_indices[rv] if geom.geom_indices and rv < len(geom.geom_indices) else rv
            if pi < len(vert_influences):
                for csid, weight in vert_influences[pi]:
                    if csid in groups and weight > 0.0:
                        groups[csid].add([rv], weight, 'REPLACE')

        mod = bl_skin.modifiers.new(name="Armature", type='ARMATURE')
        mod.object = arm_obj
        if bl_skin.parent is None:
            bl_skin.parent = arm_obj

        motion = next((m for m in scene.motions if m.char_id == char_id), None)
        if motion is not None:
            frames = animate_armature(arm_obj, motion, char['pairs'], rest,
                                      bone_names, scene.first_frame)
            n_bones_animated += len(motion.bones)
            context.scene.frame_end = max(context.scene.frame_end,
                                          scene.first_frame + frames - 1)

    # Node PRS controllers (skip nodes that became bones)
    if scene.controllers:
        bpy_scene = context.scene
        bpy_scene.frame_start = scene.first_frame
        bpy_scene.frame_end = scene.last_frame
        bpy_scene.render.fps = scene.frame_rate

        for ctrl in scene.controllers:
            if ctrl.owner_id in bone_node_ids or not ctrl.samples:
                continue
            bl_obj = bl_objects.get(ctrl.owner_id)
            if bl_obj is None:
                continue
            try:
                write_prs_animation(bl_obj, ctrl, scene.first_frame)
            except Exception:
                # Fallback: slow but robust path
                bl_obj.rotation_mode = 'QUATERNION'
                for i, sample in enumerate(ctrl.samples):
                    frame = scene.first_frame + i * ctrl.sampling_rate
                    bl_obj.location = sample.position
                    bl_obj.rotation_quaternion = flx_quat(sample.rotation)
                    bl_obj.scale = sample.scale
                    bl_obj.keyframe_insert(data_path='location', frame=frame)
                    bl_obj.keyframe_insert(data_path='rotation_quaternion', frame=frame)
                    bl_obj.keyframe_insert(data_path='scale', frame=frame)

    parts = [f"{len([o for o in bl_objects.values() if o.type == 'MESH'])} meshes"]
    if characters:
        parts.append(f"{len(characters)} character(s)")
    if scene.controllers:
        parts.append(f"{len(scene.controllers)} controllers")
    if n_bones_animated:
        parts.append(f"{n_bones_animated} animated bones")
    if n_warn_faces:
        parts.append(f"{n_warn_faces} objects skipped (no faces)")
    report('INFO', f"FLX import: {', '.join(parts)}")

    return {'FINISHED'}
