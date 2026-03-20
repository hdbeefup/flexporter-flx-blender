"""FLX importer — creates Blender meshes, materials, and textures from an FLX scene."""

import os
import math
import bpy
import mathutils
from .flx_parser import parse_flx, AnimSample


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

    if mat.two_sided:
        bl_mat.use_backface_culling = False

    if search_textures and mat.diffuse_map_id >= 0 and mat.diffuse_map_id in scene_textures:
        tex_info = scene_textures[mat.diffuse_map_id]
        tex_path = find_texture_file(tex_info.filename, search_dir)
        if tex_path:
            img = bpy.data.images.load(tex_path)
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
            img = bpy.data.images.load(tex_path)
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
            img = bpy.data.images.load(tex_path)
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
# World transform computation using mathutils
# ─────────────────────────────────────────────
def build_node_matrix(xform):
    """Build a 4x4 NODE transform matrix (for hierarchy chaining).
    Does NOT include pivot — pivot is applied to vertices separately."""
    pos = mathutils.Vector(xform.position)
    # Conjugate quaternion: Max row-vector convention → Blender column-vector
    rot = mathutils.Quaternion((xform.rotation[3], -xform.rotation[0],
                                 -xform.rotation[1], -xform.rotation[2]))
    scl = mathutils.Vector(xform.scale)

    mat_t = mathutils.Matrix.Translation(pos)
    mat_r = rot.to_matrix().to_4x4()
    mat_s = mathutils.Matrix.Diagonal((*scl, 1.0))

    return mat_t @ mat_r @ mat_s


def compute_world_matrices(scene):
    """Compute world NODE matrix for every node (GeomObjects + Helpers).

    Returns dict: node_id -> 4x4 Matrix
    Pivot is NOT included — apply it to vertices separately.
    """
    node_matrices = {}
    parent_map = {}

    for obj in scene.objects:
        node_matrices[obj.node_id] = build_node_matrix(obj.transform)
        parent_map[obj.node_id] = obj.parent_node_id

    for helper in scene.helpers:
        node_matrices[helper.node_id] = build_node_matrix(helper.transform)
        parent_map[helper.node_id] = helper.parent_node_id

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


def load(context, filepath, apply_transform=True, search_textures=True):
    """Main import function."""
    scene = parse_flx(filepath)
    search_dir = os.path.dirname(filepath)

    # Create Blender materials
    bl_materials = {}
    for mat_id, mat in scene.materials.items():
        bl_materials[mat_id] = create_blender_material(
            mat, scene.textures, search_dir, search_textures
        )

    fallback_mat = None
    collection = context.collection or context.scene.collection
    bl_objects = {}  # node_id → blender object (for animation)

    # Compute world transform matrices for all nodes
    world_matrices = compute_world_matrices(scene)

    for geom_obj in scene.objects:
        geom = geom_obj.geometry
        if not geom.positions or not geom_obj.submeshes:
            continue

        n_render_verts = len(geom.geom_indices) if geom.geom_indices else len(geom.positions)
        has_uvs = bool(geom.uvs) and bool(geom.uv_indices)
        has_normals = bool(geom.normals)

        world_node_mat = world_matrices.get(geom_obj.node_id, mathutils.Matrix.Identity(4))

        if apply_transform:
            # Bake world transform into vertices
            verts = []
            for rv in range(n_render_verts):
                if geom.geom_indices and rv < len(geom.geom_indices):
                    pi = geom.geom_indices[rv]
                else:
                    pi = rv
                if pi < len(geom.positions):
                    p = geom.positions[pi]
                else:
                    p = (0, 0, 0)
                v = world_node_mat @ mathutils.Vector(p)
                verts.append((v.x, v.y, v.z))
        else:
            # Raw local vertices
            verts = []
            for rv in range(n_render_verts):
                if geom.geom_indices and rv < len(geom.geom_indices):
                    pi = geom.geom_indices[rv]
                else:
                    pi = rv
                if pi < len(geom.positions):
                    verts.append(geom.positions[pi])
                else:
                    verts.append((0, 0, 0))

        # Build flat face list and per-face material index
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
            continue

        # Create mesh
        mesh = bpy.data.meshes.new(geom_obj.name)
        mesh.from_pydata(verts, [], faces)

        # Assign materials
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

        # UV layer
        if has_uvs:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            for poly in mesh.polygons:
                for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
                    vi = mesh.loops[li].vertex_index
                    if vi < len(geom.uv_indices):
                        ui = geom.uv_indices[vi]
                    else:
                        ui = vi
                    if ui < len(geom.uvs):
                        uv_layer.data[li].uv = geom.uvs[ui]
                    else:
                        uv_layer.data[li].uv = (0.0, 0.0)

        # Custom normals
        if has_normals and apply_transform:
            rot_mat = world_node_mat.to_3x3()
            normals = []
            for rv in range(min(n_render_verts, len(geom.normals))):
                n = rot_mat @ mathutils.Vector(geom.normals[rv])
                normals.append((n.x, n.y, n.z))
            if len(normals) >= n_render_verts:
                mesh.normals_split_custom_set_from_vertices(normals)
        elif has_normals and len(geom.normals) >= n_render_verts:
            mesh.normals_split_custom_set_from_vertices(
                [geom.normals[rv] for rv in range(n_render_verts)]
            )

        # Vertex colors
        if geom.vertex_colors:
            color_attr = mesh.color_attributes.new(
                name="Color", type='FLOAT_COLOR', domain='POINT'
            )
            for vi in range(min(n_render_verts, len(geom.vertex_colors))):
                r, g, b = geom.vertex_colors[vi]
                a = geom.vertex_alpha[vi] if vi < len(geom.vertex_alpha) else 1.0
                color_attr.data[vi].color = (r, g, b, a)

        mesh.update()
        mesh.validate()

        # Create object (vertices are already in world space when apply_transform=True)
        obj = bpy.data.objects.new(geom_obj.name, mesh)
        collection.objects.link(obj)
        bl_objects[geom_obj.node_id] = obj

    # Create empties for helpers
    for helper in scene.helpers:
        empty = bpy.data.objects.new(helper.name, None)
        empty.empty_display_type = 'PLAIN_AXES'
        empty.empty_display_size = 1.0
        collection.objects.link(empty)
        world_node_mat = world_matrices.get(helper.node_id, mathutils.Matrix.Identity(4))
        empty.matrix_world = world_node_mat
        bl_objects[helper.node_id] = empty

    # Create cameras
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
        world_node_mat = world_matrices.get(cam_node.node_id, mathutils.Matrix.Identity(4))
        cam_obj.matrix_world = world_node_mat
        bl_objects[cam_node.node_id] = cam_obj

    # Create lights
    for light_node in scene.lights:
        lt = light_node.light_type
        if lt in ('omni',):
            bl_type = 'POINT'
        elif lt in ('tspot', 'fspot'):
            bl_type = 'SPOT'
        elif lt in ('dir', 'tdir', 'directional'):
            bl_type = 'SUN'
        else:
            bl_type = 'POINT'

        light_data = bpy.data.lights.new(light_node.name, bl_type)
        light_data.color = light_node.color
        light_data.energy = light_node.intensity * 100  # Blender uses watts
        light_data.use_shadow = light_node.cast_shadows
        if bl_type == 'SPOT':
            light_data.spot_size = math.radians(light_node.falloff)
            if light_node.falloff > 0:
                blend = 1.0 - (light_node.hotspot / light_node.falloff)
                light_data.spot_blend = max(0.0, min(1.0, blend))

        light_obj = bpy.data.objects.new(light_node.name, light_data)
        collection.objects.link(light_obj)
        world_node_mat = world_matrices.get(light_node.node_id, mathutils.Matrix.Identity(4))
        light_obj.matrix_world = world_node_mat
        bl_objects[light_node.node_id] = light_obj

    # Import animation controllers
    if scene.controllers:
        bpy_scene = context.scene
        bpy_scene.frame_start = scene.first_frame
        bpy_scene.frame_end = scene.last_frame
        bpy_scene.render.fps = scene.frame_rate

        for ctrl in scene.controllers:
            if ctrl.owner_id not in bl_objects:
                continue
            bl_obj = bl_objects[ctrl.owner_id]
            bl_obj.rotation_mode = 'QUATERNION'

            for sample_idx, sample in enumerate(ctrl.samples):
                frame = scene.first_frame + sample_idx * ctrl.sampling_rate

                # Set animated local PRS (same conventions as static import)
                bl_obj.location = sample.position
                # Conjugate quaternion (Max row-vector → Blender column-vector)
                bl_obj.rotation_quaternion = mathutils.Quaternion((
                    sample.rotation[3],
                    -sample.rotation[0],
                    -sample.rotation[1],
                    -sample.rotation[2],
                ))
                bl_obj.scale = sample.scale

                bl_obj.keyframe_insert(data_path='location', frame=frame)
                bl_obj.keyframe_insert(data_path='rotation_quaternion', frame=frame)
                bl_obj.keyframe_insert(data_path='scale', frame=frame)

            # Set interpolation to LINEAR (compatible with Blender 4.x and 5.0)
            if bl_obj.animation_data and bl_obj.animation_data.action:
                action = bl_obj.animation_data.action
                try:
                    # Blender 4.x
                    fcurves = action.fcurves
                    for fc in fcurves:
                        for kp in fc.keyframe_points:
                            kp.interpolation = 'LINEAR'
                except AttributeError:
                    try:
                        # Blender 5.0+ layered actions
                        for layer in action.layers:
                            for strip in layer.strips:
                                for bag in strip.channelbags:
                                    for fc in bag.fcurves:
                                        for kp in fc.keyframe_points:
                                            kp.interpolation = 'LINEAR'
                    except (AttributeError, IndexError):
                        pass  # Non-critical — default interpolation is fine

    return {'FINISHED'}
