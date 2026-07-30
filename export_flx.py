"""FLX exporter — writes the Blender scene to Flexporter .flx text format.

Exports meshes (with per-corner render-vert splitting), object hierarchy and
transforms, empties as helpers, cameras, lights, sampled PRS object animation,
and skinned characters (skeleton bone nodes, skin weights/offsets, MOTIONS).
"""

import bpy
import bmesh
import mathutils


def flx_fmt(value):
    """Format a float in European decimal style (comma separator)."""
    return f"{value:f}".replace('.', ',')


def flx_quat(q):
    """Blender Quaternion -> FLX (x, y, z, w) Max row-vector convention.

    The importer conjugates file quats, so we write the conjugate back.
    """
    return (-q.x, -q.y, -q.z, q.w)


def fmt_vec(v):
    return '  '.join(flx_fmt(c) for c in v)


def find_bsdf(bl_mat):
    if not bl_mat.use_nodes:
        return None
    for node in bl_mat.node_tree.nodes:
        if node.type == 'BSDF_PRINCIPLED':
            return node
    return None


def linked_image_path(socket, through_bump=False):
    """Image filepath feeding a BSDF socket (optionally via a Bump node)."""
    if socket is None or not socket.links:
        return None
    node = socket.links[0].from_node
    if through_bump and node.type == 'BUMP':
        height = node.inputs.get('Height')
        if height is None or not height.links:
            return None
        node = height.links[0].from_node
    if node.type == 'TEX_IMAGE' and node.image:
        return node.image.filepath_from_user() or node.image.name
    return None


def gather_corner_normals(mesh):
    """Per-loop normals; corner normals are computed lazily on Blender 4.1+."""
    if hasattr(mesh, 'corner_normals'):
        return [tuple(cn.vector) for cn in mesh.corner_normals]
    return [tuple(loop.normal) for loop in mesh.loops]


def build_render_geometry(mesh, uv_layer, color_attr):
    """Split mesh corners into FLX render-verts.

    Returns (geom_indices, uv_pool, uv_indices, normals, colors, submeshes)
    where submeshes is {material_index: [(rv0, rv1, rv2), ...]}. Corners are
    keyed on (vertex, uv, normal[, color]) so seams and hard edges survive.
    """
    normals = gather_corner_normals(mesh)
    corner_colors = None
    point_colors = None
    if color_attr is not None:
        values = [tuple(c.color) for c in color_attr.data]
        if color_attr.domain == 'CORNER':
            corner_colors = values
        else:
            point_colors = values

    rv_map = {}
    rv_geom_indices = []
    rv_uv_indices = []
    rv_normals = []
    rv_colors = []
    uv_pool = []
    uv_pool_map = {}
    submeshes = {}

    for tri in mesh.loop_triangles:
        rv_tri = []
        for corner in range(3):
            vi = tri.vertices[corner]
            li = tri.loops[corner]
            uv = tuple(uv_layer.data[li].uv) if uv_layer else (0.0, 0.0)
            normal = normals[li] if li < len(normals) else (0.0, 0.0, 1.0)
            if corner_colors is not None:
                color = corner_colors[li]
            elif point_colors is not None:
                color = point_colors[vi]
            else:
                color = None

            key = (vi,
                   round(uv[0], 5), round(uv[1], 5),
                   round(normal[0], 4), round(normal[1], 4), round(normal[2], 4),
                   None if color is None else tuple(round(c, 4) for c in color))
            rv_idx = rv_map.get(key)
            if rv_idx is None:
                rv_idx = len(rv_geom_indices)
                rv_map[key] = rv_idx
                rv_geom_indices.append(vi)
                uv_key = (round(uv[0], 5), round(uv[1], 5))
                ui = uv_pool_map.get(uv_key)
                if ui is None:
                    ui = len(uv_pool)
                    uv_pool_map[uv_key] = ui
                    uv_pool.append(uv)
                rv_uv_indices.append(ui)
                rv_normals.append(normal)
                if color is not None:
                    rv_colors.append(color)
            rv_tri.append(rv_idx)

        submeshes.setdefault(tri.material_index, []).append(tuple(rv_tri))

    return rv_geom_indices, uv_pool, rv_uv_indices, rv_normals, rv_colors, submeshes


def write_wrapped(f, values, per_line=64):
    line_items = []
    for v in values:
        line_items.append(v if isinstance(v, str) else str(v))
        if len(line_items) >= per_line:
            f.write(' '.join(line_items) + ' \n')
            line_items = []
    if line_items:
        f.write(' '.join(line_items) + ' \n')


SEP = '/' * 115


def write_node_header(f, label, name, node_id, parent_id, loc, quat, scale,
                      flags=(), char_id=None, csid=None):
    f.write(f'{SEP}\n')
    f.write(f'{label}   {name}\n')
    f.write(f'NodeID:       {node_id}\n')
    f.write(f'ParentNodeID: {parent_id}\n')
    f.write('LinkID:       -1\n')
    f.write('IsInGroup:    false\n')
    f.write('\n')
    f.write(f'Position:     {fmt_vec(loc)}\n')
    f.write(f'Rotation:     {fmt_vec(quat)}\n')
    f.write(f'Scale:        {fmt_vec(scale)}\n')
    f.write('WireColor:    0\n')
    f.write('Local PRS:    true\n')
    f.write('D3D compliant:false\n')
    f.write('\n')
    f.write(f'Pivot position:  {fmt_vec((0, 0, 0))}\n')
    f.write(f'Pivot rotation:   {fmt_vec((0, 0, 0, 1))}\n')
    f.write('\n')
    for flag in flags:
        f.write(f'{flag}\n')
    if char_id is not None:
        f.write(f'CharID: {char_id}\n')
    if csid is not None:
        f.write(f'CSID:   {csid}\n')
    if flags or char_id is not None:
        f.write('\n')


def write_consolidation(f, positions, rv_geom_indices, uv_pool, rv_uv_indices,
                        rv_normals, rv_colors, submesh_defs, zero_positions=False):
    total_faces = sum(len(faces) for _mid, faces in submesh_defs)

    f.write('CONSOLIDATION\n')
    f.write('\n')
    f.write('TOPOLOGY\n')
    f.write('\n')
    f.write(f'Nb faces:      {total_faces}\n')
    f.write(f'Nb submeshes:  {len(submesh_defs)}\n')
    f.write('\n')

    for s_idx, (s_mat_id, s_faces) in enumerate(submesh_defs):
        f.write(f'Submesh #{s_idx}\n')
        f.write(f'Material ID:   {s_mat_id}\n')
        f.write('SmGrps:        1\n')
        f.write(f'NbFaces:       {len(s_faces)}\n')
        f.write('NbVerts:       0\n')
        f.write('NbSubstrips:   0\n')
        f.write('\n')

    for s_idx, (_s_mat_id, s_faces) in enumerate(submesh_defs):
        f.write(f'Submesh #{s_idx} ({len(s_faces)} faces)\n')
        for face in s_faces:
            f.write(f'{face[0]} {face[1]} {face[2]}\n')
        f.write('\n')

    f.write('Face normals:\n')
    f.write('(not available)\n')
    f.write('\n')

    f.write('GEOMETRY\n')
    f.write('\n')
    f.write(f'Nb GeomPts:    {len(positions)}\n')
    f.write(f'Nb Verts:      {len(rv_geom_indices)}\n')
    f.write(f'Nb TVerts:     {len(uv_pool)}\n')
    f.write('\n')

    f.write('Indexed geometry:\n')
    write_wrapped(f, rv_geom_indices)
    f.write('\n')

    f.write(f'Vertices: ({len(positions)})\n')
    for pos in positions:
        if zero_positions:
            f.write(f'{flx_fmt(0)} {flx_fmt(0)} {flx_fmt(0)} \n')
        else:
            f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])} \n')
    f.write('\n')

    f.write('Indexed UVWs:\n')
    write_wrapped(f, rv_uv_indices)
    f.write('\n')

    f.write(f'UVW mappings: ({len(uv_pool)})\n')
    for uv in uv_pool:
        f.write(f'{flx_fmt(uv[0])} {flx_fmt(uv[1])} \n')
    f.write('\n')

    f.write(f'Vertex normals: ({len(rv_normals)})\n')
    for n in rv_normals:
        f.write(f'{flx_fmt(n[0])} {flx_fmt(n[1])} {flx_fmt(n[2])} \n')
    f.write('\n')

    if rv_colors:
        f.write(f'Vertex colors: ({len(rv_colors)})\n')
        for c in rv_colors:
            f.write(f'{flx_fmt(c[0])} {flx_fmt(c[1])} {flx_fmt(c[2])} \n')
        f.write('\n')
        f.write(f'Vertex alpha: ({len(rv_colors)})\n')
        for c in rv_colors:
            f.write(f'{flx_fmt(c[3] if len(c) > 3 else 1.0)}\n')
        f.write('\n')

    f.write('MATERIALS\n')
    f.write('\n')
    local_mats = sorted(set(mid for mid, _faces in submesh_defs))
    f.write(f'Nb materials:  {len(local_mats)}\n')
    f.write('\n')
    for lm_idx, lm_id in enumerate(local_mats):
        f.write(f'Material #{lm_idx}:\n')
        f.write(f'    Material ID: {lm_id}\n')
        f.write('\n')


def triangulated_copy(source_mesh, name):
    """Triangulated standalone copy of a mesh datablock."""
    bm = bmesh.new()
    bm.from_mesh(source_mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.calc_loop_triangles()
    return mesh


def collect_characters(mesh_objects, pool):
    """Find armature-skinned characters among the exported objects."""
    characters = []
    armatures = {}
    for obj in mesh_objects:
        for mod in obj.modifiers:
            if mod.type == 'ARMATURE' and mod.object is not None:
                armatures.setdefault(mod.object, []).append(obj)
    for arm_obj, skins in armatures.items():
        char_id = arm_obj.get('flx_char_id', len(characters))
        bones = []
        used_csids = set()
        next_csid = 0
        csid_of = {}
        for bone in arm_obj.data.bones:
            csid = bone.get('flx_csid')
            if csid is None:
                while next_csid in used_csids:
                    next_csid += 1
                csid = next_csid
            csid = int(csid)
            used_csids.add(csid)
            csid_of[bone.name] = csid
        for bone in arm_obj.data.bones:
            parent_csid = csid_of[bone.parent.name] if bone.parent else -1
            bones.append((bone, csid_of[bone.name], parent_csid))
        characters.append({
            'arm': arm_obj, 'char_id': char_id, 'bones': bones,
            'csid_of': csid_of, 'skins': skins,
            'bind': {csid_of[b.name]: arm_obj.matrix_world @ b.matrix_local
                     for b in arm_obj.data.bones},
        })
    return characters


def save(context, filepath, selected_only=False, operator=None):
    """Main export function."""
    def report(kind, msg):
        if operator is not None:
            operator.report({kind}, msg)

    scn = context.scene
    depsgraph = context.evaluated_depsgraph_get()

    if selected_only:
        pool = list(context.selected_objects)
    else:
        pool = [o for o in scn.objects if o.visible_get()]
    mesh_objects = [o for o in pool if o.type == 'MESH']
    helper_objects = [o for o in pool if o.type == 'EMPTY']
    camera_objects = [o for o in pool if o.type == 'CAMERA']
    light_objects = [o for o in pool if o.type == 'LIGHT']

    if not mesh_objects:
        report('ERROR', "Nothing to export: no visible mesh objects"
                        + (" selected" if selected_only else " in the scene"))
        return {'CANCELLED'}

    characters = collect_characters(mesh_objects, pool)
    skin_objects = {o for c in characters for o in c['skins']}
    plain_meshes = [o for o in mesh_objects if o not in skin_objects]

    # Node IDs: plain meshes, skins, bones, then empties/cameras/lights
    node_ids = {}
    next_id = 1
    for obj in plain_meshes + [o for o in mesh_objects if o in skin_objects]:
        node_ids[obj] = next_id
        next_id += 1
    for char in characters:
        char['bone_node_ids'] = {}
        for _bone, csid, _parent in char['bones']:
            char['bone_node_ids'][csid] = next_id
            next_id += 1
    for obj in helper_objects + camera_objects + light_objects:
        node_ids[obj] = next_id
        next_id += 1

    def node_prs(obj, matrix=None):
        """(parent_id, loc, quat, scale) — local when the parent is exported."""
        if matrix is None:
            if obj.parent is not None and obj.parent in node_ids:
                return (node_ids[obj.parent],) + tuple(obj.matrix_local.decompose())
            matrix = obj.matrix_world
            return (0,) + tuple(matrix.decompose())
        return (0,) + tuple(matrix.decompose())

    # Materials and textures
    all_materials = {}
    all_textures = {}
    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material and slot.material not in all_materials:
                all_materials[slot.material] = len(all_materials)
                if slot.material.use_nodes:
                    for node in slot.material.node_tree.nodes:
                        if node.type == 'TEX_IMAGE' and node.image:
                            img_path = node.image.filepath_from_user() or node.image.name
                            if img_path and img_path not in all_textures:
                                all_textures[img_path] = len(all_textures)

    # ── Animation sampling (one pass over the frame range) ──
    animated = [o for o in (mesh_objects + helper_objects + camera_objects
                            + light_objects)
                if o.animation_data and o.animation_data.action]
    motion_chars = [c for c in characters
                    if c['arm'].animation_data and c['arm'].animation_data.action]

    controller_tracks = {o: [] for o in animated}   # obj -> [(loc, quat, scale)]
    motion_tracks = {c['char_id']: {csid: [] for _b, csid, _p in c['bones']}
                     for c in motion_chars}

    n_samples = scn.frame_end - scn.frame_start + 1
    if (animated or motion_chars) and n_samples > 0:
        saved_frame = scn.frame_current
        for frame in range(scn.frame_start, scn.frame_end + 1):
            scn.frame_set(frame)
            dg = context.evaluated_depsgraph_get()
            for obj in animated:
                ev = obj.evaluated_get(dg)
                if obj.parent is not None and obj.parent in node_ids:
                    pw = obj.parent.evaluated_get(dg).matrix_world
                    local = pw.inverted_safe() @ ev.matrix_world
                else:
                    local = ev.matrix_world.copy()
                controller_tracks[obj].append(local.decompose())
            for char in motion_chars:
                arm_ev = char['arm'].evaluated_get(dg)
                aw = arm_ev.matrix_world
                pose_world = {}
                for bone, csid, parent_csid in char['bones']:
                    pb = arm_ev.pose.bones.get(bone.name)
                    if pb is None:
                        continue
                    pose_world[csid] = aw @ pb.matrix
                for bone, csid, parent_csid in char['bones']:
                    if csid not in pose_world:
                        continue
                    if parent_csid in pose_world:
                        local = pose_world[parent_csid].inverted_safe() @ pose_world[csid]
                    else:
                        local = pose_world[csid]
                    loc, rot, _scale = local.decompose()
                    motion_tracks[char['char_id']][csid].append((loc, rot))
        scn.frame_set(saved_frame)

    n_controllers = len([o for o in animated if controller_tracks[o]])
    n_bone_records = sum(len(c['bones']) for c in characters)

    with open(filepath, 'w', encoding='latin-1', errors='replace') as f:
        f.write('// File created by FLEXPORTER\n')
        f.write('// Copyright (c) 2000 Pierre Terdiman\n')
        f.write('\n')

        f.write(f'{SEP}\n')
        f.write('GENERAL INFORMATION\n')
        f.write(f'First frame: {scn.frame_start}\n')
        f.write(f'Last frame: {scn.frame_end}\n')
        f.write(f'Frame rate: {int(scn.render.fps)}\n')
        f.write('Ticks per frame: 160\n')
        f.write(f'Background color: {flx_fmt(0)} {flx_fmt(0)} {flx_fmt(0)}\n')
        f.write(f'Global ambient color: {flx_fmt(0.5)} {flx_fmt(0.5)} {flx_fmt(0.5)}\n')
        f.write(f'Number of geom objects:      {len(plain_meshes) + n_bone_records}\n')
        f.write(f'Number of derived objects:   {len(skin_objects)}\n')
        f.write(f'Number of cameras:           {len(camera_objects)}\n')
        f.write(f'Number of lights:            {len(light_objects)}\n')
        f.write('Number of shapes:            0\n')
        f.write(f'Number of helpers:           {len(helper_objects)}\n')
        f.write(f'Number of controllers:       {n_controllers}\n')
        f.write(f'Number of materials:         {len(all_materials)}\n')
        f.write(f'Number of texmaps:           {len(all_textures)}\n')
        f.write('Number of unknown nodes:     0\n')
        f.write('Number of object-free nodes: 0\n')
        f.write('\n')

        f.write(f'{SEP}\n')
        f.write('MESHES\n')
        f.write('\n')

        # Plain meshes (modifiers applied via depsgraph)
        for obj in plain_meshes:
            eval_obj = obj.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()
            mesh = triangulated_copy(eval_mesh, f"__flx_export_{obj.name}")
            eval_obj.to_mesh_clear()

            positions = [tuple(v.co) for v in mesh.vertices]
            uv_layer = mesh.uv_layers.active
            color_attr = mesh.color_attributes.active_color if mesh.color_attributes else None
            (rv_gi, uv_pool, rv_ui, rv_n, rv_c, submesh_map) = \
                build_render_geometry(mesh, uv_layer, color_attr)

            submesh_defs = []
            for mat_idx in sorted(submesh_map.keys()):
                if mat_idx < len(obj.material_slots) and obj.material_slots[mat_idx].material:
                    flx_mat_id = all_materials.get(obj.material_slots[mat_idx].material, -1)
                else:
                    flx_mat_id = -1
                submesh_defs.append((flx_mat_id, submesh_map[mat_idx]))
            total_faces = sum(len(fs) for _m, fs in submesh_defs)

            parent_id, loc, rot, scale = node_prs(obj)
            write_node_header(f, 'GeomObject:', obj.name, node_ids[obj], parent_id,
                              loc, flx_quat(rot), scale)

            f.write('MAX native mesh data:\n')
            f.write(f'{total_faces} faces\n')
            f.write(f'{len(positions)} vertices\n')
            f.write(f'{len(uv_pool)} mapping coordinates\n')
            f.write(f'{len(rv_c)} vertex colors\n')
            f.write('0 -> flags\n')
            f.write('Parity is false.\n')
            f.write('\n')
            f.write('Vertices:\n')
            for pos in positions:
                f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])}\n')
            f.write('\n')

            write_consolidation(f, positions, rv_gi, uv_pool, rv_ui, rv_n, rv_c,
                                submesh_defs)
            bpy.data.meshes.remove(mesh)

        # Skeleton bone records
        for char in characters:
            bind = char['bind']
            for bone, csid, parent_csid in char['bones']:
                world = bind[csid]
                if parent_csid in bind:
                    local = bind[parent_csid].inverted_safe() @ world
                    parent_id = char['bone_node_ids'][parent_csid]
                else:
                    local = world
                    parent_id = 0
                loc, rot, scale = local.decompose()
                write_node_header(f, 'GeomObject:', bone.name,
                                  char['bone_node_ids'][csid], parent_id,
                                  loc, flx_quat(rot), scale,
                                  flags=('(Skeleton object)',),
                                  char_id=char['char_id'], csid=csid)

        # Skins (base mesh, bind pose, zeroed consolidated positions)
        for char in characters:
            for obj in char['skins']:
                mesh = triangulated_copy(obj.data, f"__flx_skin_{obj.name}")
                positions = [tuple(v.co) for v in mesh.vertices]
                uv_layer = mesh.uv_layers.active
                color_attr = mesh.color_attributes.active_color if mesh.color_attributes else None
                (rv_gi, uv_pool, rv_ui, rv_n, rv_c, submesh_map) = \
                    build_render_geometry(mesh, uv_layer, color_attr)

                submesh_defs = []
                for mat_idx in sorted(submesh_map.keys()):
                    if mat_idx < len(obj.material_slots) and obj.material_slots[mat_idx].material:
                        flx_mat_id = all_materials.get(obj.material_slots[mat_idx].material, -1)
                    else:
                        flx_mat_id = -1
                    submesh_defs.append((flx_mat_id, submesh_map[mat_idx]))
                total_faces = sum(len(fs) for _m, fs in submesh_defs)

                # Influences per base vertex from vertex groups matching bones
                csid_of_group = {}
                for gi, vg in enumerate(obj.vertex_groups):
                    if vg.name in char['csid_of']:
                        csid_of_group[gi] = char['csid_of'][vg.name]
                root_csid = next((csid for _b, csid, p in char['bones'] if p == -1),
                                 char['bones'][0][1])
                bind = char['bind']
                obj_world = obj.matrix_world

                bones_nb, bone_ids, weights, offsets = [], [], [], []
                for v in mesh.vertices:
                    infl = [(csid_of_group[g.group], g.weight) for g in v.groups
                            if g.group in csid_of_group and g.weight > 1e-5]
                    if not infl:
                        infl = [(root_csid, 1.0)]
                    total = sum(w for _c, w in infl)
                    v_world = obj_world @ v.co
                    bones_nb.append(len(infl))
                    for csid, w in infl:
                        bone_ids.append(csid)
                        weights.append(w / total if total > 0 else 0.0)
                        off = bind[csid].inverted_safe() @ v_world
                        offsets.append((off.x, off.y, off.z))

                parent_id, loc, rot, scale = node_prs(obj)
                write_node_header(f, 'GeomObject:', obj.name, node_ids[obj],
                                  parent_id, loc, flx_quat(rot), scale,
                                  flags=('(Skin)',), char_id=char['char_id'])

                f.write('MAX native mesh data:\n')
                f.write(f'{total_faces} faces\n')
                f.write(f'{len(positions)} vertices\n')
                f.write(f'{len(uv_pool)} mapping coordinates\n')
                f.write('0 vertex colors\n')
                f.write('0 -> flags\n')
                f.write('Parity is false.\n')
                f.write('\n')

                f.write('Bones Nb:\n')
                write_wrapped(f, bones_nb)
                f.write('\n')
                f.write('Bones ID:\n')
                write_wrapped(f, bone_ids)
                f.write('\n')
                f.write('Weights:\n')
                write_wrapped(f, [flx_fmt(w) for w in weights])
                f.write('\n')
                f.write('Offset vectors:\n')
                for off in offsets:
                    f.write(f'{flx_fmt(off[0])} {flx_fmt(off[1])} {flx_fmt(off[2])}\n')
                f.write('\n')

                f.write(f'Skeletal information: {len(char["bones"])} bones:\n')
                f.write('(CSID, parent CSID)\n')
                for _bone, csid, parent_csid in char['bones']:
                    parent_val = 4294967295 if parent_csid == -1 else parent_csid
                    f.write(f'{csid} {parent_val}\n')
                f.write('\n')

                write_consolidation(f, positions, rv_gi, uv_pool, rv_ui, rv_n,
                                    rv_c, submesh_defs, zero_positions=True)
                bpy.data.meshes.remove(mesh)

        # Cameras
        if camera_objects:
            f.write(f'{SEP}\n')
            f.write('CAMERAS\n')
            f.write('\n')
            import math
            for obj in camera_objects:
                parent_id, loc, rot, scale = node_prs(obj)
                write_node_header(f, 'Camera:', obj.name, node_ids[obj], parent_id,
                                  loc, flx_quat(rot), scale)
                cam = obj.data
                if cam.type == 'ORTHO':
                    f.write('Type: orthographic\n')
                    f.write(f'Width: {flx_fmt(cam.ortho_scale)}\n')
                else:
                    f.write('Type: perspective\n')
                    f.write(f'Field Of View: {flx_fmt(math.degrees(cam.angle))}\n')
                f.write(f'Near clip: {flx_fmt(cam.clip_start)}\n')
                f.write(f'Far clip: {flx_fmt(cam.clip_end)}\n')
                f.write('\n')

        # Lights
        if light_objects:
            f.write(f'{SEP}\n')
            f.write('LIGHTS\n')
            f.write('\n')
            import math
            for obj in light_objects:
                parent_id, loc, rot, scale = node_prs(obj)
                write_node_header(f, 'Light:', obj.name, node_ids[obj], parent_id,
                                  loc, flx_quat(rot), scale)
                light = obj.data
                if light.type == 'SPOT':
                    f.write('Type: free spot light\n')
                elif light.type == 'SUN':
                    f.write('Type: directional light\n')
                else:
                    f.write('Type: omnidirectional light\n')
                f.write('(Cast shadows)\n' if light.use_shadow
                        else "(Doesn't cast shadows)\n")
                f.write(f'Color: {flx_fmt(light.color[0])} {flx_fmt(light.color[1])} '
                        f'{flx_fmt(light.color[2])}\n')
                intensity = (light.energy if light.type == 'SUN'
                             else light.energy / 100.0)
                f.write(f'Intensity (Multiplier): {flx_fmt(intensity)}\n')
                if light.type == 'SPOT':
                    falloff = math.degrees(light.spot_size)
                    hotspot = falloff * (1.0 - light.spot_blend)
                    f.write(f'Hotspot: {flx_fmt(hotspot)}\n')
                    f.write(f'Falloff: {flx_fmt(falloff)}\n')
                f.write('\n')

        # Helpers (empties)
        if helper_objects:
            f.write(f'{SEP}\n')
            f.write('HELPERS\n')
            f.write('\n')
            for obj in helper_objects:
                parent_id, loc, rot, scale = node_prs(obj)
                f.write(f'{SEP}\n')
                f.write(f'Helper:       {obj.name}\n')
                f.write(f'NodeID:       {node_ids[obj]}\n')
                f.write(f'ParentNodeID: {parent_id}\n')
                f.write('\n')
                f.write(f'Position:     {fmt_vec(loc)}\n')
                f.write(f'Rotation:     {fmt_vec(flx_quat(rot))}\n')
                f.write(f'Scale:        {fmt_vec(scale)}\n')
                f.write('Helper type: dummy object\n')
                f.write('\n')

        # Global textures
        f.write(f'{SEP}\n')
        f.write('TEXTURES\n')
        f.write('\n')
        for img_path, tex_id in all_textures.items():
            f.write(f'{SEP}\n')
            f.write(f'Texture: {img_path}\n')
            f.write('\n')
            f.write(f'TextureID:    {tex_id}\n')
            f.write('\n')
            f.write('Cropping values:\n')
            f.write(f'OffsetU: {flx_fmt(0)}\n')
            f.write(f'OffsetV: {flx_fmt(0)}\n')
            f.write(f'ScaleU: {flx_fmt(1)}\n')
            f.write(f'ScaleV: {flx_fmt(1)}\n')
            f.write('\n')
            f.write('Texture matrix:\n')
            f.write(f'{flx_fmt(1)} {flx_fmt(0)} {flx_fmt(0)}\n')
            f.write(f'{flx_fmt(0)} {flx_fmt(1)} {flx_fmt(0)}\n')
            f.write(f'{flx_fmt(0)} {flx_fmt(0)} {flx_fmt(1)}\n')
            f.write(f'{flx_fmt(0)} {flx_fmt(0)} {flx_fmt(0)}\n')
            f.write('\n')
        f.write('\n')

        # Global materials
        f.write(f'{SEP}\n')
        f.write('MATERIALS\n')
        f.write('\n')
        for bl_mat, mat_id in all_materials.items():
            bsdf = find_bsdf(bl_mat)

            def tex_id_of(path):
                return all_textures.get(path, -1) if path else -1

            diffuse_tex_id = opacity_tex_id = bump_tex_id = -1
            if bsdf is not None:
                diffuse_tex_id = tex_id_of(linked_image_path(bsdf.inputs.get('Base Color')))
                opacity_tex_id = tex_id_of(linked_image_path(bsdf.inputs.get('Alpha')))
                bump_tex_id = tex_id_of(
                    linked_image_path(bsdf.inputs.get('Normal'), through_bump=True))

            f.write(f'{SEP}\n')
            f.write(f'Material: {bl_mat.name}\n')
            f.write(f'MaterialID:              {mat_id}\n')
            f.write('Ambient map ID:          -1\n')
            f.write(f'Diffuse map ID:          {diffuse_tex_id}\n')
            f.write('Specular map ID:         -1\n')
            f.write('Shininess map ID:        -1\n')
            f.write('Shining Strength map ID: -1\n')
            f.write('SelfIllum map ID:        -1\n')
            f.write(f'Opacity map ID:          {opacity_tex_id}\n')
            f.write('Filter map ID:           -1\n')
            f.write(f'Bump map ID:             {bump_tex_id}\n')
            f.write('Reflexion map ID:        -1\n')
            f.write('Refraction map ID:       -1\n')
            f.write('Displacement map ID:     -1\n')
            for coeff_name in ['Ambient', 'Diffuse', 'Specular', 'Shininess',
                               'Shining Strength', 'Self Illum', 'Opacity',
                               'Filter', 'Bump', 'Reflexion', 'Refraction',
                               'Displacement']:
                f.write(f'{coeff_name} Coeff:           {flx_fmt(1)}\n')

            dc = (0.588, 0.588, 0.588)
            sc = (0.9, 0.9, 0.9)
            shininess = 0.1
            opacity = 1.0
            if bsdf is not None:
                bc = bsdf.inputs.get('Base Color')
                if bc:
                    dc = tuple(bc.default_value[:3])
                rough = bsdf.inputs.get('Roughness')
                if rough:
                    shininess = max(0.0, 1.0 - rough.default_value)
                alpha = bsdf.inputs.get('Alpha')
                if alpha:
                    opacity = alpha.default_value
            two_sided = not getattr(bl_mat, 'use_backface_culling', True)

            f.write(f'Ambient Color:           {flx_fmt(dc[0])} {flx_fmt(dc[1])} {flx_fmt(dc[2])}\n')
            f.write(f'Diffuse Color:           {flx_fmt(dc[0])} {flx_fmt(dc[1])} {flx_fmt(dc[2])}\n')
            f.write(f'Specular Color:          {flx_fmt(sc[0])} {flx_fmt(sc[1])} {flx_fmt(sc[2])}\n')
            f.write(f'Filter Color:            {flx_fmt(0.5)} {flx_fmt(0.5)} {flx_fmt(0.5)}\n')
            f.write('Shading:                 3\n')
            f.write('Soften:                  false\n')
            f.write('FaceMap:                 false\n')
            f.write(f'TwoSided:                {"true" if two_sided else "false"}\n')
            f.write('Wire:                    false\n')
            f.write('WireUnits:               false\n')
            f.write('FalloffOut:              false\n')
            f.write('Transparency type:       2\n')
            f.write(f'Shininess:               {flx_fmt(shininess)}\n')
            f.write(f'ShiningStrength:         {flx_fmt(0)}\n')
            f.write(f'SelfIllum:               {flx_fmt(0)}\n')
            f.write(f'Opacity:                 {flx_fmt(opacity)}\n')
            f.write(f'OpaFalloff:              {flx_fmt(0)}\n')
            f.write(f'WireSize:                {flx_fmt(1)}\n')
            f.write(f'IOR:                     {flx_fmt(1.5)}\n')
            f.write(f'Bounce:                  {flx_fmt(1)}\n')
            f.write(f'Static Friction:         {flx_fmt(0)}\n')
            f.write(f'Sliding Friction:        {flx_fmt(0)}\n')
            f.write('\n')

        # Controllers (sampled PRS object animation)
        f.write(f'{SEP}\n')
        f.write('CONTROLLERS\n')
        f.write('\n')
        ctrl_id = 0
        for obj in animated:
            track = controller_tracks[obj]
            if not track:
                continue
            f.write(f'{SEP}\n')
            f.write('Controller: PRS\n')
            f.write(f'Controller ID: {ctrl_id}\n')
            f.write(f'Owner ID: {node_ids[obj]}\n')
            f.write('Controller data: \n')
            f.write('PRS controller, sampling mode.\n')
            f.write(f'{len(track)} samples, sampling rate = 1\n')
            floats = []
            for loc, rot, scale in track:
                fq = flx_quat(rot)
                floats.extend([loc.x, loc.y, loc.z, fq[0], fq[1], fq[2], fq[3],
                               scale.x, scale.y, scale.z])
            write_wrapped(f, [flx_fmt(v) for v in floats])
            f.write('\n')
            ctrl_id += 1

        # Motions (bone animation per character)
        if motion_chars:
            f.write(f'{SEP}\n')
            f.write('MOTIONS\n')
            f.write('\n')
            for char in motion_chars:
                tracks = motion_tracks[char['char_id']]
                n_frames = max((len(t) for t in tracks.values()), default=0)
                if n_frames == 0:
                    continue
                f.write(f'{SEP}\n')
                f.write(f"Motion for character: {char['char_id']}\n")
                f.write(f"Number of bones:  {len(char['bones'])}\n")
                f.write('Number of vbones: 0\n')
                f.write('Local PRS: true\n')
                f.write('Motion name: BlenderMotion\n')
                f.write('Motion type: Undefined\n')
                for _bone, csid, _parent in char['bones']:
                    frames = tracks.get(csid, [])
                    f.write(f'CSID:    {csid}\n')
                    f.write(f'#frames: {len(frames)}\n')
                    f.write('(tx, ty, tz)\n')
                    f.write('(qx qy qz qw)\n')
                    for loc, rot in frames:
                        fq = flx_quat(rot)
                        f.write(f'{flx_fmt(loc.x)} {flx_fmt(loc.y)} {flx_fmt(loc.z)}\n')
                        f.write(f'{flx_fmt(fq[0])} {flx_fmt(fq[1])} {flx_fmt(fq[2])} '
                                f'{flx_fmt(fq[3])}\n')
                f.write('\n')

    parts = [f"{len(plain_meshes)} meshes"]
    if characters:
        parts.append(f"{len(characters)} character(s) "
                     f"({n_bone_records} bones, {len(skin_objects)} skins)")
    if camera_objects or light_objects:
        parts.append(f"{len(camera_objects)} cameras, {len(light_objects)} lights")
    if n_controllers:
        parts.append(f"{n_controllers} controllers")
    report('INFO', "FLX export: " + ", ".join(parts))
    return {'FINISHED'}
