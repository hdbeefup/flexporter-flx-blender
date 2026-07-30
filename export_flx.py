"""FLX exporter — writes the Blender scene to Flexporter .flx text format."""

import bpy
import bmesh


def flx_fmt(value):
    """Format a float in European decimal style (comma separator)."""
    return f"{value:f}".replace('.', ',')


def flx_quat(q):
    """Blender Quaternion -> FLX (x, y, z, w) Max row-vector convention.

    The importer conjugates file quats, so we write the conjugate back.
    """
    return (-q.x, -q.y, -q.z, q.w)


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


def write_wrapped_ints(f, values, per_line=64):
    line_items = []
    for v in values:
        line_items.append(str(v))
        if len(line_items) >= per_line:
            f.write(' '.join(line_items) + ' \n')
            line_items = []
    if line_items:
        f.write(' '.join(line_items) + ' \n')


def save(context, filepath, selected_only=False, operator=None):
    """Main export function."""
    def report(kind, msg):
        if operator is not None:
            operator.report({kind}, msg)

    depsgraph = context.evaluated_depsgraph_get()

    if selected_only:
        pool = context.selected_objects
    else:
        pool = [o for o in context.scene.objects if o.visible_get()]
    mesh_objects = [o for o in pool if o.type == 'MESH']
    helper_objects = [o for o in pool if o.type == 'EMPTY']

    if not mesh_objects:
        report('ERROR', "Nothing to export: no visible mesh objects"
                        + (" selected" if selected_only else " in the scene"))
        return {'CANCELLED'}

    # Node IDs for every exported object (meshes + empties), 1-based
    node_ids = {}
    for obj in mesh_objects + helper_objects:
        node_ids[obj] = len(node_ids) + 1

    def node_prs(obj):
        """(parent_id, position, quat, scale) — local when parent is exported."""
        if obj.parent is not None and obj.parent in node_ids:
            parent_id = node_ids[obj.parent]
            matrix = obj.matrix_local
        else:
            parent_id = 0
            matrix = obj.matrix_world
        loc, rot, scale = matrix.decompose()
        return parent_id, loc, flx_quat(rot), scale

    # Collect materials and textures
    all_materials = {}  # blender_mat -> mat_id
    all_textures = {}   # image_path -> tex_id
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

    sep = '/' * 115

    with open(filepath, 'w', encoding='latin-1', errors='replace') as f:
        f.write('// File created by FLEXPORTER\n')
        f.write('// Copyright (c) 2000 Pierre Terdiman\n')
        f.write('\n')

        scn = context.scene
        f.write(f'{sep}\n')
        f.write('GENERAL INFORMATION\n')
        f.write(f'First frame: {scn.frame_start}\n')
        f.write(f'Last frame: {scn.frame_end}\n')
        f.write(f'Frame rate: {int(scn.render.fps)}\n')
        f.write('Ticks per frame: 160\n')
        f.write(f'Background color: {flx_fmt(0)} {flx_fmt(0)} {flx_fmt(0)}\n')
        f.write(f'Global ambient color: {flx_fmt(0.5)} {flx_fmt(0.5)} {flx_fmt(0.5)}\n')
        f.write(f'Number of geom objects:      {len(mesh_objects)}\n')
        f.write('Number of derived objects:   0\n')
        f.write('Number of cameras:           0\n')
        f.write('Number of lights:            0\n')
        f.write('Number of shapes:            0\n')
        f.write(f'Number of helpers:           {len(helper_objects)}\n')
        f.write('Number of controllers:       0\n')
        f.write(f'Number of materials:         {len(all_materials)}\n')
        f.write(f'Number of texmaps:           {len(all_textures)}\n')
        f.write('Number of unknown nodes:     0\n')
        f.write('Number of object-free nodes: 0\n')
        f.write('\n')

        f.write(f'{sep}\n')
        f.write('MESHES\n')
        f.write('\n')

        for obj in mesh_objects:
            eval_obj = obj.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()

            # Triangulate into a temporary mesh (never mutate the evaluated one)
            bm = bmesh.new()
            bm.from_mesh(eval_mesh)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            mesh = bpy.data.meshes.new(f"__flx_export_{obj.name}")
            bm.to_mesh(mesh)
            bm.free()
            eval_obj.to_mesh_clear()

            mesh.calc_loop_triangles()

            positions = [tuple(v.co) for v in mesh.vertices]
            uv_layer = mesh.uv_layers.active
            color_attr = mesh.color_attributes.active_color if mesh.color_attributes else None

            (rv_geom_indices, uv_pool, rv_uv_indices, rv_normals, rv_colors,
             submesh_map) = build_render_geometry(mesh, uv_layer, color_attr)

            submesh_defs = []   # (flx_mat_id, faces)
            for mat_idx in sorted(submesh_map.keys()):
                if mat_idx < len(obj.material_slots) and obj.material_slots[mat_idx].material:
                    flx_mat_id = all_materials.get(obj.material_slots[mat_idx].material, -1)
                else:
                    flx_mat_id = -1
                submesh_defs.append((flx_mat_id, submesh_map[mat_idx]))

            total_faces = sum(len(faces) for _mid, faces in submesh_defs)
            parent_id, loc, quat, scale = node_prs(obj)

            f.write(f'{sep}\n')
            f.write(f'GeomObject:   {obj.name}\n')
            f.write(f'NodeID:       {node_ids[obj]}\n')
            f.write(f'ParentNodeID: {parent_id}\n')
            f.write('LinkID:       -1\n')
            f.write('IsInGroup:    false\n')
            f.write('\n')
            f.write(f'Position:     {flx_fmt(loc.x)}  {flx_fmt(loc.y)}  {flx_fmt(loc.z)}\n')
            f.write(f'Rotation:     {flx_fmt(quat[0])}  {flx_fmt(quat[1])}  '
                    f'{flx_fmt(quat[2])}  {flx_fmt(quat[3])}\n')
            f.write(f'Scale:        {flx_fmt(scale.x)}  {flx_fmt(scale.y)}  {flx_fmt(scale.z)}\n')
            f.write('WireColor:    0\n')
            f.write('Local PRS:    true\n')
            f.write('D3D compliant:false\n')
            f.write('\n')
            f.write(f'Pivot position:  {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}\n')
            f.write(f'Pivot rotation:   {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(1)}\n')
            f.write('\n')

            f.write('MAX native mesh data:\n')
            f.write(f'{total_faces} faces\n')
            f.write(f'{len(positions)} vertices\n')
            f.write(f'{len(uv_pool)} mapping coordinates\n')
            f.write(f'{len(rv_colors)} vertex colors\n')
            f.write('0 -> flags\n')
            f.write('Parity is false.\n')
            f.write('\n')

            f.write('Vertices:\n')
            for pos in positions:
                f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])}\n')
            f.write('\n')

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
            write_wrapped_ints(f, rv_geom_indices)
            f.write('\n')

            f.write(f'Vertices: ({len(positions)})\n')
            for pos in positions:
                f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])} \n')
            f.write('\n')

            f.write('Indexed UVWs:\n')
            write_wrapped_ints(f, rv_uv_indices)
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
                    alpha = c[3] if len(c) > 3 else 1.0
                    f.write(f'{flx_fmt(alpha)}\n')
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

            bpy.data.meshes.remove(mesh)

        # Helpers (empties) — keeps hierarchy nodes addressable
        if helper_objects:
            f.write(f'{sep}\n')
            f.write('HELPERS\n')
            f.write('\n')
            for obj in helper_objects:
                parent_id, loc, quat, scale = node_prs(obj)
                f.write(f'{sep}\n')
                f.write(f'Helper:       {obj.name}\n')
                f.write(f'NodeID:       {node_ids[obj]}\n')
                f.write(f'ParentNodeID: {parent_id}\n')
                f.write('\n')
                f.write(f'Position:     {flx_fmt(loc.x)}  {flx_fmt(loc.y)}  {flx_fmt(loc.z)}\n')
                f.write(f'Rotation:     {flx_fmt(quat[0])}  {flx_fmt(quat[1])}  '
                        f'{flx_fmt(quat[2])}  {flx_fmt(quat[3])}\n')
                f.write(f'Scale:        {flx_fmt(scale.x)}  {flx_fmt(scale.y)}  '
                        f'{flx_fmt(scale.z)}\n')
                f.write('Helper type: dummy object\n')
                f.write('\n')

        # Global textures
        f.write(f'{sep}\n')
        f.write('TEXTURES\n')
        f.write('\n')
        for img_path, tex_id in all_textures.items():
            f.write(f'{sep}\n')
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
        f.write(f'{sep}\n')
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

            f.write(f'{sep}\n')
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
                               'Filter', 'Bump', 'Reflexion', 'Refraction', 'Displacement']:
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

        f.write(f'{sep}\n')
        f.write('CONTROLLERS\n')
        f.write('\n')

    report('INFO', f"FLX export: {len(mesh_objects)} meshes, "
                   f"{len(helper_objects)} helpers, {len(all_materials)} materials")
    return {'FINISHED'}
