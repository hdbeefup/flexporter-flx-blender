"""FLX exporter — writes Blender scene to Flexporter .flx text format."""

import os
import bpy
import bmesh


def flx_fmt(value):
    """Format a float in European decimal style (comma separator)."""
    return f"{value:f}".replace('.', ',')


def to_flx_coords(v):
    """Pass through coordinates (D3D compliant=false: both Blender and FLX are Z-up)."""
    return (v[0], v[1], v[2])


def save(context, filepath, selected_only=False):
    """Main export function."""
    depsgraph = context.evaluated_depsgraph_get()

    # Collect mesh objects
    if selected_only:
        objects = [o for o in context.selected_objects if o.type == 'MESH']
    else:
        objects = [o for o in context.scene.objects if o.type == 'MESH' and o.visible_get()]

    if not objects:
        return {'CANCELLED'}

    # Collect all materials and textures used
    all_materials = {}  # blender_mat -> mat_id
    all_textures = {}   # image_path -> tex_id
    mat_id_counter = 0
    tex_id_counter = 0

    for obj in objects:
        for slot in obj.material_slots:
            if slot.material and slot.material not in all_materials:
                all_materials[slot.material] = mat_id_counter
                mat_id_counter += 1
                # Check for textures in material nodes
                if slot.material.use_nodes:
                    for node in slot.material.node_tree.nodes:
                        if node.type == 'TEX_IMAGE' and node.image:
                            img_path = node.image.filepath_from_user()
                            if img_path and img_path not in all_textures:
                                all_textures[img_path] = tex_id_counter
                                tex_id_counter += 1

    sep = '/' * 115

    with open(filepath, 'w', encoding='latin-1') as f:
        f.write('// File created by FLEXPORTER\n')
        f.write('// Copyright (c) 2000 Pierre Terdiman\n')
        f.write('\n')

        # General information
        f.write(f'{sep}\n')
        f.write('GENERAL INFORMATION\n')
        f.write('First frame: 0\n')
        f.write('Last frame: 0\n')
        f.write('Frame rate: 30\n')
        f.write('Ticks per frame: 160\n')
        f.write(f'Background color: {flx_fmt(0)} {flx_fmt(0)} {flx_fmt(0)}\n')
        f.write(f'Global ambient color: {flx_fmt(0.5)} {flx_fmt(0.5)} {flx_fmt(0.5)}\n')
        f.write(f'Number of geom objects:      {len(objects)}\n')
        f.write('Number of derived objects:   0\n')
        f.write('Number of cameras:           0\n')
        f.write('Number of lights:            0\n')
        f.write('Number of shapes:            0\n')
        f.write('Number of helpers:           0\n')
        f.write('Number of controllers:       0\n')
        f.write(f'Number of materials:         {len(all_materials)}\n')
        f.write(f'Number of texmaps:           {len(all_textures)}\n')
        f.write('Number of unknown nodes:     0\n')
        f.write('Number of object-free nodes: 0\n')
        f.write('\n')

        f.write(f'{sep}\n')
        f.write('MESHES\n')
        f.write('\n')

        node_id = 1
        for obj in objects:
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()

            # Triangulate
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            bm.to_mesh(mesh)
            bm.free()

            mesh.calc_loop_triangles()

            # Gather vertex data
            positions = []
            for v in mesh.vertices:
                positions.append(to_flx_coords(v.co))

            # Gather UV data
            uv_layer = mesh.uv_layers.active
            has_uvs = uv_layer is not None

            # Gather normals
            mesh.calc_normals_split()
            has_normals = True

            # Group triangles by material
            submesh_map = {}  # mat_index -> list of (v0, v1, v2)
            loop_uvs = {}     # loop_index -> (u, v)
            loop_normals = {} # loop_index -> (nx, ny, nz)

            for tri in mesh.loop_triangles:
                mat_idx = tri.material_index
                if mat_idx not in submesh_map:
                    submesh_map[mat_idx] = []
                submesh_map[mat_idx].append(tuple(tri.vertices))

                for li in tri.loops:
                    if has_uvs:
                        uv = uv_layer.data[li].uv
                        loop_uvs[li] = (uv[0], uv[1])
                    n = mesh.loops[li].normal
                    loop_normals[li] = to_flx_coords(n)

            # Build consolidated geometry:
            # render-verts = unique (position_index, uv, normal) combos
            render_verts = []  # list of (pos_idx, uv, normal)
            rv_map = {}        # (pos_idx, uv_rounded, normal_rounded) -> rv_index
            rv_geom_indices = []
            rv_uv_indices = []
            rv_uvs_pool = []
            rv_uvs_map = {}    # rounded_uv -> uv_pool_index
            rv_normals = []

            face_list = []     # per-submesh face lists using render-vert indices
            submesh_defs = []  # (mat_id, face_count)

            for mat_idx in sorted(submesh_map.keys()):
                tris = submesh_map[mat_idx]
                # Resolve material ID
                if mat_idx < len(obj.material_slots) and obj.material_slots[mat_idx].material:
                    bl_mat = obj.material_slots[mat_idx].material
                    flx_mat_id = all_materials.get(bl_mat, -1)
                else:
                    flx_mat_id = -1

                sm_faces = []
                for tri_verts in tris:
                    rv_indices = []
                    for vi in tri_verts:
                        pos = positions[vi]
                        # Find the loop for this vertex in any triangle
                        uv = (0.0, 0.0)
                        normal = (0.0, 0.0, 1.0)
                        for tri2 in mesh.loop_triangles:
                            for k, lvi in enumerate(tri2.vertices):
                                if lvi == vi:
                                    li = tri2.loops[k]
                                    if li in loop_uvs:
                                        uv = loop_uvs[li]
                                    if li in loop_normals:
                                        normal = loop_normals[li]
                                    break
                            else:
                                continue
                            break

                        # Round for dedup key
                        key = (vi,
                               round(uv[0], 5), round(uv[1], 5),
                               round(normal[0], 4), round(normal[1], 4), round(normal[2], 4))

                        if key not in rv_map:
                            rv_idx = len(render_verts)
                            rv_map[key] = rv_idx
                            render_verts.append((vi, uv, normal))
                            rv_geom_indices.append(vi)

                            uv_key = (round(uv[0], 5), round(uv[1], 5))
                            if uv_key not in rv_uvs_map:
                                rv_uvs_map[uv_key] = len(rv_uvs_pool)
                                rv_uvs_pool.append(uv)
                            rv_uv_indices.append(rv_uvs_map[uv_key])

                            rv_normals.append(normal)
                        else:
                            rv_idx = rv_map[key]

                        rv_indices.append(rv_idx)

                    sm_faces.append(tuple(rv_indices))

                face_list.append(sm_faces)
                submesh_defs.append((flx_mat_id, len(sm_faces)))

            # Write GeomObject
            f.write(f'{sep}\n')
            f.write(f'GeomObject:   {obj.name}\n')
            f.write(f'NodeID:       {node_id}\n')
            f.write('ParentNodeID: 0\n')
            f.write('LinkID:       -1\n')
            f.write('IsInGroup:    false\n')
            f.write('\n')
            f.write(f'Position:     {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}\n')
            f.write(f'Rotation:     {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(1)}\n')
            f.write(f'Scale:        {flx_fmt(1)}  {flx_fmt(1)}  {flx_fmt(1)}\n')
            f.write('WireColor:    0\n')
            f.write('Local PRS:    true\n')
            f.write('D3D compliant:false\n')
            f.write('\n')
            f.write(f'Pivot position:  {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}\n')
            f.write(f'Pivot rotation:   {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(0)}  {flx_fmt(1)}\n')
            f.write('\n')

            total_faces = sum(d[1] for d in submesh_defs)
            f.write(f'MAX native mesh data:\n')
            f.write(f'{total_faces} faces\n')
            f.write(f'{len(positions)} vertices\n')
            f.write(f'0 mapping coordinates\n')
            f.write(f'0 vertex colors\n')
            f.write(f'0 -> flags\n')
            f.write(f'Parity is false.\n')
            f.write('\n')

            # Write raw vertices (original mesh positions)
            f.write('Vertices:\n')
            for pos in positions:
                f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])}\n')
            f.write('\n')

            # Consolidation
            f.write('CONSOLIDATION\n')
            f.write('\n')

            # Topology
            f.write('TOPOLOGY\n')
            f.write('\n')
            f.write(f'Nb faces:      {total_faces}\n')
            f.write(f'Nb submeshes:  {len(submesh_defs)}\n')
            f.write('\n')

            for s_idx, (s_mat_id, s_fcount) in enumerate(submesh_defs):
                f.write(f'Submesh #{s_idx}\n')
                f.write(f'Material ID:   {s_mat_id}\n')
                f.write(f'SmGrps:        1\n')
                f.write(f'NbFaces:       {s_fcount}\n')
                f.write(f'NbVerts:       0\n')
                f.write(f'NbSubstrips:   0\n')
                f.write('\n')

            for s_idx, sm_faces in enumerate(face_list):
                f.write(f'Submesh #{s_idx} ({len(sm_faces)} faces)\n')
                for face in sm_faces:
                    f.write(f'{face[0]} {face[1]} {face[2]}\n')
                f.write('\n')

            f.write('Face normals:\n')
            f.write('(not available)\n')
            f.write('\n')

            # Geometry
            f.write('GEOMETRY\n')
            f.write('\n')
            f.write(f'Nb GeomPts:    {len(positions)}\n')
            f.write(f'Nb Verts:      {len(render_verts)}\n')
            f.write(f'Nb TVerts:     {len(rv_uvs_pool)}\n')
            f.write('\n')

            # Indexed geometry
            f.write('Indexed geometry:\n')
            line_items = []
            for gi in rv_geom_indices:
                line_items.append(str(gi))
                if len(line_items) >= 64:
                    f.write(' '.join(line_items) + ' \n')
                    line_items = []
            if line_items:
                f.write(' '.join(line_items) + ' \n')
            f.write('\n')

            # Vertices
            f.write(f'Vertices: ({len(positions)})\n')
            for pos in positions:
                f.write(f'{flx_fmt(pos[0])} {flx_fmt(pos[1])} {flx_fmt(pos[2])} \n')
            f.write('\n')

            # Indexed UVWs
            f.write('Indexed UVWs:\n')
            line_items = []
            for ui in rv_uv_indices:
                line_items.append(str(ui))
                if len(line_items) >= 64:
                    f.write(' '.join(line_items) + ' \n')
                    line_items = []
            if line_items:
                f.write(' '.join(line_items) + ' \n')
            f.write('\n')

            # UVW mappings
            f.write(f'UVW mappings: ({len(rv_uvs_pool)})\n')
            for uv in rv_uvs_pool:
                f.write(f'{flx_fmt(uv[0])} {flx_fmt(uv[1])} \n')
            f.write('\n')

            # Vertex normals
            f.write(f'Vertex normals: ({len(rv_normals)})\n')
            for n in rv_normals:
                f.write(f'{flx_fmt(n[0])} {flx_fmt(n[1])} {flx_fmt(n[2])} \n')
            f.write('\n')

            # Local materials
            f.write('MATERIALS\n')
            f.write('\n')
            local_mats = set(d[0] for d in submesh_defs)
            f.write(f'Nb materials:  {len(local_mats)}\n')
            f.write('\n')
            for lm_idx, lm_id in enumerate(sorted(local_mats)):
                f.write(f'Material #{lm_idx}:\n')
                f.write(f'    Material ID: {lm_id}\n')
                f.write('\n')

            eval_obj.to_mesh_clear()
            node_id += 1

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
            f.write(f'{sep}\n')
            f.write(f'Material: {bl_mat.name}\n')
            f.write(f'MaterialID:              {mat_id}\n')

            # Find texture IDs from material nodes
            diffuse_tex_id = -1
            if bl_mat.use_nodes:
                bsdf = None
                for node in bl_mat.node_tree.nodes:
                    if node.type == 'BSDF_PRINCIPLED':
                        bsdf = node
                        break

                if bsdf:
                    # Check Base Color input for image texture
                    bc_input = bsdf.inputs.get('Base Color')
                    if bc_input and bc_input.links:
                        from_node = bc_input.links[0].from_node
                        if from_node.type == 'TEX_IMAGE' and from_node.image:
                            img_path = from_node.image.filepath_from_user()
                            if img_path in all_textures:
                                diffuse_tex_id = all_textures[img_path]

            f.write(f'Ambient map ID:          -1\n')
            f.write(f'Diffuse map ID:          {diffuse_tex_id}\n')
            f.write(f'Specular map ID:         -1\n')
            f.write(f'Shininess map ID:        -1\n')
            f.write(f'Shining Strength map ID: -1\n')
            f.write(f'SelfIllum map ID:        -1\n')
            f.write(f'Opacity map ID:          -1\n')
            f.write(f'Filter map ID:           -1\n')
            f.write(f'Bump map ID:             -1\n')
            f.write(f'Reflexion map ID:        -1\n')
            f.write(f'Refraction map ID:       -1\n')
            f.write(f'Displacement map ID:     -1\n')

            # Coefficients
            for coeff_name in ['Ambient', 'Diffuse', 'Specular', 'Shininess',
                               'Shining Strength', 'Self Illum', 'Opacity',
                               'Filter', 'Bump', 'Reflexion', 'Refraction', 'Displacement']:
                f.write(f'{coeff_name} Coeff:           {flx_fmt(1)}\n')

            # Extract colors from Principled BSDF
            dc = (0.588, 0.588, 0.588)
            sc = (0.9, 0.9, 0.9)
            shininess = 0.1
            opacity = 1.0
            two_sided = False

            if bl_mat.use_nodes and bsdf:
                bc = bsdf.inputs.get('Base Color')
                if bc:
                    dc = tuple(bc.default_value[:3])
                rough = bsdf.inputs.get('Roughness')
                if rough:
                    shininess = max(0.0, 1.0 - rough.default_value)
                alpha = bsdf.inputs.get('Alpha')
                if alpha:
                    opacity = alpha.default_value

            two_sided = not bl_mat.use_backface_culling if hasattr(bl_mat, 'use_backface_culling') else False

            f.write(f'Ambient Color:           {flx_fmt(dc[0])} {flx_fmt(dc[1])} {flx_fmt(dc[2])}\n')
            f.write(f'Diffuse Color:           {flx_fmt(dc[0])} {flx_fmt(dc[1])} {flx_fmt(dc[2])}\n')
            f.write(f'Specular Color:          {flx_fmt(sc[0])} {flx_fmt(sc[1])} {flx_fmt(sc[2])}\n')
            f.write(f'Filter Color:            {flx_fmt(0.5)} {flx_fmt(0.5)} {flx_fmt(0.5)}\n')
            f.write(f'Shading:                 3\n')
            f.write(f'Soften:                  false\n')
            f.write(f'FaceMap:                 false\n')
            f.write(f'TwoSided:                {"true" if two_sided else "false"}\n')
            f.write(f'Wire:                    false\n')
            f.write(f'WireUnits:               false\n')
            f.write(f'FalloffOut:              false\n')
            f.write(f'Transparency type:       2\n')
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

        # Empty controllers section
        f.write(f'{sep}\n')
        f.write('CONTROLLERS\n')
        f.write('\n')

    return {'FINISHED'}
