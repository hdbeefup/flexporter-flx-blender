"""
FLX (Flexporter) file parser — pure Python, no Blender dependencies.
Flexporter format by Pierre Terdiman, Copyright (c) 2000
"""

import os
import re
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# Utility: parse European-style floats (comma decimal)
# ─────────────────────────────────────────────
def flx_float(s):
    return float(s.replace(',', '.'))


def flx_floats(line):
    return [flx_float(t) for t in line.split() if t not in ('', '\r', '\n')]


# ─────────────────────────────────────────────
# Quaternion / transform math
# ─────────────────────────────────────────────
def quat_to_matrix3(qx, qy, qz, qw):
    """Return 3x3 rotation matrix from quaternion.
    Conjugates the quaternion to convert from Max's row-vector convention
    to column-vector convention (M * v)."""
    x, y, z, w = -qx, -qy, -qz, qw
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def mat3_mul_vec3(m, v):
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def transform_vertex(pos, rot_mat, scale, pivot_pos, node_pos):
    """Apply Flexporter PRS (Pivot + Scale + Rotation + Translation)."""
    v = [pos[i] - pivot_pos[i] for i in range(3)]
    v = [v[i] * scale[i] for i in range(3)]
    v = mat3_mul_vec3(rot_mat, v)
    v = [v[i] + node_pos[i] for i in range(3)]
    return v


def transform_normal(n, rot_mat):
    """Rotate a normal (no scale/translate)."""
    return mat3_mul_vec3(rot_mat, n)


def zup_to_yup(v):
    """Convert 3ds Max Z-up coordinate to Blender/OBJ Y-up: (x, z, -y)."""
    return (v[0], v[2], -v[1])


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────
@dataclass
class Submesh:
    material_id: int = 0
    faces: list = field(default_factory=list)


@dataclass
class ConsolidatedGeometry:
    geom_indices: list = field(default_factory=list)
    positions: list = field(default_factory=list)
    uv_indices: list = field(default_factory=list)
    uvs: list = field(default_factory=list)
    normals: list = field(default_factory=list)
    vertex_colors: list = field(default_factory=list)
    vertex_alpha: list = field(default_factory=list)


@dataclass
class NodeTransform:
    position: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0, 1.0)
    scale: tuple = (1.0, 1.0, 1.0)
    pivot_position: tuple = (0.0, 0.0, 0.0)


@dataclass
class GeomObject:
    name: str = "mesh"
    node_id: int = 0
    parent_node_id: int = 0
    transform: NodeTransform = field(default_factory=NodeTransform)
    submeshes: list = field(default_factory=list)
    geometry: ConsolidatedGeometry = field(default_factory=ConsolidatedGeometry)


@dataclass
class Texture:
    texture_id: int = 0
    path: str = ""
    filename: str = ""


@dataclass
class Material:
    material_id: int = 0
    name: str = ""
    ambient_color: tuple = (0.5, 0.5, 0.5)
    diffuse_color: tuple = (0.8, 0.8, 0.8)
    specular_color: tuple = (0.9, 0.9, 0.9)
    shininess: float = 0.1
    opacity: float = 1.0
    self_illum: float = 0.0
    diffuse_map_id: int = -1
    opacity_map_id: int = -1
    bump_map_id: int = -1
    two_sided: bool = False


@dataclass
class HelperNode:
    name: str = ""
    node_id: int = 0
    parent_node_id: int = 0
    transform: NodeTransform = field(default_factory=NodeTransform)


@dataclass
class CameraNode:
    name: str = ""
    node_id: int = 0
    parent_node_id: int = 0
    transform: NodeTransform = field(default_factory=NodeTransform)
    fov: float = 45.0
    near_clip: float = 1.0
    far_clip: float = 1000.0
    ortho: bool = False


@dataclass
class LightNode:
    name: str = ""
    node_id: int = 0
    parent_node_id: int = 0
    transform: NodeTransform = field(default_factory=NodeTransform)
    light_type: str = "omni"  # omni, tspot, dir, fspot, tdir
    color: tuple = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    hotspot: float = 43.0
    falloff: float = 45.0
    cast_shadows: bool = False


@dataclass
class AnimSample:
    position: tuple = (0.0, 0.0, 0.0)
    rotation: tuple = (0.0, 0.0, 0.0, 1.0)
    scale: tuple = (1.0, 1.0, 1.0)


@dataclass
class Controller:
    owner_id: int = 0
    sampling_rate: int = 1
    samples: list = field(default_factory=list)


@dataclass
class FLXScene:
    objects: list = field(default_factory=list)
    helpers: list = field(default_factory=list)
    cameras: list = field(default_factory=list)
    lights: list = field(default_factory=list)
    textures: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    controllers: list = field(default_factory=list)
    first_frame: int = 0
    last_frame: int = 0
    frame_rate: int = 30


# ─────────────────────────────────────────────
# Line stream
# ─────────────────────────────────────────────
class LineStream:
    def __init__(self, lines):
        self.lines = lines
        self.pos = 0

    def at_end(self):
        return self.pos >= len(self.lines)

    def peek(self):
        if self.pos < len(self.lines):
            return self.lines[self.pos]
        return None

    def advance(self):
        if self.pos < len(self.lines):
            line = self.lines[self.pos]
            self.pos += 1
            return line
        return None

    def skip_blank(self):
        while not self.at_end() and self.lines[self.pos].strip() == '':
            self.pos += 1

    def is_separator(self, line=None):
        if line is None:
            line = self.peek()
        return line is not None and line.strip().startswith('////')

    def skip_separator(self):
        while not self.at_end() and self.is_separator():
            self.pos += 1

    def read_int_block(self):
        result = []
        while not self.at_end():
            line = self.lines[self.pos].strip()
            if line == '' or self.is_separator(line):
                break
            try:
                nums = [int(x) for x in line.split()]
                result.extend(nums)
                self.pos += 1
            except ValueError:
                break
        return result

    def read_float_tuples(self, count, width):
        result = []
        while not self.at_end() and len(result) < count:
            line = self.lines[self.pos].strip()
            if line == '' or self.is_separator(line):
                break
            try:
                nums = flx_floats(line)
                if len(nums) >= width:
                    result.append(tuple(nums[:width]))
                    self.pos += 1
                else:
                    break
            except ValueError:
                break
        return result


# ─────────────────────────────────────────────
# Section parsers
# ─────────────────────────────────────────────
def parse_topology(stream):
    stream.skip_blank()
    nb_submeshes = 0
    while not stream.at_end():
        line = stream.peek().strip()
        if line.startswith('Nb faces:'):
            stream.pos += 1
        elif line.startswith('Nb submeshes:'):
            nb_submeshes = int(line.split(':')[1].strip())
            stream.pos += 1
            break
        elif line == '' or stream.is_separator(line):
            stream.pos += 1
        else:
            stream.pos += 1
    stream.skip_blank()

    submeshes = []
    for _ in range(nb_submeshes):
        sm = Submesh()
        while not stream.at_end():
            line = stream.peek().strip()
            if re.match(r'^Submesh\s+#(\d+)$', line):
                stream.pos += 1
                break
            stream.pos += 1
        while not stream.at_end():
            line = stream.peek().strip()
            if line == '' or line.startswith('Submesh'):
                break
            if line.startswith('Material ID:'):
                sm.material_id = int(line.split(':')[1].strip())
            stream.pos += 1
        stream.skip_blank()
        submeshes.append(sm)

    for s_idx in range(nb_submeshes):
        while not stream.at_end():
            line = stream.peek().strip()
            m = re.match(r'^Submesh\s+#(\d+)\s+\((\d+)\s+faces?\)', line)
            if m:
                face_count = int(m.group(2))
                stream.pos += 1
                for _ in range(face_count):
                    if stream.at_end():
                        break
                    fl = stream.lines[stream.pos].strip()
                    try:
                        parts = fl.split()
                        submeshes[s_idx].faces.append(
                            (int(parts[0]), int(parts[1]), int(parts[2]))
                        )
                    except (ValueError, IndexError):
                        pass
                    stream.pos += 1
                break
            stream.pos += 1

    while not stream.at_end():
        if stream.peek().strip() == 'GEOMETRY':
            break
        stream.pos += 1

    return submeshes


def parse_geometry(stream):
    geom = ConsolidatedGeometry()
    stream.skip_blank()

    nb_geom_pts = 0
    nb_verts = 0
    nb_tverts = 0

    while not stream.at_end():
        line = stream.peek().strip()
        if line.startswith('Nb GeomPts:'):
            nb_geom_pts = int(line.split(':')[1].strip())
            stream.pos += 1
        elif line.startswith('Nb Verts:'):
            nb_verts = int(line.split(':')[1].strip())
            stream.pos += 1
        elif line.startswith('Nb TVerts:'):
            nb_tverts = int(line.split(':')[1].strip())
            stream.pos += 1
            break
        else:
            stream.pos += 1
    stream.skip_blank()

    line = stream.peek()
    if line and line.strip().startswith('Indexed geometry:'):
        stream.pos += 1
        geom.geom_indices = stream.read_int_block()
    stream.skip_blank()

    line = stream.peek()
    if line and line.strip().startswith('Vertices:'):
        stream.pos += 1
        geom.positions = stream.read_float_tuples(nb_geom_pts, 3)
    stream.skip_blank()

    line = stream.peek()
    if line and line.strip().startswith('Indexed UVWs:'):
        stream.pos += 1
        geom.uv_indices = stream.read_int_block()
    stream.skip_blank()

    line = stream.peek()
    if line and line.strip().startswith('UVW mappings:'):
        stream.pos += 1
        geom.uvs = stream.read_float_tuples(nb_tverts, 2)
    stream.skip_blank()

    line = stream.peek()
    if line and line.strip().startswith('Vertex normals:'):
        stream.pos += 1
        geom.normals = stream.read_float_tuples(nb_verts, 3)
    stream.skip_blank()

    # Vertex colors (optional)
    line = stream.peek()
    if line and line.strip().startswith('Vertex colors:'):
        m = re.search(r'\((\d+)\)', line.strip())
        count = int(m.group(1)) if m else nb_verts
        stream.pos += 1
        geom.vertex_colors = stream.read_float_tuples(count, 3)
    stream.skip_blank()

    # Vertex alpha (optional)
    line = stream.peek()
    if line and line.strip().startswith('Vertex alpha:'):
        m = re.search(r'\((\d+)\)', line.strip())
        count = int(m.group(1)) if m else nb_verts
        stream.pos += 1
        alphas = []
        while not stream.at_end() and len(alphas) < count:
            al = stream.lines[stream.pos].strip()
            if al == '' or stream.is_separator(al):
                break
            try:
                alphas.append(flx_float(al))
                stream.pos += 1
            except ValueError:
                break
        geom.vertex_alpha = alphas
    stream.skip_blank()

    while not stream.at_end():
        line = stream.peek().strip()
        if line == 'MATERIALS' or stream.is_separator(line) or line.startswith('GeomObject:'):
            break
        stream.pos += 1

    return geom


def parse_geom_object(stream):
    obj = GeomObject()
    xform = NodeTransform()

    line = stream.advance().strip()
    obj.name = line.split(':', 1)[1].strip()

    while not stream.at_end():
        line = stream.peek().strip()
        if line.startswith('NodeID:'):
            obj.node_id = int(line.split(':')[1].strip())
        elif line.startswith('ParentNodeID:'):
            obj.parent_node_id = int(line.split(':')[1].strip())
        elif line.startswith('Position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.position = tuple(vals[:3])
        elif line.startswith('Rotation:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 4:
                xform.rotation = tuple(vals[:4])
        elif line.startswith('Scale:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.scale = tuple(vals[:3])
        elif line.startswith('Pivot position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.pivot_position = tuple(vals[:3])
        elif line == 'CONSOLIDATION':
            stream.pos += 1
            break
        stream.pos += 1

    obj.transform = xform

    stream.skip_blank()
    line = stream.peek()
    if line and line.strip() == 'TOPOLOGY':
        stream.pos += 1
        obj.submeshes = parse_topology(stream)

    stream.skip_blank()
    line = stream.peek()
    if line and line.strip() == 'GEOMETRY':
        stream.pos += 1
        obj.geometry = parse_geometry(stream)

    while not stream.at_end():
        line = stream.peek().strip()
        if stream.is_separator(line) or line.startswith('GeomObject:'):
            break
        if line == 'TEXTURES' or line == 'CONTROLLERS':
            break
        stream.pos += 1

    return obj


def parse_global_textures(stream):
    textures = {}
    while not stream.at_end():
        line = stream.peek().strip()
        if line == '' or stream.is_separator(line):
            stream.pos += 1
            continue
        if line == 'MATERIALS' or line == 'CONTROLLERS':
            break
        if line.startswith('Texture:'):
            tex_path = line.split(':', 1)[1].strip()
            tex_filename = os.path.basename(tex_path)
            stream.pos += 1
            stream.skip_blank()

            tex_id = None
            while not stream.at_end():
                tl = stream.peek().strip()
                if tl == '' or stream.is_separator(tl) or tl.startswith('Texture:'):
                    break
                if tl.startswith('TextureID:'):
                    tex_id = int(tl.split(':')[1].strip())
                stream.pos += 1

            if tex_id is not None:
                textures[tex_id] = Texture(
                    texture_id=tex_id, path=tex_path, filename=tex_filename
                )
        else:
            stream.pos += 1
    return textures


def parse_global_materials(stream):
    materials = {}
    stream.skip_blank()
    stream.skip_separator()
    stream.skip_blank()

    while not stream.at_end():
        line = stream.peek().strip()
        if line in ('CONTROLLERS', 'MOTIONS'):
            break
        if stream.is_separator(line):
            saved = stream.pos
            stream.pos += 1
            stream.skip_blank()
            nxt = stream.peek()
            if nxt and nxt.strip() in ('CONTROLLERS', 'MOTIONS'):
                stream.pos = saved
                break
            stream.pos = saved
            stream.pos += 1
            continue

        if line.startswith('Material:'):
            mat = Material()
            mat.name = line.split(':', 1)[1].strip()
            stream.pos += 1

            while not stream.at_end():
                ml = stream.peek().strip()
                if stream.is_separator(ml) or ml.startswith('Material:'):
                    break
                if ml == '':
                    stream.pos += 1
                    continue
                if ml.startswith('MaterialID:'):
                    mat.material_id = int(ml.split(':')[1].strip())
                elif ml.startswith('Diffuse map ID:'):
                    mat.diffuse_map_id = int(ml.split(':')[1].strip())
                elif ml.startswith('Opacity map ID:'):
                    mat.opacity_map_id = int(ml.split(':')[1].strip())
                elif ml.startswith('Bump map ID:'):
                    mat.bump_map_id = int(ml.split(':')[1].strip())
                elif ml.startswith('Ambient Color:'):
                    vals = flx_floats(ml.split(':', 1)[1])
                    if len(vals) >= 3:
                        mat.ambient_color = tuple(vals[:3])
                elif ml.startswith('Diffuse Color:'):
                    vals = flx_floats(ml.split(':', 1)[1])
                    if len(vals) >= 3:
                        mat.diffuse_color = tuple(vals[:3])
                elif ml.startswith('Specular Color:'):
                    vals = flx_floats(ml.split(':', 1)[1])
                    if len(vals) >= 3:
                        mat.specular_color = tuple(vals[:3])
                elif ml.startswith('Shininess:'):
                    mat.shininess = flx_float(ml.split(':')[1].strip())
                elif ml.startswith('Opacity:'):
                    mat.opacity = flx_float(ml.split(':')[1].strip())
                elif ml.startswith('SelfIllum:'):
                    mat.self_illum = flx_float(ml.split(':')[1].strip())
                elif ml.startswith('TwoSided:'):
                    mat.two_sided = ml.split(':')[1].strip().lower() == 'true'
                stream.pos += 1

            materials[mat.material_id] = mat
        else:
            stream.pos += 1

    return materials


def parse_helper(stream):
    """Parse a Helper: block, extracting transform info for hierarchy."""
    helper = HelperNode()
    line = stream.advance().strip()
    helper.name = line.split(':', 1)[1].strip()

    xform = NodeTransform()
    while not stream.at_end():
        line = stream.peek().strip()
        if stream.is_separator(line) or line.startswith('Helper:') or line.startswith('GeomObject:'):
            break
        if line == 'TEXTURES' or line == 'MATERIALS' or line == 'CONTROLLERS':
            break
        if line.startswith('NodeID:'):
            helper.node_id = int(line.split(':')[1].strip())
        elif line.startswith('ParentNodeID:'):
            helper.parent_node_id = int(line.split(':')[1].strip())
        elif line.startswith('Position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.position = tuple(vals[:3])
        elif line.startswith('Rotation:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 4:
                xform.rotation = tuple(vals[:4])
        elif line.startswith('Scale:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.scale = tuple(vals[:3])
        elif line.startswith('Pivot position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.pivot_position = tuple(vals[:3])
        stream.pos += 1

    helper.transform = xform
    return helper


def parse_camera(stream):
    """Parse a Camera: block."""
    cam = CameraNode()
    line = stream.advance().strip()
    cam.name = line.split(':', 1)[1].strip()

    xform = NodeTransform()
    while not stream.at_end():
        line = stream.peek().strip()
        if stream.is_separator(line) or line.startswith('Camera:') or line.startswith('Light:'):
            break
        if line in ('LIGHTS', 'SHAPES', 'HELPERS', 'TEXTURES', 'MATERIALS', 'CONTROLLERS'):
            break
        if line.startswith('NodeID:'):
            cam.node_id = int(line.split(':')[1].strip())
        elif line.startswith('ParentNodeID:'):
            cam.parent_node_id = int(line.split(':')[1].strip())
        elif line.startswith('Position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.position = tuple(vals[:3])
        elif line.startswith('Rotation:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 4:
                xform.rotation = tuple(vals[:4])
        elif line.startswith('Scale:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.scale = tuple(vals[:3])
        elif line.startswith('FOV:'):
            cam.fov = flx_float(line.split(':')[1].strip())
        elif line.startswith('Near clip:'):
            cam.near_clip = flx_float(line.split(':')[1].strip())
        elif line.startswith('Far clip:'):
            cam.far_clip = flx_float(line.split(':')[1].strip())
        elif line.startswith('Ortho') and 'true' in line.lower():
            cam.ortho = True
        stream.pos += 1

    cam.transform = xform
    return cam


def parse_light(stream):
    """Parse a Light: block."""
    light = LightNode()
    line = stream.advance().strip()
    light.name = line.split(':', 1)[1].strip()

    xform = NodeTransform()
    while not stream.at_end():
        line = stream.peek().strip()
        if stream.is_separator(line) or line.startswith('Light:') or line.startswith('Camera:'):
            break
        if line in ('SHAPES', 'HELPERS', 'TEXTURES', 'MATERIALS', 'CONTROLLERS'):
            break
        if line.startswith('NodeID:'):
            light.node_id = int(line.split(':')[1].strip())
        elif line.startswith('ParentNodeID:'):
            light.parent_node_id = int(line.split(':')[1].strip())
        elif line.startswith('Position:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.position = tuple(vals[:3])
        elif line.startswith('Rotation:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 4:
                xform.rotation = tuple(vals[:4])
        elif line.startswith('Scale:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                xform.scale = tuple(vals[:3])
        elif line.startswith('Light type:'):
            light.light_type = line.split(':')[1].strip().lower()
        elif line.startswith('Color:'):
            vals = flx_floats(line.split(':', 1)[1])
            if len(vals) >= 3:
                light.color = tuple(vals[:3])
        elif line.startswith('Intensity:'):
            light.intensity = flx_float(line.split(':')[1].strip())
        elif line.startswith('HotSpot:') or line.startswith('Hotspot:'):
            light.hotspot = flx_float(line.split(':')[1].strip())
        elif line.startswith('Falloff:') or line.startswith('Fallsize:'):
            light.falloff = flx_float(line.split(':')[1].strip())
        elif line.startswith('Cast shadows:') or line.startswith('CastShadows:'):
            light.cast_shadows = 'true' in line.split(':')[1].strip().lower()
        stream.pos += 1

    light.transform = xform
    return light


def parse_controllers(stream):
    """Parse the CONTROLLERS section, returning list of Controller."""
    controllers = []

    while not stream.at_end():
        line = stream.peek().strip()
        if line in ('MOTIONS',):
            break

        if line.startswith('Controller:') and 'PRS' in line:
            ctrl = Controller()
            stream.pos += 1

            # Read Controller ID, Owner ID
            while not stream.at_end():
                cl = stream.peek().strip()
                if cl.startswith('Controller ID:'):
                    stream.pos += 1
                elif cl.startswith('Owner ID:'):
                    ctrl.owner_id = int(cl.split(':')[1].strip())
                    stream.pos += 1
                elif cl.startswith('Controller data:'):
                    stream.pos += 1
                    break
                elif cl == '' or stream.is_separator(cl):
                    stream.pos += 1
                else:
                    stream.pos += 1

            # Skip "PRS controller, sampling mode." line
            stream.skip_blank()
            line = stream.peek()
            if line and 'PRS controller' in line.strip():
                stream.pos += 1
            stream.skip_blank()

            # Read "N samples, sampling rate = R"
            line = stream.peek()
            if line:
                m = re.match(r'(\d+)\s+samples,\s+sampling rate\s*=\s*(\d+)', line.strip())
                if m:
                    nb_samples = int(m.group(1))
                    ctrl.sampling_rate = int(m.group(2))
                    stream.pos += 1

                    # Read all sample floats (10 per sample, packed on long lines)
                    all_floats = []
                    needed = nb_samples * 10
                    while not stream.at_end() and len(all_floats) < needed:
                        sl = stream.peek().strip()
                        if sl == '' or stream.is_separator(sl) or sl.startswith('Controller:'):
                            break
                        try:
                            all_floats.extend(flx_floats(sl))
                            stream.pos += 1
                        except ValueError:
                            break

                    # Parse into AnimSample objects
                    for i in range(0, len(all_floats) - 9, 10):
                        sample = AnimSample(
                            position=(all_floats[i], all_floats[i+1], all_floats[i+2]),
                            rotation=(all_floats[i+3], all_floats[i+4],
                                      all_floats[i+5], all_floats[i+6]),
                            scale=(all_floats[i+7], all_floats[i+8], all_floats[i+9]),
                        )
                        ctrl.samples.append(sample)

            controllers.append(ctrl)
        else:
            stream.pos += 1

    return controllers


# ─────────────────────────────────────────────
# Top-level parser
# ─────────────────────────────────────────────
def parse_flx(filepath):
    """Parse an FLX file and return an FLXScene."""
    with open(filepath, 'r', encoding='latin-1') as f:
        lines = [l.rstrip('\r\n') for l in f.readlines()]

    stream = LineStream(lines)
    scene = FLXScene()

    while not stream.at_end():
        line = stream.peek().strip()

        # Parse frame info from header
        if line.startswith('First frame:'):
            scene.first_frame = int(line.split(':')[1].strip())
        elif line.startswith('Last frame:'):
            scene.last_frame = int(line.split(':')[1].strip())
        elif line.startswith('Frame rate:'):
            scene.frame_rate = int(line.split(':')[1].strip())

        if line.startswith('GeomObject:'):
            scene.objects.append(parse_geom_object(stream))
        elif line.startswith('Helper:'):
            scene.helpers.append(parse_helper(stream))
        elif line.startswith('Camera:'):
            scene.cameras.append(parse_camera(stream))
        elif line.startswith('Light:'):
            scene.lights.append(parse_light(stream))
        elif line == 'TEXTURES':
            stream.pos += 1
            scene.textures = parse_global_textures(stream)
        elif line == 'MATERIALS' and not scene.materials:
            is_global = False
            for back in range(stream.pos - 1, max(stream.pos - 5, -1), -1):
                bl = stream.lines[back].strip()
                if bl == '':
                    continue
                if stream.is_separator(bl):
                    is_global = True
                break
            if is_global:
                stream.pos += 1
                scene.materials = parse_global_materials(stream)
            else:
                stream.pos += 1
        elif line == 'CONTROLLERS':
            stream.pos += 1
            stream.skip_blank()
            stream.skip_separator()
            scene.controllers = parse_controllers(stream)
        else:
            stream.pos += 1

    return scene
