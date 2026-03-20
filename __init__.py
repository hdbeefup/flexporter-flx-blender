bl_info = {
    "name": "Flexporter FLX format",
    "author": "",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "File > Import/Export",
    "description": "Import/Export Flexporter .flx 3D files",
    "category": "Import-Export",
}

import bpy
from bpy.props import StringProperty, BoolProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper


class IMPORT_OT_flx(bpy.types.Operator, ImportHelper):
    """Import a Flexporter .flx file"""
    bl_idname = "import_scene.flx"
    bl_label = "Import FLX"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".flx"
    filter_glob: StringProperty(default="*.flx", options={'HIDDEN'})

    apply_transform: BoolProperty(
        name="Apply Transform",
        description="Apply PRS transform to vertices (world space)",
        default=True,
    )
    search_textures: BoolProperty(
        name="Search Textures",
        description="Search for texture files relative to the .flx file",
        default=True,
    )

    def execute(self, context):
        from . import import_flx
        return import_flx.load(context, self.filepath, self.apply_transform, self.search_textures)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "apply_transform")
        layout.prop(self, "search_textures")


class EXPORT_OT_flx(bpy.types.Operator, ExportHelper):
    """Export to Flexporter .flx file"""
    bl_idname = "export_scene.flx"
    bl_label = "Export FLX"
    bl_options = {'REGISTER'}

    filename_ext = ".flx"
    filter_glob: StringProperty(default="*.flx", options={'HIDDEN'})

    selected_only: BoolProperty(
        name="Selected Only",
        description="Export only selected objects",
        default=False,
    )

    def execute(self, context):
        from . import export_flx
        return export_flx.save(context, self.filepath, self.selected_only)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "selected_only")


def menu_func_import(self, context):
    self.layout.operator(IMPORT_OT_flx.bl_idname, text="Flexporter FLX (.flx)")


def menu_func_export(self, context):
    self.layout.operator(EXPORT_OT_flx.bl_idname, text="Flexporter FLX (.flx)")


classes = (IMPORT_OT_flx, EXPORT_OT_flx)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
