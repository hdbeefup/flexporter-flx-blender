bl_info = {
    "name": "Flexporter FLX format",
    "author": "",
    "version": (1, 2, 0),
    "blender": (4, 2, 0),
    "location": "File > Import/Export",
    "description": "Import/Export Flexporter .flx 3D files",
    "category": "Import-Export",
}

import traceback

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

    search_textures: BoolProperty(
        name="Search Textures",
        description="Search for texture files relative to the .flx file",
        default=True,
    )
    import_bone_meshes: BoolProperty(
        name="Import Bone Meshes",
        description="Also import skeleton bone geometry as mesh objects "
                    "(otherwise bones become armature bones only)",
        default=False,
    )

    def execute(self, context):
        from . import import_flx
        try:
            return import_flx.load(
                context, self.filepath,
                search_textures=self.search_textures,
                import_bone_meshes=self.import_bone_meshes,
                operator=self,
            )
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, f"FLX import failed: {exc}")
            return {'CANCELLED'}

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "search_textures")
        layout.prop(self, "import_bone_meshes")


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
        try:
            return export_flx.save(context, self.filepath, self.selected_only,
                                   operator=self)
        except Exception as exc:
            traceback.print_exc()
            self.report({'ERROR'}, f"FLX export failed: {exc}")
            return {'CANCELLED'}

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
