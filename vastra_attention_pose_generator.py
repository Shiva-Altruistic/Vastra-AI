import bpy
import math
from mathutils import Vector, Matrix

# ==========================================
# VASTRA AI - V5 ATTENTION POSE GENERATOR
# ==========================================

BASE = r"C:\Users\karet\sam3d-project\vastra-evaluation\mica-output\MICA_INTEGRATION_V1\RIGGED_GLB_V1"

INPUT = BASE + r"\vastra_rigged_v5.glb"
OUTPUT = BASE + r"\vastra_attention_pose.glb"
BLEND_OUTPUT = BASE + r"\vastra_attention_pose.blend"

ARMATURE_NAME = "Vastra_MHR_Skin_V1"
BODY_NAME = "MHR_BODY_WITH_MICA_HEAD_STITCHED"

# ==========================================
# 1. RESET AND IMPORT
# ==========================================

# Clear existing scene objects WITHOUT resetting Blender context
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

# Preserve the existing Blender window and 3D View context
window = bpy.context.window
if window is None:
    raise RuntimeError("Blender window context unavailable")

view_area = next(
    (a for a in window.screen.areas if a.type == "VIEW_3D"),
    None
)

if view_area is None:
    raise RuntimeError("No VIEW_3D area available for GLB import")

view_region = next(
    (r for r in view_area.regions if r.type == "WINDOW"),
    None
)

if view_region is None:
    raise RuntimeError("No VIEW_3D window region found")

with bpy.context.temp_override(
    window=window,
    screen=window.screen,
    area=view_area,
    region=view_region
):
    bpy.ops.import_scene.gltf(
        "EXEC_DEFAULT",
        filepath=INPUT
    )

print("GLB IMPORT SUCCESS")

arm = bpy.data.objects.get(ARMATURE_NAME)
body = bpy.data.objects.get(BODY_NAME)

if arm is None or body is None:
    raise RuntimeError("V5 armature or body mesh not found")

if not any(
    m.type == "ARMATURE" and m.object == arm
    for m in body.modifiers
):
    raise RuntimeError("Body is not connected to V5 armature")

if len(arm.data.bones) != 127:
    raise RuntimeError("Unexpected MHR skeleton")

print("V5 IMPORT SUCCESS")
print("Bones:", len(arm.data.bones))
print("Body vertices:", len(body.data.vertices))

# ==========================================
# 2. ARMATURE PREPARATION
# ==========================================

bpy.context.view_layer.objects.active = arm
arm.select_set(True)

arm.data.pose_position = "POSE"

for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"

bpy.context.view_layer.update()

# ==========================================
# 3. POSE ROTATION FUNCTION
# ==========================================

def aim_bone(bone_name, target_world, label):

    pb = arm.pose.bones.get(bone_name)

    if pb is None:
        print("MISSING BONE:", bone_name)
        return

    bpy.context.view_layer.update()

    world_to_arm = arm.matrix_world.to_3x3().inverted()

    target = (
        world_to_arm @ Vector(target_world)
    ).normalized()

    current = (
        pb.matrix.to_3x3() @ Vector((0, 1, 0))
    ).normalized()

    delta = current.rotation_difference(target)

    if abs(delta.angle) < math.radians(0.05):
        return

    head = pb.head.copy()

    rotation = delta.to_matrix().to_4x4()

    transform = (
        Matrix.Translation(head)
        @ rotation
        @ Matrix.Translation(-head)
    )

    pb.matrix = transform @ pb.matrix

    bpy.context.view_layer.update()

    print(
        label,
        bone_name,
        "rotation:",
        round(math.degrees(delta.angle), 2)
    )

# ==========================================
# 4. ATTENTION POSE
# ==========================================
#
# Current V5 coordinate convention:
# X = left/right
# Y = vertical
# Z = depth
#
# Arms move downward with slight clearance.
# Legs are brought toward a neutral standing stance.
#
# These are initial pose targets, not final
# anatomically validated joint angles.

aim_bone("l_uparm", (0.20, -0.98, 0), "LEFT ARM")
aim_bone("r_uparm", (-0.20, -0.98, 0), "RIGHT ARM")

aim_bone("l_lowarm", (0.07, -0.997, 0), "LEFT FOREARM")
aim_bone("r_lowarm", (-0.07, -0.997, 0), "RIGHT FOREARM")

aim_bone("l_upleg", (-0.025, -1.0, 0), "LEFT LEG")
aim_bone("r_upleg", (0.025, -1.0, 0), "RIGHT LEG")

aim_bone("l_lowleg", (-0.01, -1.0, 0), "LEFT SHIN")
aim_bone("r_lowleg", (0.01, -1.0, 0), "RIGHT SHIN")

bpy.context.view_layer.update()

# ==========================================
# 5. ATTACH MICA COMPONENTS TO HEAD
# ==========================================

head_bone = "c_head"

for name in (
    "MICA_PRESERVED_COMPONENT_0",
    "MICA_PRESERVED_COMPONENT_2",
    "MICA_PRESERVED_COMPONENT_3",
):

    obj = bpy.data.objects.get(name)

    if obj is None:
        print("MICA COMPONENT NOT FOUND:", name)
        continue

    world_matrix = obj.matrix_world.copy()

    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = head_bone
    obj.matrix_world = world_matrix

    print("MICA ATTACHED:", name)

bpy.context.view_layer.update()

# ==========================================
# 6. CREATE STATIC ATTENTION POSE CLIP
# ==========================================

scene = bpy.context.scene

scene.frame_start = 1
scene.frame_end = 30
scene.render.fps = 30

for frame in (1, 30):

    scene.frame_set(frame)

    for pb in arm.pose.bones:

        pb.keyframe_insert(
            data_path="location",
            frame=frame,
            group=pb.name
        )

        pb.keyframe_insert(
            data_path="rotation_quaternion",
            frame=frame,
            group=pb.name
        )

        pb.keyframe_insert(
            data_path="scale",
            frame=frame,
            group=pb.name
        )

if arm.animation_data and arm.animation_data.action:
    arm.animation_data.action.name = "Vastra_Attention_Pose"

scene.frame_set(1)

# ==========================================
# 7. SAVE BLENDER CHECKPOINT
# ==========================================

bpy.ops.object.select_all(action="DESELECT")

export_objects = [arm, body]

for name in (
    "MICA_PRESERVED_COMPONENT_0",
    "MICA_PRESERVED_COMPONENT_2",
    "MICA_PRESERVED_COMPONENT_3",
):

    obj = bpy.data.objects.get(name)

    if obj:
        export_objects.append(obj)

for obj in export_objects:
    obj.select_set(True)

bpy.context.view_layer.objects.active = arm

bpy.ops.wm.save_as_mainfile(
    filepath=BLEND_OUTPUT
)

# ==========================================
# 8. EXPORT GLB
# ==========================================

bpy.ops.export_scene.gltf(
    filepath=OUTPUT,
    export_format="GLB",
    use_selection=True,
    export_animations=True,
    export_skins=True,
    export_apply=False,
    export_yup=True
)

print("\n================================")
print("VASTRA ATTENTION EXPORT FINISHED")
print("GLB:", OUTPUT)
print("BLEND:", BLEND_OUTPUT)
print("================================")
