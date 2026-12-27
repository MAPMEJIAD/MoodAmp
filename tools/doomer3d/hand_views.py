"""Blender background close-ups of the animated hand, no edits to the saved scene."""
from pathlib import Path
from math import radians
import bpy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from config import BPM
from mathutils import Vector, Quaternion

if not bpy.app.background:
    raise RuntimeError("Run as a Blender background job")

out = Path(__file__).resolve().parents[2] / "assets/doomer/deliverables"
folder = out / "left_hand"
folder.mkdir(exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(out/"doomer_guitar_animated.blend"))
scene = bpy.context.scene
scene.cycles.samples = 7
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 3
scene.render.resolution_x = 900
scene.render.resolution_y = 900
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.view_settings.exposure = -.67
camera = scene.camera
camera.data.type = 'ORTHO'
camera.data.clip_start = .005
camera.data.dof.use_dof = False
bpy.data.objects['Seamless floor'].hide_render = True
# Soft local fill follows the inspection camera. It is not saved in the project.
lamp = bpy.data.lights.new("Grip fill","AREA")
lamp.energy = 4.5
lamp.size = .73
softbox = bpy.data.objects.new("Grip fill",lamp)
scene.collection.objects.link(softbox)
rig = bpy.data.objects["Doomer"]
bones = rig.pose.bones
head = bones["LeftHand"]
middle = bones["LeftHandMiddle1"]
elbow = bones["LeftForeArm"]
def take(name,bar,pitch,yaw,width,near=.34):
    if '--thumb-only' in sys.argv and name != '05_thumb':
        return
    # The rear inspection camera looks through the bench backrest.
    bpy.data.objects['Weathered bench'].visible_camera = name != '05_thumb'
    scene.frame_set(1+round((bar+.42)*scene.render.fps*240/BPM))
    target = head.head.lerp(middle.head,near) + (elbow.head-head.head)*.16
    q = (Quaternion((1.,0.,0.),radians(pitch)) @ Quaternion((0.,0.,1.),radians(yaw))).inverted()
    camera.rotation_mode = softbox.rotation_mode = 'QUATERNION'
    camera.rotation_quaternion = softbox.rotation_quaternion = q
    camera.location = target+q@Vector((0.,0.,.71))
    softbox.location = target+q@Vector((-.20,.23,.55))
    camera.data.ortho_scale = width
    scene.render.filepath = str(folder/(name+'.png'))
    bpy.ops.render.render(write_still=True)

take("01_front",0,-87,-5,.365)
take("02_side",0,-87,-90,.379)
take("03_top",0,0,0,.346)
take("04_back_of_hand",0,-127,-27,.326,.51)
take("05_thumb",0,-104,-153,.334,.36)
for fret,bar in enumerate([0,2,1,3,4], start=1):
    take(f"fret_{fret}",bar,-80,8,.35)
