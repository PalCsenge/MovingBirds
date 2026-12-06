import argparse
import json
import math
import os
import queue
import subprocess
import sys
import textwrap
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

EARTH_RADIUS_M = 6_371_000.0
PLAYBACK_TRAVEL_M = 30000.0
PLAYBACK_TRAIL_DAYS = 25.0
PLAYBACK_EDGE_SHARE = 6.0
PLAYBACK_MARKER_SHARE = 1.0 / 400.0
PLAYBACK_THIN_TRAIL = 0.0006
PLAYBACK_THICK_TRAIL = 0.0016
FLIGHT_SMOOTH_S = 6
CAMERA_MODES = ("chase", "side", "orbit", "top")
CAMERA_ORBIT_DEG_S = 3.0
CAMERA_OFFSETS = {"chase": (-25.0, 0.0, 6.0), "side": (0.0, 30.0, 3.0)}
CAMERA_ORBIT_M = (40.0, 10.0)
CAMERA_TOP_M = 150.0
HAZE_DISTANCE_M = 40000.0
HAZE_COLOR = (0.66, 0.75, 0.86)
FAR_GROUND_SCALE = 9.0
FAR_GROUND_VERTICES = 300
FAR_GROUND_DROP_M = 15.0
LANDSCAPE_TOP_M = 4500.0
MARKER_STEP_S = 10
JOURNEY_FPS = 24
JOURNEY_SPEED = 10.0
JOURNEY_CAMERA = (-70.0, 0.0, 20.0)
BIRD_CAMERA = (-24.0, 0.0, 3.0)
CAMERA_SPREAD_M = 40.0
CAMERA_ZOOM_MAX = 4.0
JOURNEY_TARGET_S = 8
JOURNEY_FORWARD_S = 20
JOURNEY_MOVING_MS = 1.0
CAMERA_CLEARANCE_M = 15.0
BIRD_CLEARANCE_M = 2.0
WAITING_SPREAD_M = 25.0
MARKER_RADIUS_M = 60.0
MARKER_BEAM_M = 400.0
PATH_STEP_S = 5
PATH_WIDTH_M = 4.0
PATH_LIFT_M = 3.0
PATH_RESAMPLE_M = 40.0
BEACON_M = 40.0
START_VIEW_M = 2500.0
TICK_S = 1.0 / 30.0
CLOCK_SEND_S = 0.25
HEADLESS_TIMEOUT_S = 300.0


def log(message):
    print(f"[MovingBirds] {message}", flush=True)

def parse_args(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(prog="scene.py", description="Moving Birds Blender-jelenet")
    parser.add_argument("--cache", type=Path, required=True, help="prediction_cache.json vagy flight_cache.json")
    parser.add_argument("--terrain", type=Path, help="GeoTIFF (alapból a cache MetaData.terrain.file)")
    parser.add_argument("--frames", type=int, help="képkockák száma (alap: a kért időszak hossza)")
    parser.add_argument("--frames-per-day", type=float, default=4.0, help="jóslat lejátszásakor egy nap ennyi képkocka")
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, help="jóslat: az időszak kezdete")
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, help="jóslat: az időszak vége")
    parser.add_argument("--show-actual", action="store_true", help="jóslat: a valódi útvonal is látszik")
    parser.add_argument("--camera", choices=CAMERA_MODES, default="chase", help="repülés: a kamera helye a rajhoz képest")
    parser.add_argument("--speed", type=float, help="lejátszási sebesség (1 = valós idő; repülés: 1, vándorlás: 10)")
    parser.add_argument("--start", type=float, default=0.0, help="repülés: ennyi másodpercnél kezdődik a lejátszás")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--vertical-exaggeration", type=float, default=20.0)
    parser.add_argument("--flight-altitude", type=float, default=1000.0, help="repülési magasság a talaj felett (m)")
    parser.add_argument("--bird-size", type=float, help="madár mérete jelenet-egységben (alap: automatikus)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine", choices=("eevee", "workbench", "cycles"), default="eevee")
    parser.add_argument("--resolution", default="1280x720")
    parser.add_argument("--render", type=Path, help="animáció kirenderelése videóba (.mp4)")
    parser.add_argument("--still", type=Path, help="az utolsó képkocka kirenderelése képbe (.png)")
    parser.add_argument("--save", type=Path, help="a jelenet mentése .blend fájlba")
    parser.add_argument("--worker", help="vándorlás: a szimuláció parancsa JSON-listaként")
    parser.add_argument("--worker-cwd", type=Path, help="vándorlás: a szimuláció munkakönyvtára")
    parser.add_argument("--journey-goal", type=float, nargs=2, metavar=("X", "Y"), help="vándorlás: azonnali indulás ide (m)")
    parser.add_argument("--journey-seconds", type=int, default=120, help="vándorlás háttérmódban: ennyi mp-et vár meg")
    parser.add_argument("--journey-camera", dest="camera_mode", choices=("BIRD", "FLOCK"), default="BIRD",
                        help="vándorlás: a kamera egy madár vagy az egész raj mögött")
    return parser.parse_args(argv)

class SceneScale:
    def __init__(self, meta, args):
        scene = meta["scene"]
        self.origin_lat = scene["origin"]["latitude"]
        self.origin_lon = scene["origin"]["longitude"]
        self.meters_per_unit = scene["meters_per_unit"]
        (self.min_x, self.min_y), (self.max_x, self.max_y) = scene["extent"]["min"], scene["extent"]["max"]
        self.width = self.max_x - self.min_x
        self.depth = self.max_y - self.min_y
        self.size = max(self.width, self.depth)
        self.z_scale = args.vertical_exaggeration / self.meters_per_unit
        self.bird_size = args.bird_size or self.size / 300.0

    def project(self, latitude, longitude):
        x = math.radians(longitude - self.origin_lon) * EARTH_RADIUS_M * math.cos(math.radians(self.origin_lat))
        y = math.radians(latitude - self.origin_lat) * EARTH_RADIUS_M
        return x / self.meters_per_unit, y / self.meters_per_unit

    def contains(self, x, y):
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y


def is_available(sock):
    return getattr(sock, "enabled", True) and not getattr(sock, "is_unavailable", False)

def find_socket(sockets, key):
    if isinstance(key, int):
        return sockets[key]
    names = key.split("|")
    for sock in sockets:
        if sock.name in names and is_available(sock):
            return sock
    raise KeyError(f"Nincs '{key}' socket; elérhetők: {[s.name for s in sockets if is_available(s)]}")

class Builder:
    COLUMNS = 14

    def __init__(self, name, modifier=False):
        self.tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
        if modifier and hasattr(self.tree, "is_modifier"):
            self.tree.is_modifier = True
        self.count = 0
        self.group_in = self.add("NodeGroupInput")
        self.group_out = self.add("NodeGroupOutput")

    def input(self, name, socket_type, default=None, min_value=None, max_value=None, description=""):
        item = self.tree.interface.new_socket(name=name, in_out="INPUT", socket_type=socket_type)
        if default is not None:
            item.default_value = default
        if min_value is not None:
            item.min_value = min_value
        if max_value is not None:
            item.max_value = max_value
        item.description = description
        return find_socket(self.group_in.outputs, name)

    def output(self, name, socket_type, value):
        self.tree.interface.new_socket(name=name, in_out="OUTPUT", socket_type=socket_type)
        self.set(find_socket(self.group_out.inputs, name), value)

    def add(self, bl_idname, inputs=None, **props):
        node = self.tree.nodes.new(bl_idname)
        for key, value in props.items():
            if hasattr(node, key):
                setattr(node, key, value)
        for key, value in (inputs or {}).items():
            self.set(find_socket(node.inputs, key), value)
        node.location = ((self.count % self.COLUMNS) * 220, -(self.count // self.COLUMNS) * 260)
        self.count += 1
        return node

    def set(self, sock, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, sock)
        else:
            sock.default_value = value

    def group(self, tree, inputs):
        node = self.add("GeometryNodeGroup")
        node.node_tree = tree
        for key, value in inputs.items():
            self.set(find_socket(node.inputs, key), value)
        return node

    def math(self, operation, a, b=0.0, c=0.0, clamp=False):
        node = self.add("ShaderNodeMath", operation=operation, use_clamp=clamp)
        for index, value in enumerate((a, b, c)):
            self.set(node.inputs[index], value)
        return node.outputs[0]

    def vec(self, operation, a, b=None, scale=None):
        node = self.add("ShaderNodeVectorMath", operation=operation)
        self.set(node.inputs[0], a)
        if b is not None:
            self.set(node.inputs[1], b)
        if scale is not None:
            self.set(find_socket(node.inputs, "Scale"), scale)
        if operation in ("LENGTH", "DOT_PRODUCT", "DISTANCE"):
            return find_socket(node.outputs, "Value")
        return find_socket(node.outputs, "Vector")

    def scale(self, vector, factor):
        return self.vec("SCALE", vector, scale=factor)

    def combine(self, x=0.0, y=0.0, z=0.0):
        return self.add("ShaderNodeCombineXYZ", {"X": x, "Y": y, "Z": z}).outputs[0]

    def separate(self, vector):
        node = self.add("ShaderNodeSeparateXYZ", {0: vector})
        return node.outputs["X"], node.outputs["Y"], node.outputs["Z"]

    def flatten(self, vector):
        x, y, _ = self.separate(vector)
        return self.combine(x, y, 0.0)

    def clamp_length(self, vector, max_length):
        length = self.vec("LENGTH", vector)
        return self.scale(self.vec("NORMALIZE", vector), self.math("MINIMUM", length, max_length))

    def named(self, name, data_type):
        return self.add("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=data_type).outputs["Attribute"]

    def store(self, geometry, name, value, data_type):
        node = self.add("GeometryNodeStoreNamedAttribute", {"Geometry": geometry, "Name": name},
                        data_type=data_type, domain="POINT")
        self.set(find_socket(node.inputs, "Value"), value)
        return node.outputs["Geometry"]

    def position(self):
        return self.add("GeometryNodeInputPosition").outputs[0]

    def object_geometry(self, obj, as_instance=False):
        node = self.add("GeometryNodeObjectInfo", {"Object": obj, "As Instance": as_instance},
                        transform_space="ORIGINAL")
        return node.outputs["Geometry"]

    def euler_rotation(self, euler):
        try:
            node = self.add("FunctionNodeEulerToRotation", {"Euler": euler})
        except RuntimeError:
            return euler
        return node.outputs["Rotation"]

    def flight_rotation(self, velocity, bank_deg):
        vx, vy, vz = self.separate(velocity)
        yaw = self.math("ARCTAN2", vy, vx)
        pitch = self.math("MULTIPLY", self.math("ARCTAN2", vz, self.vec("LENGTH", self.combine(vx, vy, 0.0))), -1.0)
        return self.euler_rotation(self.combine(self.math("RADIANS", bank_deg), pitch, yaw))

def reset_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.node_groups, bpy.data.cameras,
                       bpy.data.lights, bpy.data.curves, bpy.data.images):
        for block in list(collection):
            if block.users == 0 or block.name.startswith("MB_"):
                collection.remove(block)

def make_material(name, color, roughness=0.8, emission=None):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None:
        find_socket(bsdf.inputs, "Emission Color|Emission").default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.0
    return material


def make_terrain_material(max_elevation_m):
    material = make_material("MB_Terrain", (0.3, 0.45, 0.25), roughness=0.95)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "GEOMETRY"
    attribute.attribute_name = "elevation_m"
    normalize = nodes.new("ShaderNodeMapRange")
    normalize.inputs["From Max"].default_value = max(max_elevation_m, 1.0)
    ramp = nodes.new("ShaderNodeValToRGB")
    stops = (
        (0.0, (0.04, 0.16, 0.38)),
        (0.003, (0.22, 0.38, 0.16)),
        (0.2, (0.45, 0.5, 0.26)),
        (0.5, (0.42, 0.33, 0.22)),
        (0.85, (0.92, 0.92, 0.95)),
    )
    elements = ramp.color_ramp.elements
    while len(elements) < len(stops):
        elements.new(0.5)
    for element, (position, color) in zip(elements, stops):
        element.position = position
        element.color = (*color, 1.0)
    links.new(attribute.outputs["Fac"], normalize.inputs["Value"])
    links.new(normalize.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return material


def new_object(name, mesh, collection=None):
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def hide_helper(obj):
    obj.hide_render = True
    obj.hide_set(True)


def set_attribute(mesh, name, data_type, values):
    if name in mesh.attributes:
        mesh.attributes.remove(mesh.attributes[name])
    attribute = mesh.attributes.new(name, data_type, "POINT")
    key = "vector" if data_type == "FLOAT_VECTOR" else "value"
    attribute.data.foreach_set(key, np.ascontiguousarray(values).ravel())

def load_heightmap(path):
    image = bpy.data.images.load(str(path), check_existing=False)
    image.name = "MB_Heightmap"
    image.colorspace_settings.name = "Non-Color"
    image.pack()
    return image

def build_height_group(image, scale):
    b = Builder("MB_TerrainHeight")
    position = b.input("Position", "NodeSocketVector")
    if image is None:
        b.output("Height", "NodeSocketFloat", 0.0)
        b.output("Elevation", "NodeSocketFloat", 0.0)
        return b.tree
    x, y, _ = b.separate(position)
    u = b.math("DIVIDE", b.math("SUBTRACT", x, scale.min_x), scale.width)
    v = b.math("DIVIDE", b.math("SUBTRACT", y, scale.min_y), scale.depth)
    texture = b.add("GeometryNodeImageTexture", {"Image": image, "Vector": b.combine(u, v, 0.0)},
                    interpolation="Linear", extension="EXTEND")
    elevation = b.add("FunctionNodeSeparateColor", {"Color": texture.outputs["Color"]}).outputs["Red"]
    b.output("Height", "NodeSocketFloat", b.math("MULTIPLY", elevation, scale.z_scale))
    b.output("Elevation", "NodeSocketFloat", elevation)
    return b.tree

def build_terrain(height_group, scale, shape, max_elevation_m, material=None):
    rows, cols = shape
    b = Builder("MB_Terrain", modifier=True)
    b.input("Geometry", "NodeSocketGeometry")
    grid = b.add("GeometryNodeMeshGrid", {
        "Size X": scale.width, "Size Y": scale.depth, "Vertices X": cols, "Vertices Y": rows,
    }).outputs["Mesh"]
    position = b.position()
    height = b.group(height_group, {"Position": position})
    geometry = b.store(grid, "elevation_m", height.outputs["Elevation"], "FLOAT")
    geometry = b.add("GeometryNodeSetPosition", {
        "Geometry": geometry, "Offset": b.combine(0.0, 0.0, height.outputs["Height"]),
    }).outputs["Geometry"]
    smooth = b.add("GeometryNodeSetShadeSmooth", {"Geometry|Mesh": geometry})
    geometry = find_socket(smooth.outputs, "Geometry|Mesh")
    geometry = b.add("GeometryNodeSetMaterial", {
        "Geometry": geometry, "Material": material or make_terrain_material(max_elevation_m),
    }).outputs["Geometry"]
    b.output("Geometry", "NodeSocketGeometry", geometry)

    terrain = new_object("MB_Terrain", bpy.data.meshes.new("MB_Terrain"))
    terrain.modifiers.new("Domborzat", "NODES").node_group = b.tree
    return terrain


def build_stork_model():
    white = make_material("MB_StorkWhite", (0.92, 0.92, 0.9), roughness=0.6)
    black = make_material("MB_StorkBlack", (0.03, 0.03, 0.03), roughness=0.6)
    red = make_material("MB_StorkRed", (0.85, 0.12, 0.05), roughness=0.5)
    vertices = [
        (0.20, 0.0, 0.0), (-0.30, 0.0, 0.0), (-0.02, 0.0, 0.09), (-0.02, 0.0, -0.08), (-0.02, 0.10, 0.0), (-0.02, -0.10, 0.0),
        (0.44, 0.0, 0.03), (0.18, 0.03, 0.02), (0.18, -0.03, 0.02),
        (0.70, 0.0, 0.01), (0.44, 0.015, 0.035), (0.44, -0.015, 0.035),
        (0.10, 0.09, 0.02), (-0.18, 0.09, 0.02), (0.06, 0.55, 0.05), (-0.22, 0.55, 0.05), (0.0, 1.0, 0.08), (-0.20, 0.98, 0.08),
        (0.10, -0.09, 0.02), (-0.18, -0.09, 0.02), (0.06, -0.55, 0.05), (-0.22, -0.55, 0.05), (0.0, -1.0, 0.08), (-0.20, -0.98, 0.08),
        (-0.28, 0.05, -0.01), (-0.28, -0.05, -0.01), (-0.42, 0.0, -0.03),
        (-0.26, 0.025, -0.06), (-0.26, 0.04, -0.06), (-0.64, 0.04, -0.09), (-0.64, 0.025, -0.09),
        (-0.26, -0.025, -0.06), (-0.26, -0.04, -0.06), (-0.64, -0.04, -0.09), (-0.64, -0.025, -0.09),
        (0.02, 0.09, 0.02), (-0.08, 0.55, 0.05), (0.02, -0.09, 0.02), (-0.08, -0.55, 0.05),
    ]
    faces = [
        (0, 2, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2), (1, 4, 2), (1, 3, 4), (1, 5, 3), (1, 2, 5),
        (6, 7, 8), (9, 10, 11),
        (12, 14, 36, 35), (35, 36, 15, 13), (14, 16, 17, 15),
        (18, 37, 38, 20), (37, 19, 21, 38), (20, 21, 23, 22),
        (24, 25, 26), (27, 28, 29, 30), (31, 34, 33, 32),
    ]
    materials = [0] * 8 + [0, 2, 0, 1, 1, 0, 1, 1, 0, 2, 2]
    mesh = bpy.data.meshes.new("MB_Stork")
    mesh.from_pydata(vertices, [], faces)
    for material in (white, black, red):
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", materials)
    obj = new_object("MB_Stork", mesh)
    hide_helper(obj)
    return obj


def playback_window(prediction, start=None, end=None):
    first, last = date.fromisoformat(prediction["start_date"]), prediction["days"] - 1
    low = min(max((start - first).days, 0), last) if start else 0
    high = min(max((end - first).days, low), last) if end else last
    return low, high


def project_points(scale, points):
    track = np.array([point if point else (np.nan, np.nan) for point in points], dtype=float)
    x = np.radians(track[:, 1] - scale.origin_lon) * EARTH_RADIUS_M * math.cos(math.radians(scale.origin_lat))
    y = np.radians(track[:, 0] - scale.origin_lat) * EARTH_RADIUS_M
    return np.column_stack([x, y]) / scale.meters_per_unit


def travel_headings(xy, threshold):
    steps = np.diff(xy, axis=1, append=xy[:, -1:])
    length = np.linalg.norm(steps, axis=2)
    travelling = length > threshold
    headings = np.zeros_like(steps)
    for track in range(len(xy)):
        days = np.flatnonzero(travelling[track])
        if not len(days):
            headings[track] = (0.0, -1.0)
            continue
        nearest = days[np.clip(np.searchsorted(days, np.arange(xy.shape[1])), 0, len(days) - 1)]
        headings[track] = steps[track, nearest] / length[track, nearest, None]
    return headings, travelling.astype(float)


def playback_tracks(prediction, scale, first_day, last_day):
    days = slice(first_day, last_day + 1)
    members = np.array([[project_points(scale, member)[days] for member in track["members"]] for track in prediction["tracks"]])
    return {
        "members": members,
        "medoid": np.array([members[index, track["medoid"]] for index, track in enumerate(prediction["tracks"])]),
        "actual": np.array([project_points(scale, track["actual"])[days] for track in prediction["tracks"]]),
    }


def trail_segments(xy):
    points = xy.reshape(-1, xy.shape[-2], 2)
    known = np.isfinite(points[..., 0])
    index = np.cumsum(known.ravel()).reshape(known.shape) - 1
    joined = known[:, :-1] & known[:, 1:]
    edges = np.column_stack([index[:, :-1][joined], index[:, 1:][joined]])
    day = np.broadcast_to(np.arange(points.shape[1]), known.shape)[known]
    return points[known], edges, day


def top_down_scale(width, depth, aspect):
    return 1.05 * (max(width, depth * aspect) if aspect >= 1 else max(depth, width / aspect))


def build_track_points(medoid, scale):
    headings, travelling = travel_headings(medoid, PLAYBACK_TRAVEL_M / scale.meters_per_unit)
    count = medoid.shape[0] * medoid.shape[1]
    mesh = bpy.data.meshes.new("MB_Tracks")
    mesh.vertices.add(count)
    mesh.vertices.foreach_set("co", np.column_stack([medoid.reshape(-1, 2), np.zeros(count)]).ravel())
    set_attribute(mesh, "heading", "FLOAT_VECTOR", np.column_stack([headings.reshape(-1, 2), np.zeros(count)]).astype(np.float32))
    set_attribute(mesh, "travelling", "FLOAT", travelling.ravel().astype(np.float32))
    obj = new_object("MB_Tracks", mesh)
    hide_helper(obj)
    return obj


def build_playback_markers(tracks):
    mesh = bpy.data.meshes.new("MB_Flocks")
    mesh.vertices.add(tracks)
    set_attribute(mesh, "track", "INT", np.arange(tracks, dtype=np.int32))
    return mesh


def frame_day(b, frames_per_day):
    frame = b.add("GeometryNodeInputSceneTime").outputs["Frame"]
    return b.math("DIVIDE", b.math("SUBTRACT", frame, 1.0), frames_per_day)


def build_playback(height_group, tracks_obj, material, scale, days, args):
    b = Builder("MB_Playback", modifier=True)
    geometry = b.input("Geometry", "NodeSocketGeometry")
    frames_per_day = b.input("Frames Per Day", "NodeSocketFloat", args.frames_per_day, 0.1, None, "Egy nap ennyi képkocka")
    altitude = b.input("Flight Altitude", "NodeSocketFloat", args.flight_altitude, 0.0, 5000.0, "A jelölő magassága vonuláskor (m)")
    size = b.input("Marker Size", "NodeSocketFloat", scale.size * PLAYBACK_MARKER_SHARE, 0.0, None, "A térképjel sugara")

    day = b.math("MINIMUM", b.math("MAXIMUM", frame_day(b, frames_per_day), 0.0), days - 1.0)
    today = b.math("FLOOR", day)
    share = b.math("SUBTRACT", day, today)
    first = b.math("MULTIPLY_ADD", b.named("track", "INT"), float(days), today)
    second = b.math("MULTIPLY_ADD", b.named("track", "INT"), float(days), b.math("MINIMUM", b.math("ADD", today, 1.0), days - 1.0))
    source = b.object_geometry(tracks_obj)

    def sample(value, data_type, index):
        node = b.add("GeometryNodeSampleIndex", data_type=data_type, domain="POINT")
        b.set(find_socket(node.inputs, "Geometry"), source)
        b.set(find_socket(node.inputs, "Value"), value)
        b.set(find_socket(node.inputs, "Index"), index)
        return find_socket(node.outputs, "Value")

    here, there = sample(b.position(), "FLOAT_VECTOR", first), sample(b.position(), "FLOAT_VECTOR", second)
    travelling = sample(b.named("travelling", "FLOAT"), "FLOAT", first)
    anchor = b.vec("ADD", here, b.scale(b.vec("SUBTRACT", there, here), share))
    edge = b.math("MULTIPLY", b.math("MINIMUM", share, b.math("SUBTRACT", 1.0, share)), PLAYBACK_EDGE_SHARE, clamp=True)
    flying = b.math("MULTIPLY", travelling, edge)
    x, y, _ = b.separate(anchor)
    ground = b.group(height_group, {"Position": anchor}).outputs["Height"]
    z = b.math("ADD", b.math("ADD", ground, size), b.math("MULTIPLY", flying, b.math("MULTIPLY", altitude, scale.z_scale)))
    points = b.add("GeometryNodeSetPosition", {"Geometry": geometry, "Position": b.combine(x, y, z)}).outputs["Geometry"]
    sphere = b.add("GeometryNodeMeshIcoSphere", {"Radius": 1.0, "Subdivisions": 2}).outputs["Mesh"]
    sphere = b.add("GeometryNodeSetMaterial", {"Geometry": sphere, "Material": material}).outputs["Geometry"]
    markers = b.add("GeometryNodeInstanceOnPoints", {
        "Points": points, "Instance": sphere, "Scale": b.combine(size, size, size),
    }).outputs["Instances"]
    b.output("Geometry", "NodeSocketGeometry", markers)
    return b.tree


def build_trail_group(name, height_group, scale, args, material, width, length):
    b = Builder(name, modifier=True)
    geometry = b.input("Geometry", "NodeSocketGeometry")
    frames_per_day = b.input("Frames Per Day", "NodeSocketFloat", args.frames_per_day, 0.1, None, "Egy nap ennyi képkocka")
    length = b.input("Trail Days", "NodeSocketFloat", length, 0.0, None, "Ennyi nap útvonala látszik a madár mögött")
    width = b.input("Width", "NodeSocketFloat", width, 0.0, None, "A nyomvonal vastagsága")
    now = frame_day(b, frames_per_day)
    day = b.named("day", "FLOAT")
    hidden = b.math("MAXIMUM", b.math("GREATER_THAN", day, now), b.math("LESS_THAN", day, b.math("SUBTRACT", now, length)))
    shown = b.add("GeometryNodeDeleteGeometry", {"Geometry": geometry, "Selection": hidden}, domain="POINT").outputs["Geometry"]
    curve = b.add("GeometryNodeMeshToCurve", {"Mesh": shown}).outputs["Curve"]
    position = b.position()
    x, y, _ = b.separate(position)
    lifted = b.math("MULTIPLY_ADD", scale.bird_size, 0.25, b.group(height_group, {"Position": position}).outputs["Height"])
    curve = b.add("GeometryNodeSetPosition", {"Geometry": curve, "Position": b.combine(x, y, lifted)}).outputs["Geometry"]
    profile = b.add("GeometryNodeCurvePrimitiveCircle", {"Resolution": 3, "Radius": width}).outputs["Curve"]
    tube = b.add("GeometryNodeCurveToMesh", {"Curve": curve, "Profile Curve": profile}).outputs["Mesh"]
    tube = b.add("GeometryNodeSetMaterial", {"Geometry": tube, "Material": material}).outputs["Geometry"]
    b.output("Geometry", "NodeSocketGeometry", tube)
    return b.tree


def add_trails(name, xy, height_group, scale, args, color, width, length=PLAYBACK_TRAIL_DAYS):
    points, edges, day = trail_segments(xy)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.column_stack([points, np.zeros(len(points))]).tolist(), edges.tolist(), [])
    set_attribute(mesh, "day", "FLOAT", day.astype(np.float32))
    obj = new_object(name, mesh)
    material = make_material(f"{name}_Material", color, emission=color)
    obj.modifiers.new("Trails", "NODES").node_group = build_trail_group(
        f"{name}_Nodes", height_group, scale, args, material, width * scale.size, length)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    return obj


def add_date_markers(prediction, first_day, last_day, frames_per_day):
    scene = bpy.context.scene
    start = date.fromisoformat(prediction["start_date"])
    for day in range(first_day, last_day + 1):
        scene.timeline_markers.new((start + timedelta(days=day)).isoformat(), frame=int(round((day - first_day) * frames_per_day)) + 1)
    render = scene.render
    render.use_stamp = True
    for name in ("date", "time", "render_time", "frame", "frame_range", "memory", "hostname", "camera", "lens", "scene",
                 "filename", "sequencer_strip", "note"):
        if hasattr(render, f"use_stamp_{name}"):
            setattr(render, f"use_stamp_{name}", False)
    render.use_stamp_marker = True
    render.stamp_font_size = max(12, render.resolution_y // 30)


def add_flight_marker(flight_meta, scale, height_group_size):
    anchor = flight_meta["Flight"]["anchor"]
    x, y = scale.project(anchor["latitude"], anchor["longitude"])
    if not scale.contains(x, y):
        return None
    ring = bpy.data.meshes.new("MB_FlightSpot")
    radius = scale.size * PLAYBACK_MARKER_SHARE * 3
    angles = np.linspace(0, 2 * math.pi, 33)[:-1]
    ring.from_pydata([(x + radius * math.cos(a), y + radius * math.sin(a), height_group_size) for a in angles], [], [list(range(32))])
    spot = new_object("MB_FlightSpot", ring)
    spot.data.materials.append(make_material("MB_FlightSpot", (0.2, 1.0, 0.4), emission=(0.2, 1.0, 0.4)))
    label = bpy.data.curves.new("MB_FlightLabel", "FONT")
    label.body = f"követő kamera: {flight_meta['Flight']['date']}"
    label.size = scale.size / 90
    text = new_object("MB_FlightLabel", label)
    text.location = (x + radius * 1.5, y, height_group_size)
    text.data.materials.append(make_material("MB_FlightLabelColor", (0.2, 1.0, 0.4), emission=(0.2, 1.0, 0.4)))
    return spot


def build_prediction_scene(prediction, height_group, scale, args, first_day, last_day, flight_meta=None):
    tracks = playback_tracks(prediction, scale, first_day, last_day)
    days = tracks["medoid"].shape[1]
    tracks_obj = build_track_points(tracks["medoid"], scale)
    marker = make_material("MB_Marker", (1.0, 0.95, 0.85), emission=(1.0, 0.8, 0.5))
    birds = new_object("MB_Flocks", build_playback_markers(len(tracks["medoid"])))
    birds.modifiers.new("Playback", "NODES").node_group = build_playback(height_group, tracks_obj, marker, scale, days, args)
    if flight_meta:
        add_flight_marker(flight_meta, scale, scale.z_scale * 4000.0)
    add_trails("MB_PredictedPaths", tracks["members"], height_group, scale, args, (1.0, 0.45, 0.1), PLAYBACK_THIN_TRAIL)
    add_trails("MB_PredictedRoute", tracks["medoid"], height_group, scale, args, (1.0, 0.9, 0.1), PLAYBACK_THICK_TRAIL, float(days))
    if args.show_actual:
        add_trails("MB_ActualPaths", tracks["actual"], height_group, scale, args, (0.1, 0.9, 1.0), PLAYBACK_THICK_TRAIL, float(days))
    add_date_markers(prediction, first_day, last_day, args.frames_per_day)
    log(f"jóslat: {prediction['predict_year']} ({prediction['train_years'][0]}–{prediction['train_years'][-1]} alapján, "
        f"{prediction['environment_year']} időjárásával), {len(tracks['medoid'])} madár, {days} nap, "
        f"{args.frames_per_day:g} képkocka/nap")
    log("narancs: a jósolt változatok nyoma, sárga: a legjellemzőbb jósolt útvonal, gömb: a madár (térképjel, nem méretarányos)"
        + (", kék: a valódi útvonal" if args.show_actual else ""))


def smooth_path(values, window):
    values = np.asarray(values, dtype=float)
    kernel = np.ones(window)
    padded = np.concatenate([np.repeat(values[:1], window // 2, axis=0), values, np.repeat(values[-1:], window - window // 2 - 1, axis=0)])
    return np.stack([np.convolve(padded[:, k], kernel / window, mode="valid") for k in range(values.shape[1])], axis=1)


def focus_bird(positions):
    centre = np.nanmean(positions, axis=0)
    distance = np.hypot(positions[..., 0] - centre[:, 0], positions[..., 1] - centre[:, 1])
    return int(np.nanargmin(np.nanmean(distance, axis=1)))


def flock_spread(positions):
    centre = np.nanmean(positions, axis=0)
    return float(np.nanmedian(np.sqrt(np.nanmean(((positions[..., :2] - centre[:, :2]) ** 2).sum(axis=-1), axis=0))))


def camera_path(track, mode, spread=0.0):
    track = smooth_path(track, FLIGHT_SMOOTH_S)
    velocity = smooth_path(np.gradient(track[:, :2], axis=0), FLIGHT_SMOOTH_S)
    forward = velocity / np.maximum(np.linalg.norm(velocity, axis=1, keepdims=True), 1e-9)
    forward[np.linalg.norm(velocity, axis=1) < 1e-6] = (0.0, 1.0)
    right = np.column_stack([forward[:, 1], -forward[:, 0]])
    seconds = np.arange(len(track), dtype=float)
    if mode in CAMERA_OFFSETS:
        back, side, up = CAMERA_OFFSETS[mode]
        offset = np.column_stack([back * forward + side * right, np.full(len(track), up)])
    elif mode == "orbit":
        angle = np.radians(CAMERA_ORBIT_DEG_S * seconds)
        radius, up = CAMERA_ORBIT_M
        offset = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.full(len(track), up)])
    else:
        offset = np.column_stack([np.zeros((len(track), 2)), np.full(len(track), max(CAMERA_TOP_M, 2.0 * spread))])
    return track + offset, track


def flight_frame(second, start, fps, speed):
    return 1.0 + (np.asarray(second, dtype=float) - start) * fps / speed


def sun_direction(elevation_deg, azimuth_deg):
    elevation, azimuth = math.radians(elevation_deg), math.radians(azimuth_deg)
    return (math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation))


def clock(solar_hour, second):
    total = int(round(solar_hour * 3600 + second))
    return f"{total // 3600 % 24:02d}:{total // 60 % 60:02d}:{total % 60:02d}"


def make_landscape_material(max_elevation_m):
    material = make_material("MB_Landscape", (0.3, 0.42, 0.22), roughness=0.95)
    nodes, links = material.node_tree.nodes, material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_type = "GEOMETRY"
    attribute.attribute_name = "elevation_m"
    height = nodes.new("ShaderNodeMapRange")
    height.inputs["From Max"].default_value = LANDSCAPE_TOP_M
    ramp = nodes.new("ShaderNodeValToRGB")
    stops = ((0.0, (0.06, 0.16, 0.26)), (0.0006, (0.33, 0.4, 0.2)), (0.12, (0.25, 0.34, 0.15)), (0.26, (0.13, 0.22, 0.1)),
             (0.42, (0.2, 0.26, 0.12)), (0.52, (0.36, 0.36, 0.24)), (0.64, (0.43, 0.4, 0.36)), (0.74, (0.55, 0.53, 0.5)),
             (0.82, (0.93, 0.93, 0.95)))
    elements = ramp.color_ramp.elements
    while len(elements) < len(stops):
        elements.new(0.5)
    for element, (position, color) in zip(elements, stops):
        element.position = position
        element.color = (*color, 1.0)
    geometry = nodes.new("ShaderNodeNewGeometry")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    slope = nodes.new("ShaderNodeMapRange")
    slope.inputs["From Min"].default_value, slope.inputs["From Max"].default_value = 0.9, 0.7
    rock = nodes.new("ShaderNodeMix")
    rock.data_type = "RGBA"
    find_socket(rock.inputs, "B").default_value = (0.33, 0.29, 0.25, 1.0)
    camera = nodes.new("ShaderNodeCameraData")
    haze = nodes.new("ShaderNodeMapRange")
    haze.interpolation_type = "SMOOTHSTEP"
    haze.inputs["From Max"].default_value = HAZE_DISTANCE_M
    haze.inputs["To Max"].default_value = 0.92
    mist = nodes.new("ShaderNodeMix")
    mist.data_type = "RGBA"
    find_socket(mist.inputs, "B").default_value = (*HAZE_COLOR, 1.0)
    links.new(attribute.outputs["Fac"], height.inputs["Value"])
    links.new(height.outputs["Result"], ramp.inputs["Fac"])
    links.new(geometry.outputs["Normal"], separate.inputs[0])
    links.new(separate.outputs["Z"], slope.inputs["Value"])
    links.new(slope.outputs["Result"], find_socket(rock.inputs, "Factor"))
    links.new(ramp.outputs["Color"], find_socket(rock.inputs, "A"))
    links.new(camera.outputs["View Distance"], haze.inputs["Value"])
    links.new(haze.outputs["Result"], find_socket(mist.inputs, "Factor"))
    links.new(find_socket(rock.outputs, "Result"), find_socket(mist.inputs, "A"))
    links.new(find_socket(mist.outputs, "Result"), bsdf.inputs["Base Color"])
    return material


def build_far_ground(height_group, scale, material):
    b = Builder("MB_FarGround", modifier=True)
    b.input("Geometry", "NodeSocketGeometry")
    width, depth = scale.width * FAR_GROUND_SCALE, scale.depth * FAR_GROUND_SCALE
    grid = b.add("GeometryNodeMeshGrid", {
        "Size X": width, "Size Y": depth, "Vertices X": FAR_GROUND_VERTICES, "Vertices Y": FAR_GROUND_VERTICES,
    }).outputs["Mesh"]
    centre = ((scale.min_x + scale.max_x) / 2, (scale.min_y + scale.max_y) / 2)
    grid = b.add("GeometryNodeTransform", {"Geometry": grid, "Translation": (centre[0], centre[1], 0.0)}).outputs["Geometry"]
    position = b.position()
    x, y, _ = b.separate(position)
    cell = max(width, depth) / (FAR_GROUND_VERTICES - 1)
    inside_x = b.math("LESS_THAN", b.math("ABSOLUTE", b.math("SUBTRACT", x, centre[0])), scale.width / 2 - cell)
    inside_y = b.math("LESS_THAN", b.math("ABSOLUTE", b.math("SUBTRACT", y, centre[1])), scale.depth / 2 - cell)
    grid = b.add("GeometryNodeDeleteGeometry", {"Geometry": grid, "Selection": b.math("MULTIPLY", inside_x, inside_y)},
                 domain="FACE").outputs["Geometry"]
    height = b.group(height_group, {"Position": b.position()})
    grid = b.store(grid, "elevation_m", height.outputs["Elevation"], "FLOAT")
    grid = b.add("GeometryNodeSetPosition", {
        "Geometry": grid, "Offset": b.combine(0.0, 0.0, b.math("SUBTRACT", height.outputs["Height"], FAR_GROUND_DROP_M)),
    }).outputs["Geometry"]
    smooth = b.add("GeometryNodeSetShadeSmooth", {"Geometry|Mesh": grid})
    grid = b.add("GeometryNodeSetMaterial", {"Geometry": find_socket(smooth.outputs, "Geometry|Mesh"), "Material": material}).outputs["Geometry"]
    b.output("Geometry", "NodeSocketGeometry", grid)
    ground = new_object("MB_FarGround", bpy.data.meshes.new("MB_FarGround"))
    ground.modifiers.new("Távoli táj", "NODES").node_group = b.tree
    return ground


def fill_samples(mesh, positions, bank, pose=None, yaw=None):
    mesh.clear_geometry()
    count = positions.shape[0] * positions.shape[1]
    mesh.vertices.add(count)
    if count:
        mesh.vertices.foreach_set("co", np.ascontiguousarray(positions.reshape(-1, 3), dtype=np.float32).ravel())
    set_attribute(mesh, "bank", "FLOAT", np.asarray(bank, dtype=np.float32).ravel())
    if pose is not None:
        set_attribute(mesh, "pose", "FLOAT", np.asarray(pose, dtype=np.float32).ravel())
        set_attribute(mesh, "yaw", "FLOAT", np.asarray(yaw, dtype=np.float32).ravel())
    mesh.update()


def compass_to_yaw(heading_deg):
    return np.radians(90.0 - np.asarray(heading_deg, dtype=float))


def build_flight_samples(positions, bank):
    mesh = bpy.data.meshes.new("MB_FlightSamples")
    fill_samples(mesh, positions, bank)
    obj = new_object("MB_FlightSamples", mesh)
    hide_helper(obj)
    return obj


def build_flight_birds(birds, visible):
    mesh = bpy.data.meshes.new("MB_Flocks")
    mesh.vertices.add(birds)
    set_attribute(mesh, "bird", "INT", np.arange(birds, dtype=np.int32))
    set_attribute(mesh, "tagged", "FLOAT", np.asarray(visible, dtype=np.float32))
    return mesh


def build_flight_nodes(samples, stork, birds, fps, speed=1.0, start=0.0, standing=None, height_group=None):
    b = Builder("MB_Flight", modifier=True)
    geometry = b.input("Geometry", "NodeSocketGeometry")
    speed = b.input("Speed", "NodeSocketFloat", speed, 0.01, None, "Lejátszási sebesség (1 = valós idő)")
    start = b.input("Start", "NodeSocketFloat", start, 0.0, None, "A lejátszás kezdete (mp)")
    size = b.input("Bird Size", "NodeSocketFloat", 1.0, 0.0, None, "1 = valós méret (2 m fesztáv)")
    source = b.object_geometry(samples)
    flock = b.add("GeometryNodeAttributeDomainSize", component="MESH")
    b.set(find_socket(flock.inputs, "Geometry"), geometry)
    birds = b.math("MAXIMUM", find_socket(flock.outputs, "Point Count"), 1.0)
    domain = b.add("GeometryNodeAttributeDomainSize", component="MESH")
    b.set(find_socket(domain.inputs, "Geometry"), source)
    last = b.math("MAXIMUM", b.math("SUBTRACT", b.math("DIVIDE", find_socket(domain.outputs, "Point Count"), birds), 1.0), 0.0)
    frame = b.add("GeometryNodeInputSceneTime").outputs["Frame"]
    second = b.math("MULTIPLY_ADD", b.math("SUBTRACT", frame, 1.0), b.math("DIVIDE", speed, float(fps)), start)
    second = b.math("MINIMUM", b.math("MAXIMUM", second, 0.0), b.math("MAXIMUM", b.math("SUBTRACT", last, 0.001), 0.0))
    whole = b.math("FLOOR", second)
    share = b.math("SUBTRACT", second, whole)
    bird = b.named("bird", "INT")

    def sample(value, data_type, offset):
        node = b.add("GeometryNodeSampleIndex", data_type=data_type, domain="POINT")
        b.set(find_socket(node.inputs, "Geometry"), source)
        b.set(find_socket(node.inputs, "Value"), value)
        moment = b.math("MINIMUM", b.math("ADD", whole, offset), last)
        b.set(find_socket(node.inputs, "Index"), b.math("MULTIPLY_ADD", moment, birds, bird))
        return find_socket(node.outputs, "Value")

    p0, p1, p2 = (sample(b.position(), "FLOAT_VECTOR", float(k)) for k in range(3))
    position = b.vec("ADD", p0, b.scale(b.vec("SUBTRACT", p1, p0), share))
    v0, v1 = b.vec("SUBTRACT", p1, p0), b.vec("SUBTRACT", p2, p1)
    velocity = b.vec("ADD", v0, b.scale(b.vec("SUBTRACT", v1, v0), share))
    bank0, bank1 = sample(b.named("bank", "FLOAT"), "FLOAT", 0.0), sample(b.named("bank", "FLOAT"), "FLOAT", 1.0)
    bank = b.math("MULTIPLY_ADD", b.math("SUBTRACT", bank1, bank0), share, bank0)
    points = b.add("GeometryNodeSetPosition", {"Geometry": geometry, "Position": position}).outputs["Geometry"]
    flying = b.add("GeometryNodeInstanceOnPoints", {
        "Points": points,
        "Instance": b.object_geometry(stork, as_instance=True),
        "Rotation": b.flight_rotation(velocity, bank),
        "Scale": b.combine(size, size, size),
    })
    if standing is None:
        b.output("Geometry", "NodeSocketGeometry", flying.outputs["Instances"])
        return b.tree
    later = b.math("GREATER_THAN", share, 0.5)

    def nearest(name):
        before, after = sample(b.named(name, "FLOAT"), "FLOAT", 0.0), sample(b.named(name, "FLOAT"), "FLOAT", 1.0)
        return b.math("MULTIPLY_ADD", b.math("SUBTRACT", after, before), later, before)

    airborne = b.math("GREATER_THAN", nearest("pose"), 0.5)
    b.set(find_socket(flying.inputs, "Selection"), airborne)
    x, y, _ = b.separate(position)
    floor = b.group(height_group, {"Position": position}).outputs["Height"]
    grounded = b.add("GeometryNodeSetPosition", {"Geometry": geometry, "Position": b.combine(x, y, floor)}).outputs["Geometry"]
    resting = b.add("GeometryNodeInstanceOnPoints", {
        "Points": grounded,
        "Instance": b.object_geometry(standing, as_instance=True),
        "Rotation": b.euler_rotation(b.combine(0.0, 0.0, nearest("yaw"))),
        "Scale": b.combine(size, size, size),
        "Selection": b.math("SUBTRACT", 1.0, airborne),
    })
    join = b.add("GeometryNodeJoinGeometry")
    b.set(find_socket(join.inputs, "Geometry"), flying.outputs["Instances"])
    b.set(find_socket(join.inputs, "Geometry"), resting.outputs["Instances"])
    b.output("Geometry", "NodeSocketGeometry", join.outputs["Geometry"])
    return b.tree


def add_flight_camera(positions, args, seconds):
    track = np.nanmean(positions, axis=0) if args.camera == "top" else positions[focus_bird(positions)]
    eye, target = camera_path(track, args.camera, flock_spread(positions))
    scene = bpy.context.scene
    focus = bpy.data.objects.new("MB_CameraTarget", None)
    scene.collection.objects.link(focus)
    camera_data = bpy.data.cameras.new("MB_Camera")
    camera_data.lens = 35
    camera_data.clip_start, camera_data.clip_end = 0.5, HAZE_DISTANCE_M * 8
    camera = new_object("MB_Camera", camera_data)
    constraint = camera.constraints.new("TRACK_TO")
    constraint.target = focus
    first = int(math.floor(args.start))
    for second in range(first, seconds):
        frame = float(flight_frame(second, args.start, args.fps, args.speed))
        camera.location, focus.location = tuple(eye[second]), tuple(target[second])
        camera.keyframe_insert("location", frame=frame)
        focus.keyframe_insert("location", frame=frame)
    scene.camera = camera
    return camera


def add_sun_and_sky(meta):
    sun_info = meta.get("sun") or {"elevation_deg": 45.0, "azimuth_deg": 180.0}
    direction = sun_direction(sun_info["elevation_deg"], sun_info["azimuth_deg"])
    sun = new_object("MB_Sun", bpy.data.lights.new("MB_Sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = mathutils_track(direction)
    world = bpy.context.scene.world or bpy.data.worlds.new("MB_World")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes.get("Background")
    try:
        sky = nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in sky.bl_rna.properties["sky_type"].enum_items.keys() else sky.sky_type
        sky.sun_elevation = math.radians(max(sun_info["elevation_deg"], 1.0))
        sky.sun_rotation = math.radians(90.0 - sun_info["azimuth_deg"])
        links.new(sky.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = 0.08
        try:
            bpy.context.scene.view_settings.look = "AgX - Medium High Contrast"
        except TypeError:
            pass
    except (RuntimeError, KeyError, TypeError, AttributeError):
        background.inputs["Color"].default_value = (*HAZE_COLOR, 1.0)
        background.inputs["Strength"].default_value = 0.9


def mathutils_track(direction):
    import mathutils

    return mathutils.Vector(direction).to_track_quat("Z", "Y").to_euler()


def add_clock_markers(flight, args, seconds):
    scene = bpy.context.scene
    for second in range(int(math.ceil(args.start)), seconds, MARKER_STEP_S):
        frame = int(round(float(flight_frame(second, args.start, args.fps, args.speed))))
        scene.timeline_markers.new(f"{flight['date']} {clock(flight['solar_hour'], second)} (helyi napidő)", frame=frame)
    render = scene.render
    render.use_stamp = True
    for name in ("date", "time", "render_time", "frame", "frame_range", "memory", "hostname", "camera", "lens", "scene",
                 "filename", "sequencer_strip", "note"):
        if hasattr(render, f"use_stamp_{name}"):
            setattr(render, f"use_stamp_{name}", False)
    render.use_stamp_marker = True
    render.stamp_font_size = max(12, render.resolution_y // 40)


def build_flight_scene(meta, flight, height_group, scale, args):
    positions = np.array(flight["positions"], dtype=float)
    bank = np.array(flight["bank_deg"], dtype=float)
    seconds = positions.shape[1]
    stork = build_stork_model()
    samples = build_flight_samples(positions.transpose(1, 0, 2), bank.T)
    birds = new_object("MB_Flocks", build_flight_birds(len(positions), flight["visible"]))
    birds.modifiers.new("Flight", "NODES").node_group = build_flight_nodes(samples, stork, len(positions), args.fps,
                                                                           args.speed, args.start)
    add_flight_camera(positions, args, seconds)
    add_sun_and_sky(meta)
    add_clock_markers(flight, args, seconds)
    log(f"repülés: {flight['individual']}, {flight['date']} {clock(flight['solar_hour'], 0)} helyi napidő, "
        f"{len(positions)} madár, {seconds - 1} mp, {args.speed:g}× sebesség, kamera: {args.camera}")
    log("valós lépték: 1 egység = 1 m, a domborzat torzítás nélküli, a gólyák fesztávja 2 m")


def add_tube(vertices, faces, a, b, radius, sides=5):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    axis = (b - a) / np.linalg.norm(b - a)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    first = len(vertices)
    for end in (a, b):
        for k in range(sides):
            angle = 2.0 * math.pi * k / sides
            vertices.append(tuple(end + radius * (math.cos(angle) * u + math.sin(angle) * v)))
    for k in range(sides):
        faces.append((first + k, first + (k + 1) % sides, first + sides + (k + 1) % sides, first + sides + k))
    return sides


def add_blob(vertices, faces, centre, size):
    (cx, cy, cz), (sx, sy, sz) = centre, size
    first = len(vertices)
    vertices += [(cx + sx, cy, cz), (cx - sx, cy, cz), (cx, cy + sy, cz), (cx, cy - sy, cz), (cx, cy, cz + sz), (cx, cy, cz - sz)]
    front, back, left, right, top, bottom = range(first, first + 6)
    faces += [(front, left, top), (front, top, right), (front, right, bottom), (front, bottom, left),
              (back, top, left), (back, right, top), (back, bottom, right), (back, left, bottom)]
    return 8


def build_standing_stork_model():
    white = make_material("MB_StorkWhite", (0.92, 0.92, 0.9), roughness=0.6)
    black = make_material("MB_StorkBlack", (0.03, 0.03, 0.03), roughness=0.6)
    red = make_material("MB_StorkRed", (0.85, 0.12, 0.05), roughness=0.5)
    vertices, faces, materials = [], [], []
    parts = [
        (0, add_blob, ((0.0, 0.0, 0.74), (0.26, 0.11, 0.1))),
        (1, add_blob, ((-0.14, 0.0, 0.77), (0.2, 0.12, 0.06))),
        (0, add_blob, ((-0.3, 0.0, 0.72), (0.08, 0.06, 0.03))),
        (0, add_tube, ((0.2, 0.0, 0.78), (0.27, 0.0, 1.0), 0.035)),
        (0, add_blob, ((0.28, 0.0, 1.03), (0.06, 0.04, 0.045))),
        (2, add_tube, ((0.33, 0.0, 1.03), (0.5, 0.0, 0.97), 0.012)),
    ]
    for side in (1.0, -1.0):
        parts += [(2, add_tube, ((-0.02, 0.05 * side, 0.66), (-0.02, 0.06 * side, 0.0), 0.012)),
                  (2, add_tube, ((-0.03, 0.06 * side, 0.01), (0.08, 0.06 * side, 0.01), 0.01))]
    for material, add, shape in parts:
        materials += [material] * add(vertices, faces, *shape)
    mesh = bpy.data.meshes.new("MB_StorkStanding")
    mesh.from_pydata(vertices, [], faces)
    for material in (white, black, red):
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", materials)
    obj = new_object("MB_StorkStanding", mesh)
    hide_helper(obj)
    return obj


def waiting_storks(start, count, seed):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0.0, 2.0 * math.pi, count)
    radius = WAITING_SPREAD_M * np.sqrt(rng.uniform(0.0, 1.0, count))
    points = np.column_stack([start[0] + radius * np.cos(angle), start[1] + radius * np.sin(angle), np.zeros(count)])
    return points, rng.uniform(0.0, 2.0 * math.pi, count)


def fill_waiting(mesh, points, yaw):
    mesh.clear_geometry()
    mesh.vertices.add(len(points))
    if len(points):
        mesh.vertices.foreach_set("co", np.ascontiguousarray(points, dtype=np.float32).ravel())
    set_attribute(mesh, "yaw", "FLOAT", np.asarray(yaw, dtype=np.float32))
    mesh.update()


def build_waiting(height_group, standing, start, count, seed):
    points, yaw = waiting_storks(start, count, seed)
    mesh = bpy.data.meshes.new("MB_Waiting")
    fill_waiting(mesh, points, yaw)
    b = Builder("MB_WaitingNodes", modifier=True)
    geometry = b.input("Geometry", "NodeSocketGeometry")
    size = b.input("Bird Size", "NodeSocketFloat", 1.0, 0.0, None, "1 = valós méret")
    position = b.position()
    x, y, _ = b.separate(position)
    ground = b.group(height_group, {"Position": position}).outputs["Height"]
    geometry = b.add("GeometryNodeSetPosition", {"Geometry": geometry, "Position": b.combine(x, y, ground)}).outputs["Geometry"]
    storks = b.add("GeometryNodeInstanceOnPoints", {
        "Points": geometry,
        "Instance": b.object_geometry(standing, as_instance=True),
        "Rotation": b.euler_rotation(b.combine(0.0, 0.0, b.named("yaw", "FLOAT"))),
        "Scale": b.combine(size, size, size),
    }).outputs["Instances"]
    b.output("Geometry", "NodeSocketGeometry", storks)
    obj = new_object("MB_Waiting", mesh)
    obj.modifiers.new("Várakozó gólyák", "NODES").node_group = b.tree
    return obj


def build_marker(name, height_group, color, location, radius=MARKER_RADIUS_M, beam=MARKER_BEAM_M):
    b = Builder(f"{name}Nodes", modifier=True)
    b.input("Geometry", "NodeSocketGeometry")
    self_object = b.add("GeometryNodeSelfObject").outputs[0]
    place = b.add("GeometryNodeObjectInfo", {"Object": self_object}, transform_space="ORIGINAL").outputs["Location"]
    ring = b.add("GeometryNodeCurvePrimitiveCircle", {"Resolution": 48, "Radius": radius}).outputs["Curve"]
    position = b.position()
    x, y, _ = b.separate(position)
    ground = b.group(height_group, {"Position": b.vec("ADD", position, place)}).outputs["Height"]
    ring = b.add("GeometryNodeSetPosition", {"Geometry": ring, "Position": b.combine(x, y, b.math("ADD", ground, 2.0))}).outputs["Geometry"]
    profile = b.add("GeometryNodeCurvePrimitiveCircle", {"Resolution": 6, "Radius": radius / 20.0}).outputs["Curve"]
    tube = b.add("GeometryNodeCurveToMesh", {"Curve": ring, "Profile Curve": profile}).outputs["Mesh"]
    base = b.group(height_group, {"Position": place}).outputs["Height"]
    pole = b.add("GeometryNodeMeshCylinder", {"Vertices": 12, "Radius": radius / 25.0, "Depth": beam}).outputs["Mesh"]
    pole = b.add("GeometryNodeTransform", {"Geometry": pole, "Translation": b.combine(0.0, 0.0, b.math("MULTIPLY_ADD", beam, 0.5, base))}).outputs["Geometry"]
    joined = b.add("GeometryNodeJoinGeometry")
    b.set(joined.inputs[0], pole)
    b.set(joined.inputs[0], tube)
    material = make_material(f"{name}Color", color, emission=color)
    marked = b.add("GeometryNodeSetMaterial", {"Geometry": joined.outputs[0], "Material": material}).outputs["Geometry"]
    b.output("Geometry", "NodeSocketGeometry", marked)
    obj = new_object(name, bpy.data.meshes.new(name))
    obj.modifiers.new("Jelölő", "NODES").node_group = b.tree
    obj.location = (location[0], location[1], 0.0)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    return obj


def build_path(height_group):
    mesh = bpy.data.meshes.new("MB_JourneyPath")
    b = Builder("MB_JourneyPathNodes", modifier=True)
    geometry = b.input("Geometry", "NodeSocketGeometry")
    width = b.input("Width", "NodeSocketFloat", PATH_WIDTH_M, 0.0, None, "A megtett út szélessége a talajon (m)")
    frame = b.add("GeometryNodeInputSceneTime").outputs["Frame"]
    now = b.math("DIVIDE", b.math("SUBTRACT", frame, 1.0), float(JOURNEY_FPS))
    later = b.math("GREATER_THAN", b.named("second", "FLOAT"), now)
    shown = b.add("GeometryNodeDeleteGeometry", {"Geometry": geometry, "Selection": later}, domain="POINT").outputs["Geometry"]
    curve = b.add("GeometryNodeMeshToCurve", {"Mesh": shown}).outputs["Curve"]
    curve = b.add("GeometryNodeResampleCurve", {"Curve": curve, "Length": PATH_RESAMPLE_M}, mode="LENGTH").outputs["Curve"]
    position = b.position()
    x, y, _ = b.separate(position)
    ground = b.group(height_group, {"Position": position}).outputs["Height"]
    curve = b.add("GeometryNodeSetPosition", {"Geometry": curve, "Position": b.combine(x, y, b.math("ADD", ground, PATH_LIFT_M))}).outputs["Geometry"]
    profile = b.add("GeometryNodeCurvePrimitiveLine", {"Start": b.combine(0.0, -1.0, 0.0), "End": b.combine(0.0, 1.0, 0.0)}).outputs["Curve"]
    profile = b.add("GeometryNodeTransform", {"Geometry": profile, "Scale": b.combine(1.0, width, 1.0)}).outputs["Geometry"]
    ribbon = b.add("GeometryNodeCurveToMesh", {"Curve": curve, "Profile Curve": profile}).outputs["Mesh"]
    color = (1.0, 0.85, 0.15)
    ribbon = b.add("GeometryNodeSetMaterial", {"Geometry": ribbon, "Material": make_material("MB_PathColor", color, emission=color)}).outputs["Geometry"]
    b.output("Geometry", "NodeSocketGeometry", ribbon)
    obj = new_object("MB_JourneyPath", mesh)
    obj.modifiers.new("Megtett út", "NODES").node_group = b.tree
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    return obj


def build_beacon(height_group, flocks):
    b = Builder("MB_BeaconNodes", modifier=True)
    b.input("Geometry", "NodeSocketGeometry")
    size = b.input("Size", "NodeSocketFloat", BEACON_M, 0.0, None, "A rajjelölő sugara (m)")
    source = b.object_geometry(flocks)
    statistic = b.add("GeometryNodeAttributeStatistic", data_type="FLOAT_VECTOR", domain="INSTANCE")
    b.set(find_socket(statistic.inputs, "Geometry"), source)
    b.set(find_socket(statistic.inputs, "Attribute"), b.position())
    centre = find_socket(statistic.outputs, "Mean")
    count = b.add("GeometryNodeAttributeDomainSize", component="INSTANCES")
    b.set(find_socket(count.inputs, "Geometry"), source)
    cx, cy, cz = b.separate(centre)
    ground = b.group(height_group, {"Position": centre}).outputs["Height"]
    ring = b.add("GeometryNodeCurvePrimitiveCircle", {"Resolution": 32, "Radius": size}).outputs["Curve"]
    profile = b.add("GeometryNodeCurvePrimitiveCircle", {"Resolution": 6, "Radius": b.math("DIVIDE", size, 12.0)}).outputs["Curve"]
    ring = b.add("GeometryNodeCurveToMesh", {"Curve": ring, "Profile Curve": profile}).outputs["Mesh"]
    ring = b.add("GeometryNodeTransform", {"Geometry": ring, "Translation": centre}).outputs["Geometry"]
    height = b.math("MAXIMUM", b.math("SUBTRACT", cz, ground), 0.1)
    pole = b.add("GeometryNodeMeshCylinder", {"Vertices": 8, "Radius": b.math("DIVIDE", size, 25.0), "Depth": height}).outputs["Mesh"]
    pole = b.add("GeometryNodeTransform", {"Geometry": pole, "Translation": b.combine(cx, cy, b.math("MULTIPLY_ADD", height, 0.5, ground))}).outputs["Geometry"]
    joined = b.add("GeometryNodeJoinGeometry")
    b.set(joined.inputs[0], pole)
    b.set(joined.inputs[0], ring)
    color = (1.0, 0.45, 0.1)
    marked = b.add("GeometryNodeSetMaterial", {"Geometry": joined.outputs[0], "Material": make_material("MB_BeaconColor", color, emission=color)}).outputs["Geometry"]
    empty = b.math("LESS_THAN", find_socket(count.outputs, "Instance Count"), 1.0)
    marked = b.add("GeometryNodeSwitch", {"Switch": empty, "False": marked}, input_type="GEOMETRY").outputs[0]
    b.output("Geometry", "NodeSocketGeometry", marked)
    obj = new_object("MB_FlockBeacon", bpy.data.meshes.new("MB_FlockBeacon"))
    obj.modifiers.new("Rajjelölő", "NODES").node_group = b.tree
    obj.hide_render = True
    return obj


def fill_path(mesh, points, seconds):
    mesh.clear_geometry()
    count = len(points)
    mesh.vertices.add(count)
    if count:
        mesh.vertices.foreach_set("co", np.ascontiguousarray(points, dtype=np.float32).ravel())
    if count > 1:
        mesh.edges.add(count - 1)
        mesh.edges.foreach_set("vertices", np.column_stack([np.arange(count - 1), np.arange(1, count)]).astype(np.int32).ravel())
    set_attribute(mesh, "second", "FLOAT", np.asarray(seconds, dtype=np.float32))
    mesh.update()


def fill_birds(mesh, visible):
    mesh.clear_geometry()
    mesh.vertices.add(len(visible))
    set_attribute(mesh, "bird", "INT", np.arange(len(visible), dtype=np.int32))
    set_attribute(mesh, "tagged", "FLOAT", np.asarray(visible, dtype=np.float32))
    mesh.update()


def bilinear(heights, u, v):
    rows, cols = heights.shape
    x = np.clip(np.asarray(u, dtype=float) * cols - 0.5, 0.0, cols - 1.0)
    y = np.clip(np.asarray(v, dtype=float) * rows - 0.5, 0.0, rows - 1.0)
    x0, y0 = np.minimum(x.astype(int), cols - 2 if cols > 1 else 0), np.minimum(y.astype(int), rows - 2 if rows > 1 else 0)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = x - x0, y - y0
    top = heights[y0, x0] * (1 - fx) + heights[y0, x1] * fx
    bottom = heights[y1, x0] * (1 - fx) + heights[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


class HeightField:
    def __init__(self, image, scale):
        self.scale = scale
        if image is None:
            self.heights = np.zeros((2, 2))
        else:
            cols, rows = image.size
            pixels = np.empty(cols * rows * image.channels, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            self.heights = pixels.reshape(rows, cols, image.channels)[..., 0].astype(float)

    def __call__(self, x, y):
        scale = self.scale
        return bilinear(self.heights, (np.asarray(x) - scale.min_x) / scale.width, (np.asarray(y) - scale.min_y) / scale.depth)


def flock_core(positions):
    core = np.median(positions, axis=1)
    spread = np.median(np.hypot(positions[..., 0] - core[:, None, 0], positions[..., 1] - core[:, None, 1]), axis=1)
    return core, spread


def follow_camera(cores, spreads, first, heading, offset=JOURNEY_CAMERA, target_s=JOURNEY_TARGET_S, forward_s=JOURNEY_FORWARD_S):
    cores, spreads = np.asarray(cores, dtype=float), np.asarray(spreads, dtype=float)
    forward = np.asarray(heading, dtype=float) / max(float(np.hypot(*heading)), 1e-9)
    eyes, targets = [], []
    back, side, up = offset
    for second in range(first, len(cores)):
        target = cores[max(0, second - target_s + 1):second + 1].mean(axis=0)
        move = cores[second, :2] - cores[max(0, second - forward_s), :2]
        if np.hypot(*move) > JOURNEY_MOVING_MS * forward_s:
            forward = move / np.hypot(*move)
        zoom = float(np.clip(spreads[max(0, second - forward_s + 1):second + 1].mean() / CAMERA_SPREAD_M, 1.0, CAMERA_ZOOM_MAX))
        right = np.array([forward[1], -forward[0]])
        eyes.append(target + zoom * np.append(back * forward + side * right, up))
        targets.append(target)
    return np.array(eyes).reshape(-1, 3), np.array(targets).reshape(-1, 3), forward


def journey_frame(second):
    return 1.0 + np.asarray(second, dtype=float) * JOURNEY_FPS


def journey_status(status):
    text = f"{status['second'] // 60} perc {status['second'] % 60:02d} mp, a cél {status['distance_m'] / 1000:.1f} km-re"
    phases = status.get("phases")
    if not phases:
        return text + f", {status['agl_m']:.0f} m a talaj felett"
    flying = phases["takeoff"] + phases["air"] + phases["landing"]
    if flying:
        landing = f", {phases['landing']} leszállóban" if phases["landing"] else ""
        text += f", {flying} a levegőben ({status['agl_m']:.0f} m a talaj felett{landing})"
    if phases["ground"]:
        text += f", {phases['ground']} a földön"
    return text


class LiveJourney:
    def __init__(self, args, scale, height_field, info):
        self.args, self.scale, self.height_field, self.info = args, scale, height_field, info
        self.process = None
        self.messages = queue.Queue()
        self.ready = False
        self.pending = None
        self.birds = 0
        self.positions = np.empty((0, 0, 3))
        self.bank = np.empty((0, 0))
        self.pose, self.yaw = np.empty((0, 0)), np.empty((0, 0))
        self.path_points, self.path_seconds = [], []
        self.camera_keys = 0
        self.heading = self.start_heading = np.array([0.0, 1.0])
        self.camera_mode = args.camera_mode
        self.focus = 0
        self.second = 0.0
        self.playing = False
        self.tick_at = time.monotonic()
        self.clock_at = 0.0
        self.changed = False
        self.launched = False
        self.status = "A szimuláció indul…"
        self.detail = ""
        self.goal = None

    def start(self):
        if self.process is not None or not self.args.worker:
            return
        command = json.loads(self.args.worker)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        self.process = subprocess.Popen(command, cwd=self.args.worker_cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                        creationflags=flags, env=environment)
        threading.Thread(target=self.read_messages, args=(self.process.stdout,), daemon=True).start()
        threading.Thread(target=self.read_log, args=(self.process.stderr,), daemon=True).start()
        log(f"szimuláció indítása: {' '.join(command)}")

    def read_messages(self, stream):
        for line in stream:
            line = line.strip()
            if line:
                try:
                    self.messages.put(json.loads(line))
                except json.JSONDecodeError:
                    log(f"szimuláció: {line[:300]}")
        self.messages.put({"type": "closed"})

    def read_log(self, stream):
        for line in stream:
            print(f"[szimuláció] {line.rstrip()}", flush=True)

    def send(self, command):
        if self.process is None or self.process.poll() is not None:
            return False
        try:
            self.process.stdin.write(json.dumps(command) + "\n")
            self.process.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def stop(self):
        if self.process is not None:
            self.send({"command": "quit"})
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

    def choose(self, goal, birds=None, solar_hour=None, seed=None):
        command = {"command": "goal", "goal": [round(float(goal[0]), 1), round(float(goal[1]), 1)]}
        if not self.launched:
            command.update({"birds": int(birds or self.info["birds"]), "solar_hour": float(solar_hour or self.info["solar_hour"]),
                            "seed": int(self.args.seed if seed is None else seed)})
        self.goal = goal
        marker = bpy.data.objects.get("MB_Goal")
        if marker is not None:
            marker.location = (goal[0], goal[1], 0.0)
            marker.hide_set(False)
        if not self.ready:
            self.pending = command
            self.status = "A cél kijelölve – a szimuláció még töltődik…"
            return
        self.send(command)
        self.status = "Új cél – a raj fordul" if self.launched else "Indulás…"

    def reset(self):
        self.send({"command": "reset"})
        self.apply({"type": "reset"})

    def request_layout(self, birds=None):
        if self.ready and not self.launched:
            self.send({"command": "layout", "birds": int(birds or self.info["birds"]), "seed": int(self.args.seed)})

    def available(self):
        return max(len(self.positions) - 1, 0)

    def apply(self, message):
        kind = message.get("type")
        if kind == "ready":
            self.ready = True
            self.status = "Kész – jelöld ki a célt a domborzaton"
            if self.pending is not None:
                self.send(self.pending)
                self.status = "Indulás…"
                self.pending = None
            else:
                scene = bpy.context.scene
                self.request_layout(getattr(scene, "mb_birds", None))
        elif kind == "layout":
            waiting = bpy.data.objects.get("MB_Waiting")
            if waiting is not None and not self.launched:
                fill_waiting(waiting.data, np.array(message["positions"], dtype=float), compass_to_yaw(message["yaw"]))
        elif kind == "launched":
            self.launch(message)
        elif kind == "chunk" and self.launched and message["first"] == len(self.positions):
            positions = np.array(message["positions"], dtype=float).transpose(1, 0, 2)
            bank = np.array(message["bank"], dtype=float).T
            pose = np.array(message.get("pose", np.ones(bank.T.shape)), dtype=float).T
            yaw = np.array(message.get("yaw", np.zeros(bank.T.shape)), dtype=float).T
            self.positions = np.concatenate([self.positions, positions])
            self.bank = np.concatenate([self.bank, bank])
            self.pose = np.concatenate([self.pose, pose])
            self.yaw = np.concatenate([self.yaw, compass_to_yaw(yaw)])
            self.changed = True
        elif kind == "status":
            self.detail = journey_status(message)
        elif kind == "arrived":
            self.status = f"Megérkeztek és leszálltak: {message['second'] // 60} perc alatt"
        elif kind == "timeout":
            self.status = "Nem értek célba a megengedett idő alatt"
        elif kind == "goal":
            self.status = "Új cél – a raj fordul"
        elif kind == "reset":
            self.clear()
        elif kind == "error":
            self.status = f"Hiba: {message.get('message')}"
            log(self.status)
        elif kind == "closed":
            self.ready = False
            self.status = "A szimuláció leállt – nézd meg a konzolt"

    def launch(self, message):
        self.birds = message["birds"]
        start = np.array(message["positions"], dtype=float)
        self.positions, self.bank = start[None], np.zeros((1, self.birds))
        self.pose = np.zeros((1, self.birds))
        self.yaw = compass_to_yaw(np.array(message.get("yaw", np.zeros(self.birds)), dtype=float))[None]
        self.path_points, self.path_seconds = [], []
        self.camera_keys = 0
        goal = np.array(message["goal"], dtype=float)
        self.heading = self.start_heading = goal - start[:, :2].mean(axis=0)
        visible = np.flatnonzero(np.asarray(message["visible"], dtype=bool))
        candidates = visible if len(visible) else np.arange(self.birds)
        core = np.median(start, axis=0)
        self.focus = int(message.get("first", candidates[np.argmin(np.hypot(*(start[candidates, :2] - core[:2]).T))]))
        self.second, self.playing, self.launched, self.changed = 0.0, True, True, True
        self.tick_at = time.monotonic()
        self.status = "Felszállás – úton a cél felé"
        fill_birds(bpy.data.objects["MB_Flocks"].data, message["visible"])
        waiting = bpy.data.objects.get("MB_Waiting")
        if waiting is not None:
            waiting.hide_set(True)
            waiting.hide_render = True
        camera = bpy.data.objects.get("MB_Camera")
        for obj in (camera, bpy.data.objects.get("MB_CameraTarget")):
            if obj is not None:
                obj.animation_data_clear()
        set_sun(message["sun"])
        log(f"indulás: {self.birds} gólya, cél: {goal.round(0).tolist()}, helyi napidő {message['solar_hour']:g} óra")

    def clear(self):
        self.positions, self.bank = np.empty((0, max(self.birds, 0), 3)), np.empty((0, max(self.birds, 0)))
        self.pose, self.yaw = np.empty((0, max(self.birds, 0))), np.empty((0, max(self.birds, 0)))
        self.path_points, self.path_seconds = [], []
        self.launched, self.playing, self.second, self.changed = False, False, 0.0, True
        self.status = "Kész – jelöld ki a célt a domborzaton"
        self.detail = ""
        waiting = bpy.data.objects.get("MB_Waiting")
        if waiting is not None:
            waiting.hide_set(False)
            waiting.hide_render = False
        marker = bpy.data.objects.get("MB_Goal")
        if marker is not None:
            marker.hide_set(True)
            marker.hide_render = True
        fill_birds(bpy.data.objects["MB_Flocks"].data, [])
        for obj in (bpy.data.objects.get("MB_Camera"), bpy.data.objects.get("MB_CameraTarget")):
            if obj is not None:
                obj.animation_data_clear()
        scene = bpy.context.scene
        self.request_layout(getattr(scene, "mb_birds", None))

    def flush(self):
        if not self.changed:
            return
        self.changed = False
        fill_samples(bpy.data.objects["MB_FlightSamples"].data, self.positions, self.bank, self.pose, self.yaw)
        centres = self.positions.mean(axis=1) if len(self.positions) else np.empty((0, 3))
        first = len(self.path_seconds) * PATH_STEP_S
        for second in range(first, len(centres), PATH_STEP_S):
            self.path_points.append(centres[second])
            self.path_seconds.append(float(second))
        fill_path(bpy.data.objects["MB_JourneyPath"].data, np.array(self.path_points).reshape(-1, 3), self.path_seconds)
        self.add_camera_keys()
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = max(int(journey_frame(self.available())), 2)

    def add_camera_keys(self):
        camera, target = bpy.data.objects.get("MB_Camera"), bpy.data.objects.get("MB_CameraTarget")
        if camera is None or target is None or len(self.positions) <= self.camera_keys:
            return
        if self.camera_mode == "BIRD":
            track = self.positions[:, self.focus]
            eyes, aims, self.heading = follow_camera(track, np.zeros(len(track)), self.camera_keys, self.heading,
                                                     offset=BIRD_CAMERA, target_s=1)
        else:
            cores, spreads = flock_core(self.positions)
            eyes, aims, self.heading = follow_camera(cores, spreads, self.camera_keys, self.heading)
        clearance = BIRD_CLEARANCE_M if self.camera_mode == "BIRD" else CAMERA_CLEARANCE_M
        eyes[:, 2] = np.maximum(eyes[:, 2], self.height_field(eyes[:, 0], eyes[:, 1]) + clearance)
        for offset, (eye, aim) in enumerate(zip(eyes, aims)):
            frame = float(journey_frame(self.camera_keys + offset))
            camera.location, target.location = tuple(eye), tuple(aim)
            camera.keyframe_insert("location", frame=frame)
            target.keyframe_insert("location", frame=frame)
        self.camera_keys = len(self.positions)

    def set_camera_mode(self, mode):
        if mode == self.camera_mode:
            return
        self.camera_mode = mode
        for obj in (bpy.data.objects.get("MB_Camera"), bpy.data.objects.get("MB_CameraTarget")):
            if obj is not None:
                obj.animation_data_clear()
        self.camera_keys = 0
        self.heading = self.start_heading
        self.add_camera_keys()

    def tick(self, speed):
        while True:
            try:
                self.apply(self.messages.get_nowait())
            except queue.Empty:
                break
        self.flush()
        scene = bpy.context.scene
        now = time.monotonic()
        if self.playing and self.launched:
            self.second = min(self.second + (now - self.tick_at) * speed, float(self.available()))
            frame = float(journey_frame(self.second))
            scene.frame_set(int(frame), subframe=frame - int(frame))
        elif self.launched:
            self.second = min(max((scene.frame_current - 1) / JOURNEY_FPS, 0.0), float(self.available()))
        self.tick_at = now
        if self.launched and now - self.clock_at > CLOCK_SEND_S:
            self.send({"command": "clock", "second": round(self.second, 2), "lead": max(30.0, 4.0 * speed)})
            self.clock_at = now


def set_sun(sun_info):
    sun = bpy.data.objects.get("MB_Sun")
    if sun is not None:
        sun.rotation_euler = mathutils_track(sun_direction(sun_info["elevation_deg"], sun_info["azimuth_deg"]))
    world = bpy.context.scene.world
    sky = next((node for node in world.node_tree.nodes if node.bl_idname == "ShaderNodeTexSky"), None) if world else None
    if sky is not None:
        sky.sun_elevation = math.radians(max(sun_info["elevation_deg"], 1.0))
        sky.sun_rotation = math.radians(90.0 - sun_info["azimuth_deg"])


LIVE = {}


def live_timer():
    live = LIVE.get("journey")
    if live is None or bpy.data.objects.get("MB_Flocks") is None:
        if live is not None:
            live.stop()
        return None
    scene = bpy.context.scene
    live.tick(getattr(scene, "mb_speed", JOURNEY_SPEED))
    if hasattr(scene, "mb_status"):
        text = live.status + (f" · {live.detail}" if live.detail else "")
        if scene.mb_status != text:
            scene.mb_status = text
    return TICK_S


def region_under_mouse(context, event):
    for area in context.window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        for region in area.regions:
            if region.type == "WINDOW" and region.x <= event.mouse_x < region.x + region.width \
                    and region.y <= event.mouse_y < region.y + region.height:
                return area, region
    return None, None


def pick_ground(context, event):
    from bpy_extras import view3d_utils

    area, region = region_under_mouse(context, event)
    if region is None:
        return None
    view = area.spaces.active.region_3d
    point = (event.mouse_x - region.x, event.mouse_y - region.y)
    origin = view3d_utils.region_2d_to_origin_3d(region, view, point)
    direction = view3d_utils.region_2d_to_vector_3d(region, view, point)
    depsgraph = context.evaluated_depsgraph_get()
    for _ in range(8):
        hit, location, _, _, obj, _ = context.scene.ray_cast(depsgraph, origin, direction)
        if not hit:
            return None
        if obj is not None and obj.name in ("MB_Terrain", "MB_FarGround"):
            return location
        origin = location + direction * 0.5
    return None


def register_journey_ui(live, info):
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

    def follow_changed(scene, context):
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.spaces.active.region_3d.view_perspective = "CAMERA" if scene.mb_follow else "PERSP"

    bpy.types.Scene.mb_speed = FloatProperty(name="Sebesség", default=live.args.speed or JOURNEY_SPEED, min=0.25, max=200.0,
                                             description="Lejátszási sebesség (1 = valós idő)")
    bpy.types.Scene.mb_birds = IntProperty(name="Gólyák", default=info["birds"], min=4, max=80,
                                           description="A raj létszáma (indulás előtt)",
                                           update=lambda scene, context: live.request_layout(scene.mb_birds))
    bpy.types.Scene.mb_solar_hour = FloatProperty(name="Indulás (napidő)", default=info["solar_hour"], min=7.0, max=17.0,
                                                  description="Helyi napidő az induláskor (óra)")
    bpy.types.Scene.mb_follow = BoolProperty(name="Kamera követi a rajt", default=False, update=follow_changed)

    def beacon_changed(scene, context):
        beacon = bpy.data.objects.get("MB_FlockBeacon")
        if beacon is not None:
            beacon.hide_viewport = not scene.mb_beacon

    bpy.types.Scene.mb_beacon = BoolProperty(name="Rajjelölő", default=True, update=beacon_changed,
                                             description="Narancs gyűrű a raj fölött és függőleges vonal a talajig (csak a nézetben)")
    bpy.types.Scene.mb_status = StringProperty(name="Állapot", default=live.status)
    bpy.types.Scene.mb_camera = EnumProperty(
        name="Kamera", default=live.camera_mode,
        items=[("BIRD", "Egy madár mögött", "24 m-rel az elsőként felszálló madár mögött"),
               ("FLOCK", "A raj mögött", "A raj sűrű magja mögött, a raj kiterjedése szerinti távolságban")],
        update=lambda scene, context: live.set_camera_mode(scene.mb_camera))

    class MB_OT_pick_goal(bpy.types.Operator):
        bl_idname = "movingbirds.pick_goal"
        bl_label = "Cél kijelölése"
        bl_description = "Kattints a domborzatra: oda vándorol a raj (Esc: mégse)"

        def invoke(self, context, event):
            context.window_manager.modal_handler_add(self)
            context.window.cursor_modal_set("CROSSHAIR")
            if context.area:
                context.area.header_text_set("Kattints a domborzatra a célhoz · görgő / középső gomb: nézet · Esc: mégse")
            return {"RUNNING_MODAL"}

        def finish(self, context):
            context.window.cursor_modal_restore()
            if context.area:
                context.area.header_text_set(None)

        def modal(self, context, event):
            if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM", "MOUSEMOVE"}:
                return {"PASS_THROUGH"}
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                self.finish(context)
                return {"CANCELLED"}
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                location = pick_ground(context, event)
                if location is None:
                    self.report({"WARNING"}, "Nem a domborzatra kattintottál")
                    return {"RUNNING_MODAL"}
                scene = context.scene
                live.choose((location.x, location.y), scene.mb_birds, scene.mb_solar_hour)
                self.finish(context)
                return {"FINISHED"}
            return {"RUNNING_MODAL"}

    class MB_OT_play(bpy.types.Operator):
        bl_idname = "movingbirds.play"
        bl_label = "Lejátszás / szünet"

        def execute(self, context):
            live.playing = not live.playing
            live.tick_at = time.monotonic()
            return {"FINISHED"}

    class MB_OT_reset(bpy.types.Operator):
        bl_idname = "movingbirds.reset"
        bl_label = "Vissza a földre"
        bl_description = "A raj visszakerül a kiindulási helyre, új cél választható"

        def execute(self, context):
            live.reset()
            context.scene.frame_set(1)
            return {"FINISHED"}

    class MB_PT_journey(bpy.types.Panel):
        bl_idname = "MB_PT_journey"
        bl_label = "Gólyavándorlás"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gólyák"

        def draw(self, context):
            scene, layout = context.scene, self.layout
            box = layout.box()
            for line in textwrap.wrap(scene.mb_status, 42) or [""]:
                box.label(text=line)
            layout.operator("movingbirds.pick_goal", text="Új cél kijelölése" if live.launched else "Cél kijelölése", icon="RESTRICT_SELECT_OFF")
            row = layout.row(align=True)
            row.operator("movingbirds.play", text="Szünet" if live.playing else "Lejátszás", icon="PAUSE" if live.playing else "PLAY")
            row.prop(scene, "mb_speed")
            row = layout.row()
            row.prop(scene, "mb_follow")
            row.prop(scene, "mb_beacon")
            layout.prop(scene, "mb_camera", text="")
            column = layout.column(align=True)
            column.enabled = not live.launched
            column.prop(scene, "mb_birds")
            column.prop(scene, "mb_solar_hour")
            layout.operator("movingbirds.reset", icon="LOOP_BACK")
            help_box = layout.box()
            lines = ["Zöld: a gólyák pihenőhelye", "Piros: a kijelölt cél", "Narancs: a raj helye, sárga sáv: a megtett út",
                     "A repülés a 2014-es raj valódi GPS-", "nyomvonalaiból tanult; a fel- és", "leszállás egyszerű szabály."]
            if info.get("destination"):
                lines.insert(1, "Sárga kör: az aznapi jósolt esti pihenőhely")
            for line in lines:
                help_box.label(text=line)

    for cls in (MB_OT_pick_goal, MB_OT_play, MB_OT_reset, MB_PT_journey):
        bpy.utils.register_class(cls)


def build_journey_scene(meta, info, height_group, image, scale, args):
    start = (info["start"]["x"], info["start"]["y"])
    stork = build_stork_model()
    standing = build_standing_stork_model()
    build_waiting(height_group, standing, start, info["birds"], args.seed)
    build_marker("MB_Start", height_group, (0.2, 1.0, 0.4), start).hide_render = True
    if info.get("destination"):
        destination = (info["destination"]["x"], info["destination"]["y"])
        if scale.contains(*destination):
            build_marker("MB_Destination", height_group, (1.0, 0.85, 0.15), destination).hide_render = True
    goal = build_marker("MB_Goal", height_group, (1.0, 0.2, 0.15), start)
    goal.hide_set(True)
    goal.hide_render = True
    samples = build_flight_samples(np.empty((0, 0, 3)), np.empty((0, 0)))
    birds = new_object("MB_Flocks", build_flight_birds(0, []))
    birds.modifiers.new("Flight", "NODES").node_group = build_flight_nodes(samples, stork, info["birds"], JOURNEY_FPS,
                                                                           standing=standing, height_group=height_group)
    build_path(height_group).hide_render = True
    build_beacon(height_group, birds)
    height_field = HeightField(image, scale)
    ground = float(height_field(np.array([start[0]]), np.array([start[1]]))[0])
    focus = bpy.data.objects.new("MB_CameraTarget", None)
    bpy.context.scene.collection.objects.link(focus)
    focus.location = (start[0], start[1], ground + 20.0)
    camera_data = bpy.data.cameras.new("MB_Camera")
    camera_data.lens = 35
    camera_data.clip_start, camera_data.clip_end = 0.5, HAZE_DISTANCE_M * 8
    camera = new_object("MB_Camera", camera_data)
    camera.location = (start[0], start[1] - 700.0, ground + 350.0)
    camera.constraints.new("TRACK_TO").target = focus
    bpy.context.scene.camera = camera
    add_sun_and_sky(meta)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 2
    scene.render.fps = JOURNEY_FPS
    live = LiveJourney(args, scale, height_field, info)
    LIVE["journey"] = live
    log(f"vándorlás: {info['birds']} gólya vár a pihenőhelyen ({info['start']['latitude']}, {info['start']['longitude']}), "
        f"{info['date']}, terület ±{info['radius_m'] / 1000:.0f} km")
    log("valós lépték: 1 egység = 1 m, a domborzat torzítás nélküli, a gólyák fesztávja 2 m")
    return live, ground


def show_start_view(start, ground):
    screen = getattr(bpy.context, "screen", None)
    if bpy.app.background or screen is None:
        return
    import mathutils

    for area in screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_perspective = "PERSP"
            view.view_location = (start[0], start[1], ground)
            view.view_distance = START_VIEW_M
            view.view_rotation = mathutils.Euler((math.radians(62.0), 0.0, math.radians(-25.0))).to_quaternion()
            area.spaces.active.show_region_ui = True
            for region in area.regions:
                if region.type == "UI":
                    try:
                        region.active_panel_category = "Gólyák"
                    except (AttributeError, TypeError, ValueError):
                        pass


def run_journey_headless(live, args):
    live.start()
    deadline = time.monotonic() + HEADLESS_TIMEOUT_S
    goal_sent = False
    while time.monotonic() < deadline:
        try:
            message = live.messages.get(timeout=1.0)
        except queue.Empty:
            continue
        live.apply(message)
        if live.ready and not goal_sent:
            live.choose(args.journey_goal, seed=args.seed)
            live.send({"command": "clock", "second": float(args.journey_seconds), "lead": 0.0})
            goal_sent = True
        if message.get("type") in ("arrived", "timeout", "error", "closed") or live.available() >= args.journey_seconds:
            break
    live.flush()
    live.stop()
    scene = bpy.context.scene
    args.frames = scene.frame_end
    scene.frame_set(scene.frame_end)
    log(f"vándorlás: {live.available()} mp, {live.birds} gólya, állapot: {live.status}")


def add_flyway_markers(meta, scale, height_scale):
    font_size = scale.size / 70
    for flyway in ("western", "eastern"):
        for waypoint in meta["flyways"][flyway]:
            x, y = scale.project(waypoint["latitude"], waypoint["longitude"])
            if not scale.contains(x, y):
                continue
            curve = bpy.data.curves.new(f"MB_{waypoint['name']}", "FONT")
            curve.body = waypoint["name"]
            curve.size = font_size
            curve.align_x = "CENTER"
            label = new_object(f"MB_{waypoint['name']}", curve)
            label.location = (x, y, height_scale * 3000 + font_size)
            label.data.materials.append(make_material(f"MB_Label_{waypoint['name']}", (1.0, 0.85, 0.2), emission=(1.0, 0.8, 0.2)))
            if hasattr(label, "visible_shadow"):
                label.visible_shadow = False


def add_camera_and_light(scale, top_down=False):
    camera_data = bpy.data.cameras.new("MB_Camera")
    camera_data.clip_start = scale.size / 10000
    camera_data.clip_end = scale.size * 20
    camera = new_object("MB_Camera", camera_data)
    if top_down:
        render = bpy.context.scene.render
        camera_data.type = "ORTHO"
        camera_data.ortho_scale = top_down_scale(scale.width, scale.depth, render.resolution_x / render.resolution_y)
        camera.location = ((scale.min_x + scale.max_x) / 2, (scale.min_y + scale.max_y) / 2, scale.size * 2)
    else:
        target = bpy.data.objects.new("MB_CameraTarget", None)
        bpy.context.scene.collection.objects.link(target)
        camera_data.lens = 32
        camera.location = (0.0, -scale.depth * 0.95, scale.size * 0.62)
        constraint = camera.constraints.new("TRACK_TO")
        constraint.target = target
    bpy.context.scene.camera = camera

    sun = new_object("MB_Sun", bpy.data.lights.new("MB_Sun", "SUN"))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))

    world = bpy.context.scene.world or bpy.data.worlds.new("MB_World")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background:
        background.inputs["Color"].default_value = (0.55, 0.7, 0.9, 1.0)
        background.inputs["Strength"].default_value = 0.8


def configure_render(args):
    scene = bpy.context.scene
    engines = bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys()
    scene.render.engine = {
        "eevee": "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE",
        "workbench": "BLENDER_WORKBENCH",
        "cycles": "CYCLES",
    }[args.engine]
    if args.engine == "workbench":
        scene.display.shading.color_type = "MATERIAL"
    width, height = (int(v) for v in args.resolution.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.frame_start, scene.frame_end = 1, args.frames


def configure_viewport(scale, clip_start=None, clip_end=None):
    screen = getattr(bpy.context, "screen", None)
    if bpy.app.background or screen is None:
        return
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.clip_start = clip_start or scale.size / 10000
            space.clip_end = clip_end or scale.size * 20
            try:
                space.shading.type = "MATERIAL"
            except TypeError:
                space.shading.type = "SOLID"
            space.region_3d.view_perspective = "CAMERA"


def render_outputs(args):
    scene = bpy.context.scene
    if args.still:
        args.still.parent.mkdir(parents=True, exist_ok=True)
        scene.frame_set(args.frames)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(args.still)
        bpy.ops.render.render(write_still=True)
        log(f"kép mentve: {args.still}")
    if args.render:
        args.render.parent.mkdir(parents=True, exist_ok=True)
        settings = scene.render.image_settings
        if hasattr(settings, "media_type"):
            settings.media_type = "VIDEO"
        settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.filepath = str(args.render)
        bpy.ops.render.render(animation=True)
        log(f"videó mentve: {args.render}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(sys.argv)
    args.cache = args.cache.resolve()
    cache = json.loads(args.cache.read_text(encoding="utf-8"))
    meta = cache["MetaData"]
    prediction, flight, journey = cache.get("Prediction"), cache.get("Flight"), cache.get("Journey")
    if journey:
        args.vertical_exaggeration = 1.0
        args.speed = args.speed or JOURNEY_SPEED
        args.fps = JOURNEY_FPS
        args.frames = args.frames or 2
    elif flight:
        args.speed = args.speed or 1.0
        seconds = len(flight["positions"][0])
        args.start = float(min(max(args.start, 0.0), seconds - 2))
        args.vertical_exaggeration = 1.0
        args.frames = args.frames or int((seconds - 1 - args.start) * args.fps / args.speed) + 1
    elif prediction:
        first_day, last_day = playback_window(prediction, args.from_date, args.to_date)
        args.frames = args.frames or int(round((last_day - first_day) * args.frames_per_day)) + 1
    else:
        raise SystemExit(f"A {args.cache.name} nem tartalmaz jóslatot, repülést vagy vándorlást – futtasd: "
                         "python -m movingbirds predict / fly / journey")
    scale = SceneScale(meta, args)
    log(f"{meta['mode']} adatok {meta['time_window']['start']} – {meta['time_window']['end']}, "
        f"kiterjedés: {scale.width:.0f} × {scale.depth:.0f} egység")

    reset_scene()
    configure_render(args)

    terrain_path = args.terrain.resolve() if args.terrain else (
        args.cache.parent / meta["terrain"]["file"] if meta.get("terrain") else None)
    image = load_heightmap(terrain_path) if terrain_path and terrain_path.exists() else None
    if image is None:
        log("Nincs domborzati GeoTIFF – sík terepet használok")
    height_group = build_height_group(image, scale)
    shape = meta["terrain"]["shape"] if meta.get("terrain") else (64, 64)
    max_elevation = meta["terrain"]["max_elevation_m"] if meta.get("terrain") else 1.0

    if journey:
        landscape = make_landscape_material(max_elevation)
        build_terrain(height_group, scale, shape, max_elevation, landscape)
        if image is not None:
            build_far_ground(height_group, scale, landscape)
        live, ground = build_journey_scene(meta, journey, height_group, image, scale, args)
        configure_viewport(scale, clip_start=0.5, clip_end=HAZE_DISTANCE_M * 8)
        start = (journey["start"]["x"], journey["start"]["y"])
        if bpy.app.background:
            if args.journey_goal:
                run_journey_headless(live, args)
        else:
            register_journey_ui(live, journey)
            show_start_view(start, ground)
            live.start()
            if args.journey_goal:
                live.choose(args.journey_goal, seed=args.seed)
            bpy.app.timers.register(live_timer, first_interval=0.2, persistent=True)
    elif flight:
        landscape = make_landscape_material(max_elevation)
        build_terrain(height_group, scale, shape, max_elevation, landscape)
        if image is not None:
            build_far_ground(height_group, scale, landscape)
        build_flight_scene(meta, flight, height_group, scale, args)
        configure_viewport(scale, clip_start=0.5, clip_end=HAZE_DISTANCE_M * 8)
    else:
        build_terrain(height_group, scale, shape, max_elevation)
        flight_path = args.cache.parent / "flight_cache.json"
        flight_meta = json.loads(flight_path.read_text(encoding="utf-8")) if flight_path.exists() else None
        build_prediction_scene(prediction, height_group, scale, args, first_day, last_day, flight_meta)
        add_flyway_markers(meta, scale, scale.z_scale)
        add_camera_and_light(scale, top_down=True)
        configure_viewport(scale)

    if args.render or args.still:
        render_outputs(args)
    if not journey:
        bpy.context.scene.frame_set(1)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()))
        log(f"jelenet mentve: {args.save}")


if __name__ == "__main__":
    main()
