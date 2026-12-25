import json
import math
from collections import defaultdict

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon


IMAGE_SIZE = 224
METRES_PER_DEGREE = 11.13 * 10_000
STOP_OVERLAP = 0.5
SUCCESS_OVERLAP = 0.4
MIN_ALTITUDE, MAX_ALTITUDE = 40, 400
VIEW_PIXELS = np.float32([[0, 0], [223, 0], [223, 223], [0, 223]])


def full_trajectories(records):
    groups = defaultdict(dict)
    for record in records:
        route, round_id = record["route_index"].rsplit("_", 1)
        groups[record["map_name"], route][int(round_id)] = record

    for rounds in groups.values():
        if 1 not in rounds:
            continue
        first = rounds[1]
        parts = [first["instructions"]]
        corners = list(first["gt_path_corners"])
        attention = first["attention_list"]
        for number in range(2, first["last_round_idx"] + 1):
            if number not in rounds:
                continue
            current = rounds[number]
            parts.append(current["instructions"])
            corners.extend(current["gt_path_corners"])
            attention = current["attention_list"]

        if first["destination"]:
            destination = np.asarray(first["destination"])
            width = max(
                np.linalg.norm(destination[0] - destination[1]),
                np.linalg.norm(destination[2] - destination[1]),
                MIN_ALTITUDE / METRES_PER_DEGREE,
            )
            offsets = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
            corners.append(destination.mean(axis=0) + width / 2 * offsets)
        yield dict(first, instructions=" [SEP] ".join(parts), gt_path_corners=corners, attention_list=attention)


def image_point(gps, route):
    lat_ratio = route["lat_ratio"]
    x = round((gps[1] - route["gps_botm_left"][1]) / lat_ratio)
    y = round((route["gps_top_right"][0] - gps[0]) / lat_ratio)
    return int(x), int(y)


class ANDH:
    def __init__(self, root, split, full):
        with (root / "annotations" / f"{split}_data.json").open(encoding="utf-8") as stream:
            records = json.load(stream)
        self.routes = []
        self.training = split == "train"
        self.image_dir = root / "train_images"
        self.maps = {}
        self.fixations = {}
        for route in full_trajectories(records) if full else records:
            route["angle"] = round(route["angle"]) % 360
            route["gt_path_corners"] = np.asarray(route["gt_path_corners"], dtype=np.float64)
            route["dialog"] = route["instructions"] if full else " ".join(
                [*route["pre_dialogs"], route["instructions"]],
            )
            route["instr_id"] = f"{route['map_name']}__{route['route_index']}"
            self.routes.append(route)
        if not self.routes:
            raise ValueError(f"No AVDN routes in {split}")

    def batches(self, batch_size):
        if self.training:
            indices = np.random.permutation(len(self.routes))
            padding = (-len(indices)) % batch_size
            if padding:
                indices = np.concatenate((indices, np.resize(indices, padding)))
        else:
            indices = range(len(self.routes))
        for start in range(0, len(indices), batch_size):
            routes = [self.routes[i] for i in indices[start:start + batch_size]]
            self.prepare_maps(routes)
            yield routes

    def prepare_maps(self, routes):
        previous_maps, previous_fixations = self.maps, self.fixations
        self.maps, self.fixations = {}, {}
        for route in routes:
            name = route["map_name"]
            if name not in self.maps:
                if name not in previous_maps:
                    path = self.image_dir / f"{name}.tif"
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise OSError(f"Cannot read AVDN map {path}")
                    height, width = image.shape[:2]
                    size = (int(width * route["lng_ratio"] / route["lat_ratio"]), height)
                    previous_maps[name] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                self.maps[name] = previous_maps[name]

            key = route["instr_id"]
            if self.training and key not in self.fixations:
                if key not in previous_fixations:
                    mask = np.zeros(self.maps[name].shape[:2], dtype=np.uint8)
                    for gps, radius in route["attention_list"]:
                        cv2.circle(mask, image_point(gps, route), radius, 255, thickness=-1)
                    previous_fixations[key] = mask
                self.fixations[key] = previous_fixations[key]

    def observe(self, routes, corners):
        images, fixations = [], []
        size = (IMAGE_SIZE, IMAGE_SIZE)
        for route, view in zip(routes, corners):
            pixels = np.float32([image_point(point, route) for point in view])
            transform = cv2.getPerspectiveTransform(pixels, VIEW_PIXELS)
            images.append(cv2.warpPerspective(self.maps[route["map_name"]], transform, size))
            if self.training:
                mask = cv2.warpPerspective(self.fixations[route["instr_id"]], transform, size)
                fixations.append(mask.astype(np.float32) / 255.0)
        return np.stack(images), fixations


def view_overlap(corners, destination):
    footprint = MultiPoint(np.concatenate((corners, destination))).convex_hull.area
    if footprint == 0:
        return 0.0
    current = Polygon(corners).convex_hull
    goal = Polygon(destination).convex_hull
    return current.intersection(goal).area / footprint


def intersection_points(geometry):
    if geometry.geom_type in ("LineString", "Point"):
        return list(geometry.coords)
    if geometry.geom_type in ("MultiLineString", "MultiPoint", "GeometryCollection"):
        return [point for part in geometry.geoms for point in intersection_points(part)]
    return []


def teacher_target(route, corners, follow_path):
    path = route["gt_path_corners"]
    center = corners.mean(axis=0)
    centers = path.mean(axis=1)
    goal = centers[-1]
    overlap = view_overlap(corners, path[-1])

    closest = len(path) - 1
    nearest = np.linalg.norm(centers[closest] - center)
    for index in range(closest - 1, -1, -1):
        distance = np.linalg.norm(centers[index] - center)
        if distance + 1e-5 < nearest:
            closest, nearest = index, distance
    width = np.linalg.norm(path[closest, 0] - path[closest, 1]) * METRES_PER_DEGREE
    altitude = (width - MIN_ALTITUDE) / (MAX_ALTITUDE - MIN_ALTITUDE)
    if overlap > STOP_OVERLAP:
        return np.array([0, 0, altitude, overlap], dtype=np.float32)

    view = Polygon(corners)
    points = intersection_points(view.intersection(LineString(centers))) if follow_path and len(path) > 1 else []
    if not points:
        points = intersection_points(view.intersection(LineString([center, goal])))
    target = min(points, key=lambda point: np.linalg.norm(point - goal)) if points else center
    forward = (corners[0] + corners[1]) / 2 - center
    right = (corners[1] + corners[2]) / 2 - center
    basis = np.rint(1e5 * np.stack((right, forward), axis=1))
    offset = 1e5 * (target - center)
    try:
        motion = np.linalg.solve(basis, offset)
    except np.linalg.LinAlgError:
        motion = np.linalg.lstsq(basis, offset, rcond=None)[0]
    motion /= max(np.abs(motion).max(), 1.0)
    return np.array([*motion, altitude, overlap], dtype=np.float32)


def view_heading(corners):
    latitude, longitude = (corners[0] + corners[1]) / 2 - corners.mean(axis=0)
    if longitude:
        angle = math.atan(latitude / longitude) / 1.57 * 90
        if longitude < 0:
            angle += 180
    else:
        angle = 90 if latitude > 0 else 270
    return round((450 - angle) % 360) % 360


def within_map(corners, route):
    return np.all(corners > route["gps_botm_left"]) and np.all(corners < route["gps_top_right"])


def execute_action(route, corners, heading, motion, altitude):
    angle = round((math.atan2(motion[0], motion[1]) / (2 * 3.14159) + 1) % 1 * 360)
    actual_heading = view_heading(corners)
    if abs(heading - actual_heading) > 2:
        angle += heading

    width = np.linalg.norm(corners[0] - corners[1])
    distance = np.linalg.norm(motion) * width / 2
    altitude = round(altitude * (MAX_ALTITUDE - MIN_ALTITUDE)) + MIN_ALTITUDE
    scale = (altitude / METRES_PER_DEGREE - width) / 2
    previous_edge = corners - np.roll(corners, 1, axis=0)
    next_edge = corners - np.roll(corners, -1, axis=0)
    zoomed = corners + scale * (
        previous_edge / np.linalg.norm(previous_edge, axis=1, keepdims=True)
        + next_edge / np.linalg.norm(next_edge, axis=1, keepdims=True)
    )
    if not within_map(zoomed, route):
        return corners, actual_heading

    radians = -angle / 180 * 3.14159
    cosine, sine = math.cos(radians), math.sin(radians)
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    center = zoomed.mean(axis=0)
    rotated = center + (zoomed - center) @ rotation.T
    if not within_map(rotated, route):
        return zoomed, actual_heading

    forward_edges = rotated[[0, 1]] - rotated[[3, 2]]
    forward_edges /= np.linalg.norm(forward_edges, axis=1, keepdims=True)
    moved = rotated + distance * forward_edges[[0, 1, 1, 0]]
    return (moved if within_map(moved, route) else rotated), (actual_heading + angle) % 360


def trajectory_scores(route, path):
    target = route["gt_path_corners"][-1]
    final = path[-1][0]
    target_center = target.mean(axis=0)
    positions = np.array([corners.mean(axis=0) for corners, _ in path])
    shortest = np.linalg.norm(target_center - positions[0]) * METRES_PER_DEGREE
    travelled = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum() * METRES_PER_DEGREE
    goal_distance = np.linalg.norm(target_center - positions[-1]) * METRES_PER_DEGREE
    success = (
        view_overlap(final, target) >= SUCCESS_OVERLAP
        and Polygon(final).contains(Point(target_center))
        and Polygon(target).contains(Point(positions[-1]))
    )
    spl = float(success) * shortest / max(shortest, travelled, 0.01)
    return 100.0 * spl, 100.0 * float(success), shortest - goal_distance
