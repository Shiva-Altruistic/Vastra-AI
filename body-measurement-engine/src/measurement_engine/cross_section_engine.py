from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class CrossSection:
    offset: float
    perimeter: float
    area: float
    width: float
    depth: float
    centroid: np.ndarray
    points: np.ndarray


def _plane_basis(normal):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)

    reference = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, reference)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    return normal, u, v


def _polygon_metrics(points, origin, u, v):
    points = np.asarray(points, dtype=float)

    if len(points) < 4:
        return None

    # Remove duplicated closing point before calculating polygon metrics.
    if np.linalg.norm(points[0] - points[-1]) < 1e-7:
        points = points[:-1]

    if len(points) < 3:
        return None

    # Require a closed contour.
    closed_points = np.vstack([points, points[0]])
    perimeter = float(
        np.linalg.norm(np.diff(closed_points, axis=0), axis=1).sum()
    )

    relative = points - origin
    x = relative @ u
    y = relative @ v

    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_area = 0.5 * np.sum(cross)
    area = abs(float(signed_area))

    if area < 1e-10 or perimeter < 1e-8:
        return None

    # Polygon centroid in the 2D plane.
    factor = 1.0 / (6.0 * signed_area)
    cx = factor * np.sum((x + np.roll(x, -1)) * cross)
    cy = factor * np.sum((y + np.roll(y, -1)) * cross)

    centroid = origin + cx * u + cy * v

    return {
        "perimeter": perimeter,
        "area": area,
        "width": float(np.ptp(x)),
        "depth": float(np.ptp(y)),
        "centroid": centroid,
        "points": points,
    }


def extract_cross_sections(mesh, plane_origin, plane_normal, offset=0.0):
    """
    Extract all closed contours where a triangle mesh intersects a plane.

    Parameters
    ----------
    mesh:
        A trimesh.Trimesh object.
    plane_origin:
        A 3D point on the slicing plane.
    plane_normal:
        Normal vector defining the slicing plane.
    offset:
        Caller-defined plane offset, retained in the output.
    """
    origin = np.asarray(plane_origin, dtype=float)
    normal, u, v = _plane_basis(plane_normal)

    section = mesh.section(
        plane_origin=origin,
        plane_normal=normal,
    )

    if section is None:
        return []

    results = []

    for path in section.discrete:
        points = np.asarray(path, dtype=float)

        # Trimesh may return open paths at mesh boundaries.
        if len(points) < 4:
            continue

        if np.linalg.norm(points[0] - points[-1]) > 1e-5:
            continue

        metrics = _polygon_metrics(points, origin, u, v)

        if metrics is None:
            continue

        results.append(
            CrossSection(
                offset=float(offset),
                perimeter=metrics["perimeter"],
                area=metrics["area"],
                width=metrics["width"],
                depth=metrics["depth"],
                centroid=metrics["centroid"],
                points=metrics["points"],
            )
        )

    return sorted(results, key=lambda item: item.area, reverse=True)


def scan_parallel_sections(mesh, origin, normal, offsets):
    """
    Scan parallel planes. Offsets are expressed in mesh coordinate units.
    """
    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)

    results = []

    for offset in offsets:
        plane_origin = origin + normal * float(offset)

        sections = extract_cross_sections(
            mesh=mesh,
            plane_origin=plane_origin,
            plane_normal=normal,
            offset=offset,
        )

        results.append({
            "offset": float(offset),
            "sections": sections,
        })

    return results
