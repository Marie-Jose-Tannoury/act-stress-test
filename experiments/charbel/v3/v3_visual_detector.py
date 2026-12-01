"""Camera-only red cube detection and displacement pilot."""

import cv2
import numpy as np


def locate_cube(rgb_image, min_area=20):
    """Return (x, y, area) in pixels, or None if not visible."""

    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

    # Red wraps around the HSV hue scale.
    low_red = cv2.inRange(
        hsv, (0, 90, 50), (12, 255, 255)
    )
    high_red = cv2.inRange(
        hsv, (170, 90, 50), (179, 255, 255)
    )

    mask = low_red | high_red

    # Remove isolated noisy pixels.
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find connected red regions.
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)

    candidates = [
        i for i in range(1, count)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]

    if not candidates:
        return None

    best = max(
        candidates,
        key=lambda i: stats[i, cv2.CC_STAT_AREA]
    )

    x, y = centers[best]
    area = int(stats[best, cv2.CC_STAT_AREA])

    return (float(x), float(y), area)


class CubeMotionDetector:
    """Pilot detector: flag large consecutive-frame centroid jumps."""

    def __init__(self, threshold_px=12):
        self.threshold_px = threshold_px
        self.previous = None

    def update(self, rgb_image):
        cube = locate_cube(rgb_image)

        displacement = None
        event = False

        if cube is not None and self.previous is not None:
            displacement = float(np.linalg.norm(
                np.array(cube[:2]) -
                np.array(self.previous[:2])
            ))
            event = displacement >= self.threshold_px

        # Missing detections break the track to prevent
        # interpreting reappearance as an immediate jump.
        self.previous = cube

        return {
            "cube": cube,
            "displacement_px": displacement,
            "event": event,
        }
