"""Conveyor bag counter core logic.

Detection: YOLO-World (existing yolov8s-world.pt, text prompt
'white package bag') on the belt region. Counting: a bag is counted
once when its box centre crosses the counting line left-to-right.
Tracks are matched by nearest centre between sampled frames.
Honest limit: demo tuned on this packing-line footage; production
version is trained/calibrated on the buyer's own line camera.
"""

COUNT_LINE_X = 1150  # source-frame x of the counting line


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area - inter + 1e-6)


def filter_boxes(candidates):
    """candidates: [(conf, [x1,y1,x2,y2])] -> deduped belt bags, left to right."""
    cand = [(s, b) for s, b in candidates
            if b[3] > 650 and (b[2] - b[0]) > 150 and (b[3] - b[1]) > 280]
    cand.sort(key=lambda z: -z[0])
    keep = []
    for s, b in cand:
        if all(iou(b, k) < 0.45 for _, k in keep):
            keep.append((s, b))
    keep.sort(key=lambda z: z[1][0])
    return keep


class LineCounter:
    """Counts unique bags crossing COUNT_LINE_X left-to-right."""

    def __init__(self, line_x=COUNT_LINE_X, max_jump=260):
        self.line_x = line_x
        self.max_jump = max_jump
        self.tracks = {}   # id -> last centre x
        self.counted = set()
        self.next_id = 1
        self.count = 0

    def update(self, boxes):
        """boxes: [[x1,y1,x2,y2], ...] -> [(track_id, box, just_counted)]"""
        # prune bags that have exited past the line
        self.tracks = {tid: cx for tid, cx in self.tracks.items()
                       if cx < self.line_x + 520}
        centres = [((b[0] + b[2]) / 2.0, b) for b in boxes]
        used, out = set(), []
        for cx, box in centres:
            best, best_d = None, self.max_jump
            for tid, last_cx in self.tracks.items():
                if tid in used:
                    continue
                d = abs(cx - last_cx)
                if cx < last_cx - 60:   # bags only move forward
                    continue
                if d < best_d:
                    best, best_d = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = cx
            just = (self.tracks[best] < self.line_x <= cx
                    and best not in self.counted)
            if just:
                self.counted.add(best)
                self.count += 1
            self.tracks[best] = cx
            used.add(best)
            out.append((best, box, just))
        # drop tracks not seen this frame (exited / merged)
        self.tracks = {tid: cx for tid, cx in self.tracks.items()
                       if tid in used}
        return out
