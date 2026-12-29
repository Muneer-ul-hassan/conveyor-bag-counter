# Conveyor Bag Counter

Camera-only production counting for packing lines. A bag is counted once
when it crosses the counting line; dashboard shows the live shift total.
No manual tally, no missed bags at shift end.

**Buyer:** food/packing factories, cement/fertiliser/flour sack lines,
3PL parcel lines (UK first). Problem: manual tally sheets are wrong,
shift totals disputed, nobody knows live output.

**Demo:** Pexels free-licence coffee-bag packing line
(https://www.pexels.com/video/6444196/), segment 1.5–13.5s played once
at natural speed, no loop. Bags counted in the reel: see
`output/metrics.json`.

**How it works**
- Detection: YOLO-World (`yolov8s-world.pt`, existing weights reused),
  text prompt "white package bag", belt-region filter + dedupe
  (`src/counter.py: filter_boxes`).
- Counting: nearest-centre tracking, unique bag counted once when its
  centre crosses the counting line (`src/counter.py: LineCounter`).
- Reel builder: `demo/reel_builder.py` (1080x1920, horizontal footage
  full width, dashboard inside safe zone x60–900 / y240–1500).

**Run**
```bash
python3 demo/reel_builder.py
python3 -m pytest tests -q   # or run the 3 test functions directly
```

**Honest limits**
- Demo detection is tuned on this footage (white bags, fixed camera).
  Production version is trained/calibrated on the buyer's own line:
  bag colour/size, camera angle, counting-line position.
- Bags far up the line are not boxed until they reach the counting
  zone — that is the product logic, one count per bag at the line.
- Occluded or stacked bags can be missed; a top-down camera fixes most
  of that in deployment.
