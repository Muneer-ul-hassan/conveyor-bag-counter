"""Conveyor Bag Counter reel (29 Dec 2026, subject changed from PPE).
Source: Pexels 6444196 coffee-bag packing line (1920x1080), segment
1.5-13.5s natural speed played once, no loop, frames inspected first:
bags spaced, move toward camera, foreground bag passes every ~4s.
Detection: YOLO-World existing yolov8s-world.pt, prompt 'white package
bag', belt filter + dedupe (src/counter.py). Count: unique bag centre
crossing the counting line. Layout: footage horizontal full width
zoomed out, no crop; title upar, dashboard neeche x80-820, saara text
safe zone x60-900/y240-1500, counter crop nahi. Dashboard = boxes."""
import asyncio, json, os, subprocess, sys
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
ROOT = os.path.expanduser('~/workspace/cv-projects/conveyor-counter')
sys.path.insert(0, f'{ROOT}/src')
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from counter import LineCounter, filter_boxes, COUNT_LINE_X

SRC = f'{ROOT}/assets/source_conveyor.mp4'
OUT = f'{ROOT}/output'
MODEL = os.path.expanduser('~/workspace/cv-projects/store-shelf-scanner/yolov8s-world.pt')
BED = os.path.expanduser('~/workspace/cv-projects/checkout-queue-alert/output/_bed_user.wav')
W, H, FPS = 1080, 1920, 30
START, DUR = 1.5, 12.0
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FW, FH, FY = 1080, 608, 545
SC = FW / 1920.0
GREEN, RED, AMBER = (60, 220, 110), (255, 60, 60), (255, 190, 40)

def font(s): return ImageFont.truetype(FONT, s)
def text(d, xy, s, size, fill=(255, 255, 255), anchor='la'):
    d.text(xy, s, font=font(size), fill=fill, anchor=anchor,
           stroke_width=3, stroke_fill=(0, 0, 0))

cap = cv2.VideoCapture(SRC)
sfps = cap.get(cv2.CAP_PROP_FPS)
frames = []
cap.set(cv2.CAP_PROP_POS_MSEC, START * 1000)
while len(frames) < int(DUR * sfps):
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()
print('src fps', sfps, 'frames', len(frames), flush=True)

cache = f'{OUT}/detections.json'
if os.path.exists(cache):
    dets = {int(k): v for k, v in json.load(open(cache)).items()}
    print('loaded detections', len(dets), flush=True)
else:
    from ultralytics import YOLOWorld
    model = YOLOWorld(MODEL)
    model.set_classes(['white package bag', 'coffee bag'])
    dets = {}
    for i in range(0, len(frames), 3):
        r = model.predict(frames[i], imgsz=1280, conf=0.08, verbose=False)[0]
        cand = [(float(s), [float(v) for v in b])
                for b, s in zip(r.boxes.xyxy, r.boxes.conf)]
        keep = filter_boxes(cand)
        dets[i] = [{'box': b, 'conf': round(s, 2)} for s, b in keep]
        print(f"{START + i/sfps:.1f}s", len(keep), flush=True)
    json.dump({str(k): v for k, v in dets.items()}, open(cache, 'w'), indent=1)

# run counter over sampled detections, record count + flash times
counter = LineCounter()
state = {}   # sampled frame idx -> (count, [(tid, box)], flash_until_t)
flash_until = -1.0
for k in sorted(dets):
    t = k / sfps
    out = counter.update([d['box'] for d in dets[k]])
    if any(j for _, _, j in out):
        flash_until = t + 0.9
        print('COUNT', counter.count, 'at reel t', round(t, 2), flush=True)
    state[k] = (counter.count, [(tid, box) for tid, box, _ in out], flash_until)
metrics = {'source': 'Pexels 6444196 1920x1080 segment 1.5-13.5s once, no loop',
           'bags_counted': counter.count,
           'count_line_x': COUNT_LINE_X, 'duration_s': DUR}
json.dump(metrics, open(f'{OUT}/metrics.json', 'w'), indent=1)
print(metrics, flush=True)

keys = sorted(state)
total = int(FPS * DUR)
writer = cv2.VideoWriter(f'{OUT}/_silent.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
cover, check = None, {}
for i in range(total):
    t = i / FPS
    fi = min(int(t * sfps), len(frames) - 1)
    f = frames[fi]
    dk = max([k for k in keys if k <= fi], default=0)
    count, tracked, flash = state[dk]
    bg = cv2.GaussianBlur(cv2.resize(f, (W, H)), (61, 61), 0)
    bg = (bg * 0.35).astype(np.uint8)
    canvas = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    full = Image.fromarray(cv2.cvtColor(
        cv2.resize(f, (FW, FH), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    canvas.paste(full, (0, FY))
    d = ImageDraw.Draw(canvas, 'RGBA')
    d.rectangle([0, FY, W, FY + 4], fill=RED)
    d.rectangle([0, FY + FH - 4, W, FY + FH], fill=RED)
    # counting line on footage
    lx = COUNT_LINE_X * SC
    d.line([lx, FY + 30, lx, FY + FH - 30], fill=AMBER + (220,), width=5)
    text(d, (80, 258), 'COUNT EVERY BAG.', 62, fill=(255, 70, 70))
    text(d, (80, 334), 'CAMERA DOES IT.', 62)
    chip = f'BAG COUNTED: {count}' if t <= flash else 'COUNTING BAGS LIVE...'
    d.rounded_rectangle([80, 418, 820, 486], 18,
                        fill=GREEN if t <= flash else AMBER)
    text(d, (450, 452), chip, 38, fill=(10, 10, 10), anchor='mm')
    for j, (tid, b) in enumerate(tracked):
        x1, y1 = b[0] * SC, FY + b[1] * SC
        x2, y2 = min(b[2] * SC, 1076), FY + min(b[3] * SC, FH - 6)
        d.rectangle([x1, y1, x2, y2], outline=GREEN, width=5)
        label = 'BAG'
        lx2 = max(80, min(820 - 220, x1))
        ly = max(FY + 14, y1 + 10)
        d.rounded_rectangle([lx2, ly, lx2 + 220, ly + 54], 12,
                            fill=(10, 14, 20, 230), outline=GREEN, width=3)
        text(d, (lx2 + 110, ly + 27), label, 32, fill=GREEN, anchor='mm')
    d.rounded_rectangle([80, 1190, 820, 1485], 24, fill=(10, 14, 20, 225),
                        outline=RED, width=3)
    text(d, (115, 1222), 'BAGS COUNTED', 44, fill=(255, 90, 90))
    text(d, (775, 1214), str(count), 62, fill=(255, 90, 90), anchor='ra')
    text(d, (115, 1298), 'COUNT LINE', 42, fill=GREEN)
    text(d, (775, 1298), 'ACTIVE', 46, fill=GREEN, anchor='ra')
    text(d, (115, 1368), 'MANUAL TALLY', 44, fill=(200, 210, 220))
    text(d, (775, 1368), 'ZERO', 46, fill=(255, 255, 255), anchor='ra')
    text(d, (115, 1438), 'For packing lines  •  Muneer Ul Hassan', 29,
         fill=(200, 210, 220))
    if i == int(FPS * 6):
        cover = canvas.copy()
    for sec in (1, 4, 7, 10):
        if i == int(FPS * sec):
            check[sec] = canvas.copy()
    writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
writer.release()
cover.save(f'{OUT}/conveyor_cover.jpg', quality=92)
tile = Image.new('RGB', (1080, 480), (0, 0, 0))
for j, sec in enumerate((1, 4, 7, 10)):
    tile.paste(check[sec].resize((270, 480)), (j * 270, 0))
tile.save(f'{OUT}/check_tile.jpg', quality=90)
sz = check[7].copy()
ImageDraw.Draw(sz).rectangle([60, 240, 900, 1500], outline=(0, 255, 0), width=6)
sz.save(f'{OUT}/safezone_check.jpg', quality=90)

VO = ("Wait. How many bags came off this line? Watch the camera count "
      "every single one. No manual tally. No missed bags. "
      "Just a live shift total.")
async def tts():
    import edge_tts, ssl, edge_tts.communicate as ec
    ec.SSL_CTX = ssl.create_default_context(cafile=os.environ.get('SSL_CERT_FILE'))
    await edge_tts.Communicate(VO, 'en-US-GuyNeural', rate='+8%', pitch='-8Hz',
        proxy=os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')
        ).save(f'{OUT}/_vo.mp3')
if not os.path.exists(f'{OUT}/_vo.mp3'):
    asyncio.run(tts())

subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f'{OUT}/_silent.mp4',
                '-i', f'{OUT}/_vo.mp3', '-stream_loop', '-1', '-i', BED,
                '-filter_complex',
                '[1:a]adelay=300|300,volume=1.05[vo];[2:a]volume=0.55[m];'
                '[vo][m]amix=inputs=2:duration=first:dropout_transition=0,'
                'loudnorm=I=-16:TP=-1.5:LRA=11[a]',
                '-map', '0:v', '-map', '[a]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-r', '30', '-b:v', '8M', '-c:a', 'aac', '-t', str(DUR),
                f'{OUT}/conveyor_counter_reel.mp4'], check=True)
print('done duration', DUR, 'count', counter.count)
