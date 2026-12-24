import argparse
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).parent / '.cache'))
import cv2 as cv
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from recognizer import Classifier, Motion, ROOT

TITLE = 'Abdullokh'


def make_title():
    for name in ('/System/Library/Fonts/Supplemental/Arial.ttf', 'arial.ttf', 'DejaVuSans.ttf'):
        try:
            font = ImageFont.truetype(name, 32)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default(size=32)
    mask = Image.new('RGBA', (int(font.getlength(TITLE)) + 14, 52))
    ImageDraw.Draw(mask).text((3, 1), TITLE, font=font, fill='white',
                              stroke_width=2, stroke_fill='black')
    return np.array(mask)


def draw(frame, title, letter, fps):
    h, w = title.shape[:2]
    roi = frame[12:12+h, 17:17+w]
    alpha = title[:, :, 3:] / 255.0
    roi[:] = roi * (1-alpha) + title[:, :, :3] * alpha
    for label, pos, size, thickness in (
        (f'FPS: {fps:.0f}', (21, 85), .72, 2),
        (letter, (frame.shape[1]-120, 111), 3.5, 6),
    ):
        if label:
            cv.putText(frame, label, pos, cv.FONT_HERSHEY_SIMPLEX, size,
                       (0, 0, 0), thickness+4, cv.LINE_AA)
            cv.putText(frame, label, pos, cv.FONT_HERSHEY_SIMPLEX, size,
                       (255, 255, 255), thickness, cv.LINE_AA)


def run(camera=0, record=False):
    model = Classifier()
    motion = Motion()
    recent = deque(maxlen=5)
    samples = deque(maxlen=12)
    times = deque(maxlen=20)
    title = make_title()
    cap = cv.VideoCapture(camera)
    writer = None
    try:
        for _ in range(10):
            if cap.isOpened():
                break
            time.sleep(1.5)
            cap.open(camera)
        if not cap.isOpened():
            raise RuntimeError('Allow camera access in System Settings and restart.')
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        cv.namedWindow('Camera', cv.WINDOW_NORMAL)
        cv.resizeWindow('Camera', 1120, 630)
        detector = mp.solutions.hands.Hands
        with detector(max_num_hands=1, min_detection_confidence=.40,
                      min_tracking_confidence=.45) as hands, \
             detector(max_num_hands=1, min_detection_confidence=.25,
                      min_tracking_confidence=.35) as retry:
            padded = False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                # A wider view can recover tightly framed fists and curled fingers.
                for use_border in (padded, not padded):
                    border = round(h*.14) if use_border else 0
                    view = cv.copyMakeBorder(rgb,border,border,border,border,
                                             cv.BORDER_REPLICATE) if border else rgb
                    result = (retry if border else hands).process(view)
                    if result.multi_hand_landmarks:
                        padded = use_border
                        break
                else:
                    padded = False
                now = time.monotonic()
                letter = ''
                if result.multi_hand_landmarks:
                    p = np.array([[v.x*(w+2*border)-border, v.y*(h+2*border)-border, v.z*(w+2*border)]
                                  for v in result.multi_hand_landmarks[0].landmark])
                    xy = np.int32(p[:, :2])
                    for i, j in mp.solutions.hands.HAND_CONNECTIONS:
                        cv.line(frame, xy[i], xy[j], (183, 233, 76), 2, cv.LINE_AA)
                    for x, y in xy:
                        cv.circle(frame, (x, y), 5, (34, 24, 16), -1, cv.LINE_AA)
                        cv.circle(frame, (x, y), 3, (249, 248, 241), -1, cv.LINE_AA)
                    samples.append(p)
                    raw = model.predict(p)
                    recent.append(raw)
                    dynamic = motion.update(p, raw, now)
                    if dynamic and motion.confidence > .50:
                        letter = dynamic
                    elif raw != '?' and recent.count(raw) >= 3:
                        letter = raw
                else:
                    recent.clear()
                    samples.clear()
                    motion = Motion()
                times.append(now)
                fps = (len(times)-1) / max(now-times[0], 1e-6)
                draw(frame, title, letter, fps)
                if record:
                    if writer is None:
                        path = ROOT / time.strftime('HandABC_%Y%m%d_%H%M%S.mp4')
                        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*'mp4v'), 20, (w,h))
                        if not writer.isOpened():
                            raise RuntimeError('Cannot save MP4')
                        start, count = now, 0
                    while count <= round((now-start)*20):
                        writer.write(frame)
                        count += 1
                cv.imshow('Camera', frame)
                key = cv.waitKey(1) & 255
                if key == 27 or cv.getWindowProperty('Camera', cv.WND_PROP_VISIBLE) < 1:
                    break
                if 65 <= key <= 90 or 97 <= key <= 122:
                    label = chr(key).upper()
                    if label not in 'JZ' and len(samples) == samples.maxlen:
                        model.learn(label, list(samples))
                        recent.clear()
                        print('Saved hand pose:', label, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    run(args.camera, args.record)
