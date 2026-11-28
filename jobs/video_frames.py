import cv2, sys, os
# usage: python video_frames.py <video.mp4> <out_name> <frame1> <frame2> ...
video, name, frames = sys.argv[1], sys.argv[2], [int(f) for f in sys.argv[3:]]
out = os.path.expanduser('~/act_figures_out/frames'); os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture(video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
imgs = []
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(f, n - 1)); ok, img = cap.read()
    if not ok: print('could not read frame', f); continue
    cv2.imwrite(f'{out}/{name}_t{f}.png', img); imgs.append(img)
if imgs: cv2.imwrite(f'{out}/{name}_strip.png', cv2.hconcat(imgs))
print(f'{len(imgs)} frames from {n} total ->', out)
