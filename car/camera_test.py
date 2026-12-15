import cv2, glob, numpy as np
from car_config import CAM_CENTER_X
from preprocessing import CROP_TOP

x0 = CAM_CENTER_X - 480
for f in sorted(glob.glob('ec*_59.jpg') + glob.glob('wb*_59.jpg')):
    g = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g[:, x0:x0 + 960], (160, 120), interpolation=cv2.INTER_AREA)[CROP_TOP:, :]
    cv2.imwrite(f.replace('.jpg', '_gray.png'), s)
    print(f, 'mean', round(float(s.mean()), 1),
          'p5', int(np.percentile(s, 5)), 'p95', int(np.percentile(s, 95)))