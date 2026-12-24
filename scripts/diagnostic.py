"""Diagnostic : isole la brique qui fait planter Python."""
import subprocess
import sys

YOLO = ("from ultralytics import YOLO; from ultralytics.utils import ASSETS; "
        "r = YOLO('yolo11s.pt').predict(str(ASSETS / 'bus.jpg'), device={d}, verbose=False)[0]; "
        "print('ok', len(r.boxes), 'detections')")

TESTS = {
    "1. Versions": "import sys, torch, numpy, cv2; print(sys.version.split()[0], '| torch', torch.__version__, '| numpy', numpy.__version__, '| cv2', cv2.__version__)",
    "2. GPU avec torch seul": "import torch; m = torch.nn.Conv2d(3, 64, 3).cuda(); y = m(torch.randn(4, 3, 640, 640, device='cuda')); torch.cuda.synchronize(); print('ok')",
    "3. YOLO sur processeur": YOLO.format(d="'cpu'"),
    "4. YOLO sur GPU": YOLO.format(d=0),
}

for nom, code in TESTS.items():
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-c", code],
                       capture_output=True, text=True, errors="replace")
    print(f"=== {nom} : code {r.returncode}")
    print(r.stdout.strip()[-300:])
    if r.returncode != 0:
        lignes = r.stderr.strip().splitlines()
        print("\n".join(lignes if len(lignes) <= 14 else lignes[:9] + ["..."] + lignes[-5:]))
