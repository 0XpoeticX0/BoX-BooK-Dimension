"""
Build the complete, syntax-verified Objectron Colab notebook programmatically.
Run: python notebooks/build_notebook.py
Output: notebooks/Objectron_BoxDim_Complete.ipynb
"""
import ast
import json
from pathlib import Path


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code(source: str) -> dict:
    # Verify Python syntax at build time so no cell can ever have a SyntaxError
    ast.parse(source)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }


cells = [
md("""# Objectron 3D Box Measurement — Complete Training & Evaluation Pipeline
## Project 3: Box Dimensioning for Volumetric-Weight Billing (F1–F6, A1–A7)

- **Model:** Pretrained `MobileNetV3-Large` → 8-corner 2D keypoint + confidence + category regressor
- **Dataset:** Google Objectron (`cereal_box` & `book`, 300 train+val / 100 untouched test videos)
- **Budget:** Strictly ≤ 1 GPU-hour (`GEMINI.md` Rule 3)
- **Checkpointing:** Atomic per-epoch + intra-epoch saves to Google Drive with MD5 verification & auto-resume

> **Quick-Start / Auto-Resume:** Set **Runtime → Change runtime type → T4 GPU**, then click **Runtime → Run all**.
"""),

code("""# ============================================================
# CELL 0 — RESOURCE INSPECTION (RUN FIRST)
# ============================================================
import subprocess, os, platform, shutil, json, time

print('=' * 60)
print('COLAB RESOURCE INSPECTION REPORT')
print('=' * 60)
print(f'Python      : {platform.python_version()}')

try:
    r = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=10)
    if r.returncode == 0 and r.stdout.strip():
        for line in r.stdout.strip().split('\\n'):
            p = [x.strip() for x in line.split(',')]
            if len(p) >= 4:
                print(f'GPU         : {p[0]}')
                print(f'VRAM Total  : {int(p[1])/1024:.1f} GB')
                print(f'VRAM Free   : {int(p[2])/1024:.1f} GB')
                print(f'Driver      : {p[3]}')
    else:
        print('GPU         : NOT DETECTED — Runtime -> Change runtime type -> GPU')
except Exception as e:
    print(f'GPU error   : {e}')

try:
    import psutil
    vm = psutil.virtual_memory()
    print(f'RAM Total   : {vm.total/1e9:.1f} GB')
    print(f'RAM Free    : {vm.available/1e9:.1f} GB')
except Exception:
    pass

du = shutil.disk_usage('/')
print(f'Disk Total  : {du.total/1e9:.1f} GB')
print(f'Disk Free   : {du.free/1e9:.1f} GB')

try:
    import torch
    print(f'PyTorch     : {torch.__version__}')
    print(f'CUDA avail  : {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA device : {torch.cuda.get_device_name(0)}')
        print(f'VRAM (torch): {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB')
except ImportError:
    print('PyTorch not available')

print('=' * 60)
print('Compute Units cannot be queried programmatically.')
print('Check Runtime -> View resources for current quota & session limit.')
print('Mandatory training budget: <= 1.0 GPU-hour (GEMINI.md Rule 3).')
print('=' * 60)
"""),

code("""# ============================================================
# CELL 1 — ENVIRONMENT SETUP (fast, idempotent, zero ABI clash)
# ============================================================
import importlib, os, subprocess, sys

def ensure_pkg(import_name, pip_name=None):
    try:
        importlib.import_module(import_name)
        return
    except ImportError:
        pkg = pip_name or import_name
        print(f'Installing {pkg}...')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

# Keep Colab's preinstalled torch/torchvision/opencv/numpy/scipy intact
ensure_pkg('grpc_tools', 'grpcio-tools')
ensure_pkg('onnx', 'onnx')
ensure_pkg('onnxruntime', 'onnxruntime')
ensure_pkg('onnxscript', 'onnxscript')
ensure_pkg('google.protobuf', 'protobuf')

# Clone official Google Objectron repo & compile the 3 required .proto schemas
OBJECTRON_DIR = '/content/Objectron'
SCHEMA_DIR = f'{OBJECTRON_DIR}/objectron/schema'

if not os.path.exists(OBJECTRON_DIR):
    print('Cloning Google Objectron repo...')
    subprocess.check_call([
        'git', 'clone', '--depth', '1',
        'https://github.com/google-research-datasets/Objectron.git',
        OBJECTRON_DIR
    ])

proto_targets = [
    f'{SCHEMA_DIR}/object.proto',
    f'{SCHEMA_DIR}/a_r_capture_metadata.proto',
    f'{SCHEMA_DIR}/annotation_data.proto',
]
subprocess.check_call([
    sys.executable, '-m', 'grpc_tools.protoc',
    f'-I{SCHEMA_DIR}',
    f'--python_out={SCHEMA_DIR}',
    *proto_targets,
])

for p in (OBJECTRON_DIR, SCHEMA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

# Verify compiled protobuf imports cleanly right away
import annotation_data_pb2 as _test_ap
import a_r_capture_metadata_pb2 as _test_ar
import object_pb2 as _test_obj
assert hasattr(_test_ap, 'Sequence'), 'Sequence message missing!'

import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Environment ready | Protobuf schemas verified | DEVICE = {DEVICE}')
if DEVICE == 'cpu':
    print('WARNING: Running on CPU! Switch to Runtime -> Change runtime type -> T4 GPU')
"""),

code("""# ============================================================
# CELL 2 — MOUNT GOOGLE DRIVE & CREATE PERSISTENT STRUCTURE
# ============================================================
from google.colab import drive
from pathlib import Path
import json, shutil, torch

drive.mount('/content/drive')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DRIVE_ROOT = Path('/content/drive/MyDrive/Objectron_Project')

SUBDIRS = [
    'dataset_manifest',
    'processed_data/frames',
    'processed_data/annotations',
    'checkpoints',
    'best_model',
    'exported_models',
    'training_logs',
    'training_configuration',
    'validation_results',
    'test_results',
    'visualizations',
    'notebooks',
    'reports',
    'recovery',
    'calibration',
]
for d in SUBDIRS:
    (DRIVE_ROOT / d).mkdir(parents=True, exist_ok=True)

LOCAL_ROOT = Path('/content/objectron_scratch')
(LOCAL_ROOT / 'data').mkdir(parents=True, exist_ok=True)

drive_du = shutil.disk_usage('/content/drive/MyDrive')
print(f'Drive root      : {DRIVE_ROOT}')
print(f'Drive free space: {drive_du.free/1e9:.2f} GB')

CONFIG = {
    'drive_root': str(DRIVE_ROOT),
    'local_root': str(LOCAL_ROOT),
    'device': DEVICE,
    'categories': ['cereal_box', 'book'],
    'train_videos_per_cat': 150,
    'val_fraction': 0.15,
    'test_videos_per_cat': 50,
    'frames_per_video_candidate': 10,
    'frames_per_video_train': 8,
    'img_size': 224,
    'batch_size': 32,
    'lr_backbone': 1.5e-4,
    'lr_head': 1e-3,
    'weight_decay': 1e-4,
    'max_epochs': 35,
    'patience': 8,
    'seed': 42,
    'num_workers': 2,
    'mixed_precision': True,
    'max_gpu_hours': 1.0,
    'volumetric_divisor': 5000,
    'objectron_base': 'https://storage.googleapis.com/objectron',
}
with open(DRIVE_ROOT / 'training_configuration' / 'config.json', 'w') as f:
    json.dump(CONFIG, f, indent=2)
print('Config saved to Drive.')
"""),

code("""# ============================================================
# CELL 3 — OBJECTRON DATASET MANIFEST (STRICT VIDEO-LEVEL SPLIT)
# ============================================================
import requests, json, random, time
from pathlib import Path

DR = Path(CONFIG['drive_root'])
MANIFEST_PATH = DR / 'dataset_manifest' / 'dataset_manifest.json'

def fetch_index(category):
    base = CONFIG['objectron_base'].rstrip('/')
    result = {}
    for split in ['train', 'test']:
        lines = None
        for url in [
            f'{base}/v1/index/{category}_annotations_{split}',
            f'{base}/v1/index/{category}_{split}',
        ]:
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                cand = [l.strip() for l in r.text.strip().splitlines() if l.strip()]
                if cand:
                    lines = cand
                    print(f'  {category}/{split}: {len(lines)} sequences available')
                    break
            except Exception:
                continue
        if not lines:
            raise RuntimeError(f'Unable to fetch index for {category}/{split}')
        result[split] = lines
    return result

if MANIFEST_PATH.exists():
    print('Loading existing dataset manifest from Drive...')
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
else:
    print('Building deterministic Objectron dataset manifest...')
    all_videos = []
    for cat in CONFIG['categories']:
        idx = fetch_index(cat)
        rng = random.Random(CONFIG['seed'])
        train_pool = sorted(rng.sample(idx['train'], min(CONFIG['train_videos_per_cat'], len(idx['train']))))
        val_n = max(1, int(round(len(train_pool) * CONFIG['val_fraction'])))
        rng_v = random.Random(CONFIG['seed'] + 1)
        val_set = set(rng_v.sample(train_pool, val_n))
        train_only = [v for v in train_pool if v not in val_set]
        val_only = sorted(val_set)
        rng_t = random.Random(99)
        test_only = sorted(rng_t.sample(idx['test'], min(CONFIG['test_videos_per_cat'], len(idx['test']))))

        for v in train_only:
            all_videos.append({'id': v, 'category': cat, 'split': 'train'})
        for v in val_only:
            all_videos.append({'id': v, 'category': cat, 'split': 'val'})
        for v in test_only:
            all_videos.append({'id': v, 'category': cat, 'split': 'test'})
        print(f'  {cat}: train={len(train_only)}, val={len(val_only)}, test={len(test_only)}')

    # Guarantee zero overlap between train/val and test video IDs
    train_ids = {v['id'] for v in all_videos if v['split'] == 'train'}
    val_ids   = {v['id'] for v in all_videos if v['split'] == 'val'}
    test_ids  = {v['id'] for v in all_videos if v['split'] == 'test'}
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)

    manifest = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'config': CONFIG,
        'videos': all_videos,
        'splits': {
            'train': sorted(train_ids),
            'val': sorted(val_ids),
            'test': sorted(test_ids),
        }
    }
    with open(MANIFEST_PATH, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'Manifest saved: {MANIFEST_PATH}')

counts = {}
for v in manifest['videos']:
    k = (v['split'], v['category'])
    counts[k] = counts.get(k, 0) + 1
print('Manifest video counts:', counts)
"""),

code("""# ============================================================
# CELL 4 — SAMPLE STORAGE CHECK + TRAIN/VAL FRAME EXTRACTION
# ============================================================
# Downloads .pbdata annotations & extracts evenly spaced frames from
# video.MOV (never keeps giant raw MOVs on Drive). Resumable.
import requests, numpy as np, cv2, json, os, sys, tempfile
from pathlib import Path
from tqdm.auto import tqdm

SCHEMA_DIR = '/content/Objectron/objectron/schema'
if SCHEMA_DIR not in sys.path:
    sys.path.insert(0, SCHEMA_DIR)
import annotation_data_pb2 as annotation_protocol

DR = Path(CONFIG['drive_root'])
FRAMES_DIR = DR / 'processed_data' / 'frames'
ANNO_DIR   = DR / 'processed_data' / 'annotations'
BASE = CONFIG['objectron_base'].rstrip('/')

SESSION = requests.Session()
SESSION.headers.update({'User-Agent': 'BoxDim-Objectron/1.0'})

def parse_sequence(proto_bytes):
    seq = annotation_protocol.Sequence()
    seq.ParseFromString(proto_bytes)
    obj_meta = {}
    for obj in seq.objects:
        obj_meta[obj.id] = {
            'category': obj.category,
            'scale': list(obj.scale),
            'rotation': list(obj.rotation),
            'translation': list(obj.translation),
        }
    frames = []
    for fa in seq.frame_annotations:
        cam = fa.camera
        objs = []
        for ann in fa.annotations:
            kp2d = [(float(kp.point_2d.x), float(kp.point_2d.y)) for kp in ann.keypoints]
            kp3d = [(float(kp.point_3d.x), float(kp.point_3d.y), float(kp.point_3d.z)) for kp in ann.keypoints]
            meta = obj_meta.get(ann.object_id, {})
            objs.append({
                'id': int(ann.object_id),
                'visibility': float(ann.visibility),
                'keypoints_2d': kp2d,
                'keypoints_3d': kp3d,
                'scale_3d': meta.get('scale'),
                'rotation_3d': meta.get('rotation'),
                'translation_3d': meta.get('translation'),
                'category': meta.get('category', ''),
            })
        frames.append({
            'frame_id': int(fa.frame_id),
            'timestamp': float(fa.timestamp),
            'K': [float(x) for x in cam.intrinsics],
            'T_cam': [float(x) for x in cam.transform],
            'view_matrix': [float(x) for x in cam.view_matrix],
            'projection_matrix': [float(x) for x in cam.projection_matrix],
            'img_w': int(cam.image_resolution_width),
            'img_h': int(cam.image_resolution_height),
            'plane_center': [float(x) for x in fa.plane_center],
            'plane_normal': [float(x) for x in fa.plane_normal],
            'objects': objs,
        })
    return frames

def extract_frames(video_url, n=10):
    r = SESSION.get(video_url, timeout=90)
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix='.MOV', delete=False) as tf:
        tf.write(r.content)
        tmp = tf.name
    try:
        cap = cv2.VideoCapture(tmp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return [], 0
        idxs = np.linspace(0, total - 1, num=min(n, total), dtype=int)
        result = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                result.append((int(idx), frame))
        cap.release()
        return result, total
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def process_video(entry, overwrite=False):
    vid_id, cat, split = entry['id'], entry['category'], entry['split']
    safe = vid_id.replace('/', '_')
    fd = FRAMES_DIR / split / cat / safe
    ap = ANNO_DIR / split / cat / f'{safe}.json'
    if not overwrite and ap.exists() and len(list(fd.glob('*.jpg'))) >= 2:
        return True
    fd.mkdir(parents=True, exist_ok=True)
    ap.parent.mkdir(parents=True, exist_ok=True)
    try:
        pr = SESSION.get(f'{BASE}/annotations/{vid_id}.pbdata', timeout=60)
        pr.raise_for_status()
        anno_frames = parse_sequence(pr.content)
        if not anno_frames:
            return False
        raw, total_vid_frames = extract_frames(
            f'{BASE}/videos/{vid_id}/video.MOV',
            n=CONFIG['frames_per_video_candidate']
        )
        if not raw or total_vid_frames <= 0:
            return False

        # Build frame_id lookup when available, otherwise proportional map
        by_fid = {af['frame_id']: af for af in anno_frames if 'frame_id' in af}
        matched = {}
        total_af = len(anno_frames)
        for fi, frame_img in raw:
            out_jpg = fd / f'frame_{fi:06d}.jpg'
            # Store at max 720p long side to keep Drive footprint fast & clean (~80KB/frame)
            h0, w0 = frame_img.shape[:2]
            if max(h0, w0) > 960:
                sc = 960.0 / max(h0, w0)
                frame_save = cv2.resize(frame_img, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
            else:
                frame_save = frame_img
            cv2.imwrite(str(out_jpg), frame_save, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if fi in by_fid:
                matched[str(fi)] = by_fid[fi]
            else:
                ai = min(int(round(fi * (total_af - 1) / max(1, total_vid_frames - 1))), total_af - 1)
                matched[str(fi)] = anno_frames[ai]

        with open(ap, 'w') as f:
            json.dump({
                'video_id': vid_id,
                'category': cat,
                'split': split,
                'video_frame_count': total_vid_frames,
                'anno_frame_count': total_af,
                'frames': matched,
            }, f)
        return True
    except Exception as e:
        print(f'  [WARN] {vid_id}: {e}')
        return False

# 1. Sample 3 videos first to measure actual Drive storage requirement
train_val = [v for v in manifest['videos'] if v['split'] in ('train', 'val')]
sample_entries = train_val[:3]
for e in sample_entries:
    process_video(e)

sample_bytes = sum(
    p.stat().st_size
    for e in sample_entries
    for p in (FRAMES_DIR / e['split'] / e['category'] / e['id'].replace('/', '_')).glob('*.jpg')
) + sum(
    (ANNO_DIR / e['split'] / e['category'] / f"{e['id'].replace('/', '_')}.json").stat().st_size
    for e in sample_entries
    if (ANNO_DIR / e['split'] / e['category'] / f"{e['id'].replace('/', '_')}.json").exists()
)
mb_per_vid = (sample_bytes / max(1, len(sample_entries))) / 1e6
print(f'Sample storage check: {mb_per_vid:.2f} MB/video -> est. 400 videos = {mb_per_vid * 400 / 1000:.2f} GB total')

# 2. Extract remaining train + val videos (test stays untouched until Cell 14)
print(f'Extracting {len(train_val)} train+val videos (skips cached)...')
failed = []
for entry in tqdm(train_val, desc='Train+Val Extract'):
    if not process_video(entry):
        failed.append(entry['id'])

print(f'Train+Val extraction complete. Success: {len(train_val) - len(failed)}/{len(train_val)}')
if failed:
    with open(DR / 'dataset_manifest' / 'failed_train_val.json', 'w') as f:
        json.dump(failed, f, indent=2)
"""),

code("""# ============================================================
# CELL 5 — PYTORCH DATASET & GEOMETRY-SAFE AUGMENTATION
# ============================================================
import torch, numpy as np, json, random, cv2
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance, ImageFilter
import torchvision.transforms.functional as TF

IMG_SIZE = CONFIG['img_size']
DR = Path(CONFIG['drive_root'])
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

class ObjectronKeypointDS(Dataset):
    '''Geometry-preserving dataset (no unmapped horizontal flip so 8-corner
    Objectron canonical vertex ordering 1..8 remains 100% consistent).'''
    def __init__(self, manifest, split, frames_dir, anno_dir, fpv=4, augment=False):
        self.split = split
        self.augment = augment
        self.samples = []
        rng = random.Random(CONFIG['seed'] + (0 if split == 'train' else 7))

        for vid in [v for v in manifest['videos'] if v['split'] == split]:
            cat = vid['category']
            safe = vid['id'].replace('/', '_')
            fd = frames_dir / split / cat / safe
            ap = anno_dir / split / cat / f'{safe}.json'
            if not ap.exists():
                continue
            with open(ap) as f:
                ad = json.load(f)
            cands = []
            for jp in sorted(fd.glob('*.jpg')):
                fi = jp.stem.split('_')[-1].lstrip('0') or '0'
                ae = ad['frames'].get(fi, {})
                objs = ae.get('objects', [])
                if not objs:
                    continue
                obj = objs[0]
                kp = obj.get('keypoints_2d', [])
                if len(kp) < 9:
                    continue
                # Index 0 is box center; indices 1..8 are the 8 corners
                corners = kp[1:9]
                # Keep frames where at least 4 corners fall inside image bounds
                in_count = sum(1 for (x, y) in corners if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)
                if in_count < 4:
                    continue
                cands.append((jp, corners, obj.get('scale_3d'), cat))
            if cands:
                # Evenly spread across extracted candidates
                idxs = np.linspace(0, len(cands) - 1, num=min(fpv, len(cands)), dtype=int)
                for ii in idxs:
                    self.samples.append(cands[ii])

        n_cereal = sum(1 for s in self.samples if s[3] == 'cereal_box')
        n_book   = sum(1 for s in self.samples if s[3] == 'book')
        print(f'[Dataset/{split}] {len(self.samples)} frames (cereal_box={n_cereal}, book={n_book})')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        jp, kp2d, scale, cat = self.samples[idx]
        img = Image.open(jp).convert('RGB')
        W, H = img.size
        kps = np.array(kp2d, dtype=np.float32)  # [8, 2] normalized [0,1]

        if self.augment:
            # Random scale/crop jitter in normalized space (preserves corner indices!)
            crop_scale = random.uniform(0.84, 1.0)
            cw, ch = W * crop_scale, H * crop_scale
            cx0 = random.uniform(0.0, max(0.0, W - cw))
            cy0 = random.uniform(0.0, max(0.0, H - ch))
            img = img.crop((cx0, cy0, cx0 + cw, cy0 + ch))
            kps[:, 0] = (kps[:, 0] * W - cx0) / cw
            kps[:, 1] = (kps[:, 1] * H - cy0) / ch

            # Photometric augmentations
            if random.random() < 0.7:
                img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
                img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.25))
                img = ImageEnhance.Color(img).enhance(random.uniform(0.8, 1.2))
            if random.random() < 0.25:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.3)))

        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        t = TF.normalize(TF.to_tensor(img), MEAN, STD)

        # Visibility mask: 1 if inside [0,1], 0 if outside (truncated)
        vis = ((kps[:, 0] >= 0.0) & (kps[:, 0] <= 1.0) & (kps[:, 1] >= 0.0) & (kps[:, 1] <= 1.0)).astype(np.float32)
        kps_clipped = np.clip(kps, 0.0, 1.0).reshape(16)

        gt_sc = torch.tensor([abs(scale[0])*100, abs(scale[1])*100, abs(scale[2])*100], dtype=torch.float32) if scale else torch.zeros(3)
        return (
            t,
            torch.tensor(kps_clipped, dtype=torch.float32),
            torch.tensor(vis, dtype=torch.float32),
            gt_sc,
            int(cat == 'cereal_box'),
        )

FDIR = DR / 'processed_data' / 'frames'
ADIR = DR / 'processed_data' / 'annotations'
train_ds = ObjectronKeypointDS(manifest, 'train', FDIR, ADIR, fpv=CONFIG['frames_per_video_train'], augment=True)
val_ds   = ObjectronKeypointDS(manifest, 'val',   FDIR, ADIR, fpv=CONFIG['frames_per_video_train'], augment=False)
assert len(train_ds) > 0 and len(val_ds) > 0, 'Dataset is empty! Check Cell 4 download.'

train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
                          num_workers=CONFIG['num_workers'], pin_memory=True, drop_last=len(train_ds) > CONFIG['batch_size'])
val_loader   = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False,
                          num_workers=CONFIG['num_workers'], pin_memory=True)
print(f'DataLoaders ready | train batches={len(train_loader)}, val batches={len(val_loader)}')
"""),

code("""# ============================================================
# CELL 6 — MODEL: MobileNetV3-Large (Pretrained ImageNet)
# ============================================================
import torch, torch.nn as nn
import torchvision.models as models

class BoxCornerNet(nn.Module):
    '''Pretrained MobileNetV3-Large + spatial 4x4 grid reducer + 8-corner keypoint head.
    Preserves spatial (x,y) structure instead of collapsing to 1x1 global average pool.
    Outputs: corners [B,16] in [0,1], conf [B,8], cat_logits [B,2], box_prob [B,1].'''
    def __init__(self, num_kpts=8, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        bb = models.mobilenet_v3_large(weights=weights)
        self.features = bb.features
        self.avgpool  = bb.avgpool
        # Keep 4x4 spatial feature map (960x7x7 -> 64x4x4 = 1024 dims; ONNX-safe strided conv)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(960, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
        )
        spatial_dim = 64 * 4 * 4  # 1024
        self.head = nn.Sequential(
            nn.Linear(spatial_dim, 512), nn.Hardswish(), nn.Dropout(0.25),
            nn.Linear(512, 256), nn.Hardswish(), nn.Dropout(0.15),
            nn.Linear(256, num_kpts * 2),
        )
        fd = 960
        self.conf_head = nn.Sequential(
            nn.Linear(spatial_dim, 128), nn.Hardswish(), nn.Linear(128, num_kpts), nn.Sigmoid()
        )
        self.cat_head = nn.Sequential(
            nn.Linear(fd, 64), nn.Hardswish(), nn.Linear(64, 2)
        )
        self.prob_head = nn.Sequential(
            nn.Linear(fd, 64), nn.Hardswish(), nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        f_map = self.features(x)
        f_sp  = self.spatial_conv(f_map).flatten(1)
        f_glb = self.avgpool(f_map).flatten(1)
        return self.head(f_sp).sigmoid(), self.conf_head(f_sp), self.cat_head(f_glb), self.prob_head(f_glb)

torch.manual_seed(CONFIG['seed'])
model = BoxCornerNet(pretrained=True).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f'BoxCornerNet (MobileNetV3-Large): {total_params:,} params ({total_params/1e6:.2f}M)')
with torch.no_grad():
    kp, cf, cl, bp = model(torch.randn(2, 3, 224, 224, device=DEVICE))
print(f'Smoke test shapes: kpts={tuple(kp.shape)} conf={tuple(cf.shape)} cat={tuple(cl.shape)} prob={tuple(bp.shape)}')
"""),

code("""# ============================================================
# CELL 7 — LOSS + ADAMW OPTIMIZER + COSINE LR SCHEDULER
# ============================================================
import torch, torch.nn as nn, torch.optim as optim, numpy as np

class WingLoss(nn.Module):
    def __init__(self, w=0.1, eps=0.02):
        # Tuned for normalized [0,1] coordinates (w=0.1 ~ 22 px at 224px)
        super().__init__()
        self.w = w
        self.e = eps
        self.C = float(w - w * np.log(1.0 + w / eps))

    def forward(self, pred, target, vis_mask=None):
        p = pred.reshape(-1, 8, 2)
        t = target.reshape(-1, 8, 2)
        x = (p - t).abs()
        loss = torch.where(x < self.w, self.w * torch.log(1.0 + x / self.e), x - self.C)
        if vis_mask is not None:
            # Weight visible corners full, truncated corners 0.25 (still clipped to [0,1])
            w_vis = (0.25 + 0.75 * vis_mask).unsqueeze(-1)
            return (loss * w_vis).mean()
        return loss.mean()

class BoxCornerLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.kp = WingLoss(w=0.1, eps=0.02)
        self.bce = nn.BCELoss()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, kp_p, cf_p, cat_p, prob_p, kp_t, vis_t, cat_t):
        # Compute loss in FP32 outside autocast (PyTorch blocks BCELoss inside autocast)
        with torch.amp.autocast(device_type=kp_p.device.type, enabled=False):
            kp_p, cf_p = kp_p.float(), cf_p.float()
            cat_p, prob_p = cat_p.float(), prob_p.float()
            kp_t, vis_t = kp_t.float(), vis_t.float()
            L_kp  = self.kp(kp_p, kp_t, vis_t)
            L_cat = self.ce(cat_p, cat_t)
            L_cf  = self.bce(cf_p.clamp(1e-6, 1 - 1e-6), vis_t)
            L_pb  = self.bce(prob_p.clamp(1e-6, 1 - 1e-6), torch.ones_like(prob_p))
            total = 20.0 * L_kp + 0.5 * L_cf + 0.4 * L_cat + 0.2 * L_pb
            return total, {'kp': L_kp.item(), 'cf': L_cf.item(), 'cat': L_cat.item(), 'pb': L_pb.item()}

criterion = BoxCornerLoss()
bb_params   = list(model.features.parameters())
head_params = (list(model.spatial_conv.parameters()) + list(model.head.parameters()) +
               list(model.conf_head.parameters()) + list(model.cat_head.parameters()) +
               list(model.prob_head.parameters()))
optimizer = optim.AdamW([
    {'params': bb_params, 'lr': CONFIG['lr_backbone']},
    {'params': head_params, 'lr': CONFIG['lr_head']},
], weight_decay=CONFIG['weight_decay'])
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['max_epochs'], eta_min=1e-6)
scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda' and CONFIG['mixed_precision']))
print('Loss, AdamW, CosineAnnealingLR, and AMP GradScaler ready.')
"""),

code("""# ============================================================
# CELL 8 — ATOMIC CHECKPOINT SYSTEM + RECOVERY SCRIPT
# ============================================================
import torch, json, hashlib, shutil, time, random, numpy as np
from pathlib import Path

DR = Path(CONFIG['drive_root'])
CKPT_DIR = DR / 'checkpoints'
BEST_DIR = DR / 'best_model'
REC_DIR  = DR / 'recovery'

def file_hash(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

def capture_rng_states():
    states = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states['cuda'] = torch.cuda.get_rng_state()
    return states

def restore_rng_states(states):
    if not states:
        return
    try:
        random.setstate(states['python'])
        np.random.set_state(states['numpy'])
        torch.set_rng_state(states['torch'])
        if torch.cuda.is_available() and 'cuda' in states:
            torch.cuda.set_rng_state(states['cuda'])
    except Exception as e:
        print(f'[WARN] RNG restore skipped: {e}')

def save_checkpoint(state, epoch, is_best=False):
    '''Atomically save checkpoint -> verify load -> hash -> rename -> keep history.'''
    final = CKPT_DIR / f'ckpt_epoch_{epoch:03d}.pt'
    latest = CKPT_DIR / 'latest_checkpoint.pt'
    tmp = CKPT_DIR / f'.tmp_ckpt_{epoch}.pt'

    torch.save(state, tmp)
    assert tmp.exists() and tmp.stat().st_size > 1000, 'Temp checkpoint write failed'
    loaded = torch.load(tmp, map_location='cpu', weights_only=False)
    assert 'epoch' in loaded and 'model_state' in loaded, 'Checkpoint verification failed'

    h = file_hash(tmp)
    shutil.move(str(tmp), str(final))
    shutil.copy2(str(final), str(latest))

    meta = {
        'epoch': epoch,
        'global_step': state.get('global_step', 0),
        'hash': h,
        'path': str(final),
        'best_val_metric': state.get('best_val_metric'),
        'is_best': is_best,
        'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    with open(CKPT_DIR / 'checkpoint_index.json', 'w') as f:
        json.dump(meta, f, indent=2)

    if is_best:
        shutil.copy2(str(final), str(BEST_DIR / 'best_checkpoint.pt'))
        with open(BEST_DIR / 'best_model_meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        print(f'  * NEW BEST saved (val_dist={state["best_val_metric"]:.4f})')

def load_latest():
    idx = CKPT_DIR / 'checkpoint_index.json'
    if idx.exists():
        try:
            with open(idx) as f:
                meta = json.load(f)
            p = Path(meta['path'])
            if p.exists() and file_hash(p) == meta['hash']:
                s = torch.load(p, map_location='cpu', weights_only=False)
                print(f'Verified checkpoint at epoch {s["epoch"]} (MD5 match)')
                return s
        except Exception as e:
            print(f'[WARN] Index checkpoint check failed: {e}')
    for c in sorted(CKPT_DIR.glob('ckpt_epoch_*.pt'), reverse=True):
        try:
            s = torch.load(c, map_location='cpu', weights_only=False)
            if 'epoch' in s and 'model_state' in s:
                print(f'Fallback checkpoint loaded: {c.name}')
                return s
        except Exception:
            continue
    return None

def log_event(evt, details):
    with open(REC_DIR / 'recovery_log.jsonl', 'a') as f:
        f.write(json.dumps({'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ'), 'event': evt, **details}) + '\\n')

# Also write standalone recovery helper script on Drive
recovery_py = DR / 'recovery' / 'recover_latest.py'
recovery_py.write_text('''import json, hashlib, torch
from pathlib import Path

def inspect_and_load(drive_root="/content/drive/MyDrive/Objectron_Project"):
    ckpt_dir = Path(drive_root) / "checkpoints"
    idx = ckpt_dir / "checkpoint_index.json"
    if idx.exists():
        meta = json.loads(idx.read_text())
        p = Path(meta["path"])
        if p.exists():
            return torch.load(p, map_location="cpu", weights_only=False)
    for c in sorted(ckpt_dir.glob("ckpt_epoch_*.pt"), reverse=True):
        return torch.load(c, map_location="cpu", weights_only=False)
    return None
''')
print('Atomic checkpoint & recovery system ready.')
"""),

code("""# ============================================================
# CELL 9 — TRAINING LOOP (AUTO-RESUME + <=1 GPU-HOUR GUARD)
# ============================================================
import torch, json, time, numpy as np
from pathlib import Path

DR = Path(CONFIG['drive_root'])
LOG_DIR = DR / 'training_logs'

def compute_metrics(pred, gt, vis, thr=0.1):
    p = pred.reshape(-1, 8, 2)
    g = gt.reshape(-1, 8, 2)
    d = torch.norm(p - g, dim=-1)  # [B, 8]
    pck = (d < thr).float().mean().item()
    mean_d = d.mean().item()
    return pck, mean_d

def train_one(model, loader, crit, opt, scal, dev, global_step):
    model.train()
    tl, n = 0.0, 0
    for imgs, gt_kp, vis, _, gt_cat in loader:
        imgs = imgs.to(dev); gt_kp = gt_kp.to(dev); vis = vis.to(dev); gt_cat = gt_cat.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(dev == 'cuda' and CONFIG['mixed_precision'])):
            kp_p, cf_p, cat_p, prob_p = model(imgs)
            loss, _ = crit(kp_p, cf_p, cat_p, prob_p, gt_kp, vis, gt_cat)
        scal.scale(loss).backward()
        scal.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scal.step(opt)
        scal.update()
        tl += loss.item()
        n += 1
        global_step += 1
    return tl / max(n, 1), global_step

@torch.no_grad()
def val_one(model, loader, crit, dev):
    model.eval()
    vl, vp, vd, n = 0.0, 0.0, 0.0, 0
    cat_dists = {0: [], 1: []}  # 0=book, 1=cereal_box
    conf_vals = []
    for imgs, gt_kp, vis, _, gt_cat in loader:
        imgs = imgs.to(dev); gt_kp = gt_kp.to(dev); vis = vis.to(dev); gt_cat = gt_cat.to(dev)
        with torch.amp.autocast('cuda', enabled=(dev == 'cuda' and CONFIG['mixed_precision'])):
            kpp, cfp, catp, probp = model(imgs)
            loss, _ = crit(kpp, cfp, catp, probp, gt_kp, vis, gt_cat)
        p, d = compute_metrics(kpp.cpu(), gt_kp.cpu(), vis.cpu())
        vl += loss.item(); vp += p; vd += d; n += 1
        per_sample_d = torch.norm(kpp.cpu().reshape(-1,8,2) - gt_kp.cpu().reshape(-1,8,2), dim=-1).mean(dim=-1)
        for sd, c in zip(per_sample_d.tolist(), gt_cat.cpu().tolist()):
            cat_dists[int(c)].append(sd)
        conf_vals.append(cfp.cpu().mean().item())
    book_d   = float(np.mean(cat_dists[0])) if cat_dists[0] else 0.0
    cereal_d = float(np.mean(cat_dists[1])) if cat_dists[1] else 0.0
    return vl / max(n, 1), vp / max(n, 1), vd / max(n, 1), book_d, cereal_d, float(np.mean(conf_vals))

# ---- AUTO-RESUME ----
start_epoch = 0
global_step = 0
best_metric = float('inf')
es_count = 0
history = []

saved = load_latest()
if saved:
    model.load_state_dict(saved['model_state'])
    optimizer.load_state_dict(saved['optimizer_state'])
    scheduler.load_state_dict(saved['scheduler_state'])
    if 'scaler_state' in saved:
        scaler.load_state_dict(saved['scaler_state'])
    restore_rng_states(saved.get('rng_states'))
    start_epoch = saved['epoch'] + 1
    global_step = saved.get('global_step', 0)
    best_metric = saved.get('best_val_metric', float('inf'))
    es_count    = saved.get('es_count', 0)
    history     = saved.get('history', [])
    log_event('RESUMED', {'from_epoch': saved['epoch'], 'best_val_metric': best_metric})
    print(f'RESUMED from epoch {start_epoch} | best_val_dist={best_metric:.4f}')
else:
    log_event('FRESH_START', {})
    print('Starting fresh training from epoch 0')

# ---- PRE-TRAINING BENCHMARK (forward+backward) ----
if start_epoch < CONFIG['max_epochs']:
    print('\\nBenchmarking GPU throughput (3 batches fwd+bwd)...')
    model.train()
    t0 = time.time()
    bench_n = 0
    for i, (imgs, gk, vis, _, gc) in enumerate(train_loader):
        if i >= 3:
            break
        imgs = imgs.to(DEVICE); gk = gk.to(DEVICE); vis = vis.to(DEVICE); gc = gc.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(DEVICE == 'cuda' and CONFIG['mixed_precision'])):
            loss, _ = criterion(*model(imgs), gk, vis, gc)
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
        bench_n += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    batch_t = (time.time() - t0) / max(1, bench_n)
    epoch_est = batch_t * len(train_loader)
    budget_s = CONFIG['max_gpu_hours'] * 3600.0
    max_fit = max(5, int(budget_s / max(epoch_est, 1.0)))
    print(f'  Batch time: {batch_t:.3f}s | Epoch est: {epoch_est:.1f}s | Budget cap: {max_fit} epochs')
    if CONFIG['max_epochs'] > max_fit:
        CONFIG['max_epochs'] = max_fit
        print(f'  Capped max_epochs = {CONFIG["max_epochs"]} to obey <= {CONFIG["max_gpu_hours"]} GPU-hour limit')

# ---- MAIN TRAINING LOOP ----
t_start = time.time()
for epoch in range(start_epoch, CONFIG['max_epochs']):
    if (time.time() - t_start) > CONFIG['max_gpu_hours'] * 3500.0:
        print('Stopping cleanly before exceeding 1 GPU-hour budget!')
        log_event('BUDGET_STOP', {'epoch': epoch})
        break

    ep_t0 = time.time()
    tl, global_step = train_one(model, train_loader, criterion, optimizer, scaler, DEVICE, global_step)
    vl, vp, vd, book_d, cereal_d, mean_cf = val_one(model, val_loader, criterion, DEVICE)
    scheduler.step()

    is_best = vd < best_metric
    if is_best:
        best_metric = vd
        es_count = 0
    else:
        es_count += 1

    ep_s = time.time() - ep_t0
    row = {
        'epoch': epoch,
        'train_loss': round(tl, 4),
        'val_loss': round(vl, 4),
        'val_pck': round(vp, 4),
        'val_dist': round(vd, 4),
        'val_dist_book': round(book_d, 4),
        'val_dist_cereal': round(cereal_d, 4),
        'val_mean_conf': round(mean_cf, 3),
        'best_val_dist': round(best_metric, 4),
        'ep_s': round(ep_s, 1),
    }
    history.append(row)
    print(f'[{epoch:2d}/{CONFIG["max_epochs"]-1}] train={tl:.4f} val={vl:.4f} pck={vp:.3f} '
          f'dist={vd:.4f} (book={book_d:.4f}, cereal={cereal_d:.4f}) {"*" if is_best else " "} ({ep_s:.1f}s)')

    state = {
        'epoch': epoch,
        'global_step': global_step,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'scaler_state': scaler.state_dict(),
        'rng_states': capture_rng_states(),
        'best_val_metric': best_metric,
        'es_count': es_count,
        'history': history,
        'config': CONFIG,
        'arch': 'BoxCornerNet(MobileNetV3-Large)',
    }
    save_checkpoint(state, epoch, is_best=is_best)
    with open(LOG_DIR / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    if es_count >= CONFIG['patience']:
        print(f'Early stopping at epoch {epoch} (patience={CONFIG["patience"]})')
        log_event('EARLY_STOP', {'epoch': epoch, 'best': best_metric})
        break

total_min = (time.time() - t_start) / 60.0
print(f'\\nTraining finished in {total_min:.2f} min | Best val mean corner dist = {best_metric:.4f}')
"""),

code("""# ============================================================
# CELL 10 — TRAINING & VALIDATION CURVES
# ============================================================
import matplotlib.pyplot as plt, json
from pathlib import Path

DR = Path(CONFIG['drive_root'])
with open(DR / 'training_logs' / 'training_history.json') as f:
    history = json.load(f)

epochs = [r['epoch'] for r in history]
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].plot(epochs, [r['train_loss'] for r in history], label='Train loss')
axes[0].plot(epochs, [r['val_loss'] for r in history], label='Val loss')
axes[0].legend(); axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch')

axes[1].plot(epochs, [r['val_pck'] for r in history], color='green')
axes[1].set_title('Val PCK@0.1'); axes[1].set_ylim(0, 1); axes[1].set_xlabel('Epoch')

axes[2].plot(epochs, [r['val_dist_book'] for r in history], label='Book')
axes[2].plot(epochs, [r['val_dist_cereal'] for r in history], label='Cereal box')
axes[2].plot(epochs, [r['val_dist'] for r in history], label='Overall', linestyle='--', color='black')
axes[2].legend(); axes[2].set_title('Val Corner Error (norm)'); axes[2].set_xlabel('Epoch')

plt.tight_layout()
fig.savefig(str(DR / 'visualizations' / 'training_curves.png'), dpi=150)
plt.show()

best_row = min(history, key=lambda r: r['val_dist'])
print(f'Best epoch {best_row["epoch"]}: val_pck={best_row["val_pck"]:.4f} | '
      f'val_dist={best_row["val_dist"]:.4f} (book={best_row.get("val_dist_book")}, cereal={best_row.get("val_dist_cereal")})')
"""),

code("""# ============================================================
# CELL 11 — LOAD BEST MODEL & VISUALIZE VAL PREDICTIONS
# ============================================================
import torch, numpy as np, matplotlib.pyplot as plt, random
from pathlib import Path

DR = Path(CONFIG['drive_root'])
best_state = torch.load(DR / 'best_model' / 'best_checkpoint.pt', map_location='cpu', weights_only=False)
model.load_state_dict(best_state['model_state'])
model.eval().to(DEVICE)
print(f'Loaded best checkpoint (epoch {best_state["epoch"]})')

MEAN_T = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD_T  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
unnorm = lambda t: (t * STD_T + MEAN_T).clamp(0, 1)

EDGES = [(0,4),(1,5),(2,6),(3,7),(0,2),(4,6),(1,3),(5,7),(0,1),(2,3),(4,5),(6,7)]
random.seed(42)
samples = random.sample(range(len(val_ds)), min(8, len(val_ds)))
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, di in zip(axes.flatten(), samples):
    img_t, gt_kp, vis, _, cat = val_ds[di]
    with torch.no_grad():
        kp_p, cf_p, _, _ = model(img_t.unsqueeze(0).to(DEVICE))
    img_show = unnorm(img_t.unsqueeze(0)).squeeze(0).permute(1, 2, 0).numpy()
    H, W = img_show.shape[:2]
    ax.imshow(img_show)

    gt_pts   = gt_kp.reshape(8, 2).numpy() * np.array([W, H])
    pred_pts = kp_p[0].cpu().reshape(8, 2).numpy() * np.array([W, H])
    for i, j in EDGES:
        ax.plot([gt_pts[i,0], gt_pts[j,0]], [gt_pts[i,1], gt_pts[j,1]], color='lime', lw=1.2, alpha=0.7)
        ax.plot([pred_pts[i,0], pred_pts[j,0]], [pred_pts[i,1], pred_pts[j,1]], color='cyan', lw=1.5, linestyle='--')

    err = np.linalg.norm(kp_p[0].cpu().reshape(8, 2).numpy() - gt_kp.reshape(8, 2).numpy(), axis=-1).mean()
    ax.set_title(f'{"cereal_box" if cat else "book"} | err={err:.3f} | conf={cf_p.mean().item():.2f}', fontsize=9)
    ax.axis('off')

plt.suptitle('Validation Predictions: Green=GT Wireframe | Cyan Dashed=Predicted Wireframe')
plt.tight_layout()
fig.savefig(str(DR / 'validation_results' / 'val_predictions.png'), dpi=150)
plt.show()
print('Saved: validation_results/val_predictions.png')
"""),

code("""# ============================================================
# CELL 12 — MODEL EXPORT (PyTorch + TorchScript + ONNX + Parity)
# ============================================================
import torch, json, time, numpy as np
import onnx, onnxruntime as ort
from pathlib import Path

DR = Path(CONFIG['drive_root'])
EXP = DR / 'exported_models'
model.eval().cpu()
dummy = torch.randn(1, 3, 224, 224)

# 1. Final PyTorch model artifact
pt_path = EXP / 'boxcornernet_best.pt'
torch.save({
    'model_state': model.state_dict(),
    'arch': 'BoxCornerNet(MobileNetV3-Large)',
    'num_keypoints': 8,
    'img_size': 224,
    'imagenet_mean': [0.485, 0.456, 0.406],
    'imagenet_std': [0.229, 0.224, 0.225],
    'keypoint_order': 'Objectron corners 1..8 (index 0 center omitted)',
    'best_val_dist_norm': best_metric,
}, pt_path)
print(f'Saved PyTorch final model: {pt_path.name} ({pt_path.stat().st_size/1e6:.2f} MB)')

# 2. TorchScript
ts_path = EXP / 'boxcornernet_best_torchscript.pt'
traced = torch.jit.trace(model, dummy)
traced.save(str(ts_path))
print(f'Saved TorchScript: {ts_path.name}')

# 3. ONNX (compatible with Android box_corner_net.onnx interface)
class AndroidONNXWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        kp, cf, cat, prob = self.m(x)
        xy = kp.reshape(-1, 8, 2)
        bbox = torch.cat([xy.min(dim=1).values, xy.max(dim=1).values], dim=1)  # [B, 4] x1,y1,x2,y2
        spans = xy.max(dim=1).values - xy.min(dim=1).values
        dims = torch.stack([spans[:, 0], spans[:, 1], (spans[:, 0] + spans[:, 1]) * 0.5], dim=1)
        return prob.squeeze(-1), bbox, kp, dims

onnx_path = EXP / 'boxcornernet_best.onnx'
wrapper = AndroidONNXWrapper(model).eval()
export_kwargs = dict(
    input_names=['image'],
    output_names=['is_box_prob', 'bbox', 'corners', 'dims'],
    dynamic_axes={'image': {0: 'batch'}},
    opset_version=17,
    do_constant_folding=True,
)
try:
    torch.onnx.export(wrapper, dummy, str(onnx_path), dynamo=False, **export_kwargs)
except TypeError:
    torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)
onnx.checker.check_model(onnx.load(str(onnx_path)))

# Verify ONNX vs PyTorch numerical parity & measure CPU latency
with torch.no_grad():
    pt_prob, pt_bbox, pt_kp, pt_dims = wrapper(dummy)

sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
ort_out = sess.run(None, {'image': dummy.numpy()})
max_diff = float(np.max(np.abs(pt_kp.numpy() - ort_out[2])))
assert max_diff < 1e-4, f'ONNX parity mismatch: {max_diff}'

t_runs = []
for _ in range(10):
    t0 = time.perf_counter()
    sess.run(None, {'image': dummy.numpy()})
    t_runs.append(time.perf_counter() - t0)
cpu_ms = float(np.mean(t_runs) * 1000.0)
print(f'ONNX verified: {onnx_path.name} ({onnx_path.stat().st_size/1e6:.2f} MB) | max_diff={max_diff:.2e} | Colab CPU={cpu_ms:.1f} ms')

with open(EXP / 'model_metadata.json', 'w') as f:
    json.dump({
        'model_name': 'BoxCornerNet',
        'backbone': 'MobileNetV3-Large (pretrained ImageNet)',
        'categories': CONFIG['categories'],
        'img_size': 224,
        'normalization': {'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
        'keypoint_order': 'Objectron corners 1..8',
        'onnx_parity_max_diff': max_diff,
        'colab_cpu_ms': round(cpu_ms, 2),
        'best_val_dist_norm': best_metric,
    }, f, indent=2)

model.to(DEVICE)
"""),

code("""# ============================================================
# CELL 13 — F1: CAMERA CALIBRATION + OBJECTRON INTRINSIC CHECK
# ============================================================
import cv2, numpy as np, requests, json, matplotlib.pyplot as plt
from pathlib import Path

DR = Path(CONFIG['drive_root'])
CALIB = DR / 'calibration'
CHESS_BASE = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data'

imgs = []
for i in range(1, 15):
    try:
        r = requests.get(f'{CHESS_BASE}/left{i:02d}.jpg', timeout=15)
        r.raise_for_status()
        g = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            imgs.append(g)
    except Exception:
        pass
print(f'Downloaded {len(imgs)} OpenCV chessboard images')

PAT = (9, 6); SZ = 25.0
objp = np.zeros((PAT[0] * PAT[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PAT[0], 0:PAT[1]].T.reshape(-1, 2) * SZ
objpts, imgpts = [], []
for g in imgs:
    ret, corners = cv2.findChessboardCorners(g, PAT, None)
    if ret:
        c2 = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1),
                              (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        objpts.append(objp)
        imgpts.append(c2)

h, w = imgs[0].shape[:2]
rms, K_chess, dist_chess, _, _ = cv2.calibrateCamera(objpts, imgpts, (w, h), None, None)
print(f'F1 OpenCV Chessboard: used {len(objpts)}/{len(imgs)} | RMS = {rms:.4f} px | A1 (<=0.6px): {"PASS" if rms <= 0.6 else "FAIL"}')

undist = cv2.undistort(imgs[0], K_chess, dist_chess)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
a1.imshow(imgs[0], cmap='gray'); a1.set_title('Original Chessboard')
a2.imshow(undist, cmap='gray'); a2.set_title(f'Undistorted (RMS={rms:.4f} px)')
plt.tight_layout()
fig.savefig(str(DR / 'visualizations' / 'F1_chessboard_undistort.png'), dpi=150)
plt.show()

# Objectron intrinsics / projection sanity check on first valid validation frame
ae0 = jp0 = None
for val_item in manifest['videos']:
    if val_item['split'] not in ('val', 'train'):
        continue
    safe = val_item['id'].replace('/', '_')
    ap = DR / 'processed_data' / 'annotations' / val_item['split'] / val_item['category'] / f'{safe}.json'
    fd = DR / 'processed_data' / 'frames' / val_item['split'] / val_item['category'] / safe
    if not ap.exists():
        continue
    ad = json.loads(ap.read_text())
    for jp in sorted(fd.glob('*.jpg')):
        fi = jp.stem.split('_')[-1].lstrip('0') or '0'
        cand = ad['frames'].get(fi)
        if cand and cand.get('objects') and cand.get('projection_matrix') and len(cand['objects'][0].get('keypoints_2d', [])) >= 9:
            ae0, jp0 = cand, jp
            break
    if ae0 is not None:
        break
assert ae0 is not None, 'No valid frame found for F1 Objectron sanity check'
obj0 = ae0['objects'][0]

P_proj = np.array(ae0['projection_matrix'], dtype=float).reshape(4, 4)
V_view = np.array(ae0['view_matrix'], dtype=float).reshape(4, 4)
rot_3x3 = np.array(obj0['rotation_3d'], dtype=float).reshape(3, 3)
trans_3 = np.array(obj0['translation_3d'], dtype=float)
scale_3 = np.array(obj0['scale_3d'], dtype=float)

UNIT_8 = np.array([
    [-0.5,-0.5,-0.5], [-0.5,-0.5,0.5], [-0.5,0.5,-0.5], [-0.5,0.5,0.5],
    [ 0.5,-0.5,-0.5], [ 0.5,-0.5,0.5], [ 0.5,0.5,-0.5], [ 0.5,0.5,0.5],
], dtype=float)
box_world = (rot_3x3 @ (UNIT_8 * scale_3).T).T + trans_3  # [8,3]
box_hom = np.concatenate([box_world, np.ones((8, 1))], axis=1).T  # [4,8]
clip = P_proj @ (V_view @ box_hom)
ndc = (clip[:2] / clip[3:4]).T

# Detect portrait swap vs direct NDC against annotated point_2d
gt_kp2d = np.array(obj0['keypoints_2d'][1:9], dtype=float)
uv_swap   = np.stack([(1.0 + ndc[:, 1]) * 0.5, (1.0 + ndc[:, 0]) * 0.5], axis=1)
uv_direct = np.stack([(1.0 + ndc[:, 0]) * 0.5, (1.0 - ndc[:, 1]) * 0.5], axis=1)
err_swap   = float(np.mean(np.linalg.norm(uv_swap - gt_kp2d, axis=1)))
err_direct = float(np.mean(np.linalg.norm(uv_direct - gt_kp2d, axis=1)))
OBJECTRON_NDC_SWAP = err_swap <= err_direct
uv_reproj = uv_swap if OBJECTRON_NDC_SWAP else uv_direct
reproj_err_norm = min(err_swap, err_direct)

img0 = cv2.cvtColor(cv2.imread(str(jp0)), cv2.COLOR_BGR2RGB)
H0, W0 = img0.shape[:2]
EDGES = [(0,4),(1,5),(2,6),(3,7),(0,2),(4,6),(1,3),(5,7),(0,1),(2,3),(4,5),(6,7)]
plt.figure(figsize=(6, 8))
plt.imshow(img0)
pts_px = uv_reproj * np.array([W0, H0])
for i, j in EDGES:
    plt.plot([pts_px[i,0], pts_px[j,0]], [pts_px[i,1], pts_px[j,1]], color='lime', lw=2)
plt.title(f'F1 Objectron 3D Box Reprojection (swap={OBJECTRON_NDC_SWAP}, norm_err={reproj_err_norm:.4f})')
plt.axis('off')
plt.savefig(str(DR / 'visualizations' / 'F1_objectron_reprojection.png'), dpi=150)
plt.show()

with open(CALIB / 'chessboard_calibration.json', 'w') as f:
    json.dump({
        'rms_px': float(rms),
        'K': K_chess.tolist(),
        'dist': dist_chess.flatten().tolist(),
        'A1_pass': bool(rms <= 0.6),
        'objectron_ndc_swap': bool(OBJECTRON_NDC_SWAP),
        'objectron_reproj_err_norm': reproj_err_norm,
    }, f, indent=2)
print(f'F1 complete | Objectron reprojection norm error: {reproj_err_norm:.5f} (swap={OBJECTRON_NDC_SWAP})')
"""),

code("""# ============================================================
# CELL 14 — UNTOUCHED 100 TEST VIDEOS: F2–F6 EVALUATION (A2–A7)
# ============================================================
# Evaluates:
#   - F2 Classical CV (Canny+Morph+Contours+Hough) vs Learned MobileNetV3-Large
#   - F3 Method A (Multi-view DLT Triangulation + Oriented Cuboid Fit)
#   - F4 Method B (Single-view AR Ground-Plane Metrology)
#   - F5 Quality Gate (TRUNCATED, BLUR, LOW_BASELINE, HIGH_FIT_RESIDUAL) + A6
#   - F6 JSON output + 3D wireframe reprojections
import torch, numpy as np, json, time, cv2
from pathlib import Path
from tqdm.auto import tqdm
from scipy.spatial import ConvexHull
from PIL import Image
import torchvision.transforms.functional as TF

DR = Path(CONFIG['drive_root'])
TEST_DIR = DR / 'test_results'
VIS_DIR  = DR / 'visualizations'

best_state = torch.load(DR / 'best_model' / 'best_checkpoint.pt', map_location=DEVICE, weights_only=False)
model.load_state_dict(best_state['model_state'])
model.eval().to(DEVICE)

calib_meta = json.loads((DR / 'calibration' / 'chessboard_calibration.json').read_text())
NDC_SWAP = calib_meta.get('objectron_ndc_swap', True)

test_videos = [v for v in manifest['videos'] if v['split'] == 'test']
print(f'Downloading & extracting {len(test_videos)} untouched test videos...')
for entry in tqdm(test_videos, desc='Test Extract'):
    process_video(entry, overwrite=False)

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
BLUR_THR = 100.0
MIN_BASELINE_M = 0.05
MAX_FIT_RES_M  = 0.05

# ---- F2 Classical CV Baseline (Canny + Morphology + Contours + Hough) ----
def detect_corners_classical(img_bgr):
    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    _lines = cv2.HoughLinesP(closed, 1, np.pi / 180, threshold=40, minLineLength=30, maxLineGap=15)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in cnts if cv2.contourArea(c) > (W * H * 0.015)]
    if not valid:
        # Fallback center box
        return np.array([
            [0.3,0.3],[0.3,0.7],[0.3,0.3],[0.3,0.7],
            [0.7,0.3],[0.7,0.7],[0.7,0.3],[0.7,0.7]
        ], dtype=np.float32)
    c = max(valid, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    box = cv2.boxPoints(rect) / np.array([W, H], dtype=np.float32)  # [4,2]
    # Extrude 4 face corners into 8 cuboid corners
    back = np.clip(box + np.array([0.04, -0.04], dtype=np.float32), 0.0, 1.0)
    return np.clip(np.vstack([box, back]), 0.0, 1.0).astype(np.float32)

@torch.no_grad()
def detect_corners_learned(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = TF.normalize(TF.to_tensor(Image.fromarray(rgb).resize((224, 224))), MEAN, STD).unsqueeze(0).to(DEVICE)
    kp, cf, _, bp = model(t)
    return kp[0].cpu().numpy().reshape(8, 2), cf[0].cpu().numpy(), float(bp[0, 0])

# ---- F3 Method A: Multi-view DLT Triangulation & Oriented Cuboid Fit ----
def build_proj_matrix_rows(ae, uv_norm):
    P_proj = np.array(ae['projection_matrix'], dtype=float).reshape(4, 4)
    V_view = np.array(ae['view_matrix'], dtype=float).reshape(4, 4)
    M = P_proj @ V_view  # [4,4]
    u, v = float(uv_norm[0]), float(uv_norm[1])
    if NDC_SWAP:
        ndc_y = 2.0 * u - 1.0  # clip[1]/clip[3]
        ndc_x = 2.0 * v - 1.0  # clip[0]/clip[3]
        row1 = ndc_y * M[3, :] - M[1, :]
        row2 = ndc_x * M[3, :] - M[0, :]
    else:
        ndc_x = 2.0 * u - 1.0
        ndc_y = 1.0 - 2.0 * v
        row1 = ndc_x * M[3, :] - M[0, :]
        row2 = ndc_y * M[3, :] - M[1, :]
    return row1, row2

def triangulate_8_corners(frames_ae, frames_kp, frames_conf=None):
    pts_3d = np.zeros((8, 3), dtype=float)
    for k in range(8):
        A = []
        for idx_f, (ae, kp) in enumerate(zip(frames_ae, frames_kp)):
            w = float(frames_conf[idx_f][k]) if frames_conf is not None else 1.0
            w = max(0.2, min(1.0, w))
            r1, r2 = build_proj_matrix_rows(ae, kp[k])
            A.append(w * r1); A.append(w * r2)
        A = np.asarray(A, dtype=float)
        _, _, Vt = np.linalg.svd(A)
        Xh = Vt[-1]
        denom = float(Xh[3]) if abs(Xh[3]) > 1e-4 else (1e-4 if Xh[3] >= 0 else -1e-4)
        pt = Xh[:3] / denom
        if np.linalg.norm(pt) > 15.0:
            pt = pt * (15.0 / np.linalg.norm(pt))
        pts_3d[k] = pt
    return pts_3d

def fit_oriented_cuboid(pts_3d):
    '''Fit oriented 3D cuboid using canonical Objectron edge directions + SVD Procrustes.
    Uses symmetric 2*mean(|local|) extents instead of noisy min/max.'''
    center = pts_3d.mean(axis=0)
    centered = pts_3d - center
    # Canonical Objectron edge axes for vertices 0..7 (UNIT_8 minus centroid)
    ax_x = np.mean(pts_3d[[4,5,6,7]] - pts_3d[[0,1,2,3]], axis=0)
    ax_y = np.mean(pts_3d[[2,6,3,7]] - pts_3d[[0,4,1,5]], axis=0)
    ax_z = np.mean(pts_3d[[1,3,5,7]] - pts_3d[[0,2,4,6]], axis=0)
    M = np.column_stack([
        ax_x / (np.linalg.norm(ax_x) + 1e-8),
        ax_y / (np.linalg.norm(ax_y) + 1e-8),
        ax_z / (np.linalg.norm(ax_z) + 1e-8),
    ])
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    local = centered @ R  # [8,3]
    extents = 2.0 * np.mean(np.abs(local), axis=0)  # symmetric unbiased side lengths
    extents = np.maximum(extents, 0.01)
    UNIT_8 = np.array([
        [-0.5,-0.5,-0.5],[-0.5,-0.5,0.5],[-0.5,0.5,-0.5],[-0.5,0.5,0.5],
        [ 0.5,-0.5,-0.5],[ 0.5,-0.5,0.5],[ 0.5,0.5,-0.5],[ 0.5,0.5,0.5],
    ], dtype=float)
    fitted_world = (R @ (UNIT_8 * extents).T).T + center
    residual_m = float(np.mean(np.linalg.norm(pts_3d - fitted_world, axis=1)))
    dims_m = np.sort(extents)[::-1]  # L >= W >= H in metres
    return dims_m, fitted_world, residual_m

def approx_3d_iou(c1, c2):
    try:
        h1, h2 = ConvexHull(c1), ConvexHull(c2)
        bmin = np.maximum(c1.min(0), c2.min(0))
        bmax = np.minimum(c1.max(0), c2.max(0))
        if np.any(bmax <= bmin):
            return 0.0
        rng = np.random.default_rng(0)
        pts = rng.uniform(bmin, bmax, size=(12000, 3))
        in1 = np.all(h1.equations[:, :3] @ pts.T + h1.equations[:, 3:4] <= 1e-6, axis=0)
        in2 = np.all(h2.equations[:, :3] @ pts.T + h2.equations[:, 3:4] <= 1e-6, axis=0)
        box_v = float(np.prod(bmax - bmin))
        inter = box_v * float(np.mean(in1 & in2))
        union = h1.volume + h2.volume - inter
        return float(np.clip(inter / max(union, 1e-9), 0.0, 1.0))
    except Exception:
        return 0.0

# ---- RUN TEST PIPELINE ----
results = []
a6_stats = {'trunc_total': 0, 'trunc_rejected': 0, 'vis_total': 0, 'vis_false_rejected': 0}
EDGES = [(0,4),(1,5),(2,6),(3,7),(0,2),(4,6),(1,3),(5,7),(0,1),(2,3),(4,5),(6,7)]
saved_vis = 0

for entry in tqdm(test_videos, desc='Evaluating 100 test videos'):
    vid_id, cat = entry['id'], entry['category']
    safe = vid_id.replace('/', '_')
    fd = DR / 'processed_data' / 'frames' / 'test' / cat / safe
    ap = DR / 'processed_data' / 'annotations' / 'test' / cat / f'{safe}.json'
    if not ap.exists():
        results.append({'video_id': vid_id, 'category': cat, 'status': 'NO_DATA'})
        continue
    ad = json.loads(ap.read_text())
    jpgs = sorted(fd.glob('*.jpg'))
    if len(jpgs) < 2:
        results.append({'video_id': vid_id, 'category': cat, 'status': 'NO_FRAMES'})
        continue

    # Load frames & run inference (NO GT used here!)
    sharp_frames = []
    cls_errs, lrn_errs = [], []
    vid_flags = set()

    for jp in jpgs:
        img_bgr = cv2.imread(str(jp))
        if img_bgr is None:
            continue
        fi = jp.stem.split('_')[-1].lstrip('0') or '0'
        ae = ad['frames'].get(fi)
        if not ae or not ae.get('objects') or not ae.get('projection_matrix'):
            continue

        # A6 ground-truth truncation status (evaluation only)
        gt_kp2d = np.array(ae['objects'][0]['keypoints_2d'][1:9], dtype=float)
        gt_trunc = bool(np.any((gt_kp2d < 0.01) | (gt_kp2d > 0.99)))

        # F5 Blur & Inference Truncation checks (no GT!)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        kp_lrn, conf_lrn, box_prob = detect_corners_learned(img_bgr)
        kp_cls = detect_corners_classical(img_bgr)

        cls_errs.append(float(np.mean(np.linalg.norm(kp_cls - np.clip(gt_kp2d, 0, 1), axis=1))))
        lrn_errs.append(float(np.mean(np.linalg.norm(kp_lrn - np.clip(gt_kp2d, 0, 1), axis=1))))

        pred_trunc = bool(np.any((kp_lrn < 0.015) | (kp_lrn > 0.985)))
        if blur_var < BLUR_THR:
            vid_flags.add('BLUR')
        if pred_trunc:
            vid_flags.add('TRUNCATED')
        if gt_trunc:
            a6_stats['trunc_total'] += 1
            if pred_trunc or blur_var < BLUR_THR:
                a6_stats['trunc_rejected'] += 1
        else:
            a6_stats['vis_total'] += 1
            if pred_trunc:
                a6_stats['vis_false_rejected'] += 1

        if blur_var >= BLUR_THR and not pred_trunc:
            T_mat = np.array(ae['T_cam'], dtype=float).reshape(4, 4)
            cam_pos = T_mat[:3, 3]
            sharp_frames.append((jp, img_bgr, ae, kp_lrn, conf_lrn, kp_cls, cam_pos))

    if len(sharp_frames) < 2:
        results.append({'video_id': vid_id, 'category': cat, 'status': 'REJECTED',
                        'quality_flags': sorted(vid_flags) or ['INSUFFICIENT_FRAMES']})
        continue

    # Pick frame pair with largest AR camera baseline (Method A requires >= 0.05m)
    best_pair = (0, len(sharp_frames) - 1)
    best_base = 0.0
    for i in range(len(sharp_frames)):
        for j in range(i + 1, len(sharp_frames)):
            b = float(np.linalg.norm(sharp_frames[i][6] - sharp_frames[j][6]))
            if b > best_base:
                best_base = b
                best_pair = (i, j)

    if best_base < MIN_BASELINE_M:
        results.append({'video_id': vid_id, 'category': cat, 'status': 'REJECTED',
                        'quality_flags': ['LOW_BASELINE'], 'baseline_m': best_base})
        continue

    # F3 Method A (Multi-view weighted DLT across all sharp views + Procrustes cuboid fit)
    t_a0 = time.perf_counter()
    pts3d_a = triangulate_8_corners(
        [s[2] for s in sharp_frames],
        [s[3] for s in sharp_frames],
        [s[4] for s in sharp_frames],
    )
    dims_a_m, fitted_a, res_a = fit_oriented_cuboid(pts3d_a)
    t_a = time.perf_counter() - t_a0

    # F4 Method B (Single-view AR ground-plane ray intersection metrology)
    t_b0 = time.perf_counter()
    s0 = sharp_frames[len(sharp_frames) // 2]
    ae0, kp0 = s0[2], s0[3]
    P_inv = np.linalg.pinv(np.array(ae0['projection_matrix'], dtype=float).reshape(4, 4))
    pn = np.array(ae0.get('plane_normal', [0.0, 1.0, 0.0]), dtype=float)
    pn_norm = np.linalg.norm(pn)
    pn = pn / pn_norm if pn_norm > 1e-6 else np.array([0.0, 1.0, 0.0])
    pc = np.array(ae0.get('plane_center', [0.0, -0.3, -1.0]), dtype=float)
    if np.linalg.norm(pc) < 0.1:
        pc = np.array([0.0, -0.3, -1.0])

    # Unproject 8 2D corners into camera rays & intersect lower 4 with ground plane
    rays = []
    for u, v in kp0:
        nx_c, ny_c = (2.0 * v - 1.0, 2.0 * u - 1.0) if NDC_SWAP else (2.0 * u - 1.0, 1.0 - 2.0 * v)
        pt_far = P_inv @ np.array([nx_c, ny_c, 1.0, 1.0])
        pt_far = pt_far[:3] / (pt_far[3] if abs(pt_far[3]) > 1e-8 else 1e-8)
        rays.append(pt_far / (np.linalg.norm(pt_far) + 1e-8))
    rays = np.asarray(rays)

    # Bottom face vertices = lower-y in image (higher v) or Objectron -y vertices [0,1,4,5]
    bot_idx = [0, 1, 4, 5]
    top_idx = [2, 3, 6, 7]
    if np.mean(kp0[top_idx, 1]) > np.mean(kp0[bot_idx, 1]):
        bot_idx, top_idx = top_idx, bot_idx

    bot_3d = []
    for idx_b in bot_idx:
        denom = float(np.dot(rays[idx_b], pn))
        t_hit = float(np.dot(pc, pn)) / (denom if abs(denom) > 1e-4 else -0.5)
        t_hit = float(np.clip(abs(t_hit), 0.25, 4.0))
        bot_3d.append(rays[idx_b] * t_hit)
    bot_3d = np.asarray(bot_3d)  # [4,3]

    # Ground-plane L and W from bottom face edges
    e1 = np.linalg.norm(bot_3d[1] - bot_3d[0])
    e2 = np.linalg.norm(bot_3d[3] - bot_3d[1])
    e3 = np.linalg.norm(bot_3d[2] - bot_3d[3])
    e4 = np.linalg.norm(bot_3d[0] - bot_3d[2])
    L_b = 0.5 * (e1 + e3)
    W_b = 0.5 * (e2 + e4)

    # Height from top-corner ray elevation over bottom corners along plane normal
    h_vals = []
    for bi, ti in zip(bot_idx, top_idx):
        # Closest point on top ray to vertical line through bot_3d[k] along pn
        b_pt = bot_3d[bot_idx.index(bi)]
        r_t = rays[ti]
        # Solve min ||s * r_t - (b_pt + h * pn)||
        M_ht = np.column_stack([r_t, -pn])
        sol, _, _, _ = np.linalg.lstsq(M_ht, b_pt, rcond=None)
        h_vals.append(abs(float(sol[1])))
    H_b = float(np.median(h_vals)) if h_vals else 0.15
    dims_b_m = np.sort(np.clip([L_b, W_b, H_b], 0.02, 1.5))[::-1]
    t_b = time.perf_counter() - t_b0

    flags = []
    if res_a > MAX_FIT_RES_M:
        flags.append('HIGH_FIT_RESIDUAL')

    # GT evaluation ONLY (strictly post-inference!)
    obj0 = ae0['objects'][0]
    gt_sc = np.sort(np.abs(np.array(obj0['scale_3d'], dtype=float)))[::-1]  # L>=W>=H in m
    gt_rot = np.array(obj0['rotation_3d'], dtype=float).reshape(3, 3)
    gt_tr  = np.array(obj0['translation_3d'], dtype=float)
    UNIT_8 = np.array([
        [-0.5,-0.5,-0.5],[-0.5,-0.5,0.5],[-0.5,0.5,-0.5],[-0.5,0.5,0.5],
        [ 0.5,-0.5,-0.5],[ 0.5,-0.5,0.5],[ 0.5,0.5,-0.5],[ 0.5,0.5,0.5],
    ], dtype=float) * np.array(obj0['scale_3d'], dtype=float)
    gt_corners_3d = (gt_rot @ UNIT_8.T).T + gt_tr

    a_cm = dims_a_m * 100.0
    b_cm = dims_b_m * 100.0
    g_cm = gt_sc * 100.0
    vol_a = float(np.prod(a_cm) / 5000.0)
    vol_b = float(np.prod(b_cm) / 5000.0)
    vol_g = float(np.prod(g_cm) / 5000.0)

    iou_a = approx_3d_iou(fitted_a, gt_corners_3d)
    mae_a = np.abs(a_cm - g_cm)
    mae_b = np.abs(b_cm - g_cm)

    # Save F6 wireframe visualization for first 6 test videos
    if saved_vis < 6:
        vis_img = s0[1].copy()
        H_v, W_v = vis_img.shape[:2]
        pts_v = (kp0 * np.array([W_v, H_v])).astype(int)
        for ii, jj in EDGES:
            cv2.line(vis_img, tuple(pts_v[ii]), tuple(pts_v[jj]), (0, 255, 163), 3)
        cv2.putText(vis_img, f'{cat} A: {a_cm[0]:.1f}x{a_cm[1]:.1f}x{a_cm[2]:.1f}cm', (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 163), 2)
        cv2.imwrite(str(VIS_DIR / f'F6_test_wireframe_{saved_vis}_{cat}.jpg'), vis_img)
        saved_vis += 1

    results.append({
        'video_id': vid_id,
        'category': cat,
        'status': 'OK',
        'method': 'Method_A_multiview',
        'quality_flags': flags,
        'baseline_m': round(best_base, 3),
        'fit_residual_m': round(res_a, 4),
        'learned_corner_err_norm': round(float(np.mean(lrn_errs)), 4),
        'classical_corner_err_norm': round(float(np.mean(cls_errs)), 4),
        'method_a': {
            'L_cm': round(float(a_cm[0]), 2), 'W_cm': round(float(a_cm[1]), 2), 'H_cm': round(float(a_cm[2]), 2),
            'vol_wt_kg': round(vol_a, 3), 'iou_3d': round(iou_a, 3),
            'mae_cm': [round(float(x), 2) for x in mae_a],
            'vol_err_pct': round(abs(vol_a - vol_g) / max(vol_g, 1e-6), 3),
            'time_s': round(t_a, 4),
        },
        'method_b': {
            'L_cm': round(float(b_cm[0]), 2), 'W_cm': round(float(b_cm[1]), 2), 'H_cm': round(float(b_cm[2]), 2),
            'vol_wt_kg': round(vol_b, 3),
            'mae_cm': [round(float(x), 2) for x in mae_b],
            'vol_err_pct': round(abs(vol_b - vol_g) / max(vol_g, 1e-6), 3),
            'time_s': round(t_b, 4),
        },
        'gt': {'L_cm': round(float(g_cm[0]), 2), 'W_cm': round(float(g_cm[1]), 2),
               'H_cm': round(float(g_cm[2]), 2), 'vol_wt_kg': round(vol_g, 3)},
    })

with open(TEST_DIR / 'test_results_all.json', 'w') as f:
    json.dump({'results': results, 'a6_stats': a6_stats}, f, indent=2)

ok = [r for r in results if r.get('status') == 'OK']
print(f'\\nEvaluated: {len(ok)}/{len(results)} test videos')
if ok:
    print(f'F2 Corner Error (norm) -> Learned MobileNetV3: {np.mean([r["learned_corner_err_norm"] for r in ok]):.4f} | '
          f'Classical CV: {np.mean([r["classical_corner_err_norm"] for r in ok]):.4f}')
    a_mae = np.mean([r['method_a']['mae_cm'] for r in ok], axis=0)
    b_mae = np.mean([r['method_b']['mae_cm'] for r in ok], axis=0)
    a_vol15 = np.mean([r['method_a']['vol_err_pct'] <= 0.15 for r in ok])
    b_vol15 = np.mean([r['method_b']['vol_err_pct'] <= 0.15 for r in ok])
    a_iou = np.mean([r['method_a']['iou_3d'] for r in ok])
    a_lat = np.mean([r['method_a']['time_s'] for r in ok])
    print(f'Method A MAE (L,W,H cm): {a_mae[0]:.2f}, {a_mae[1]:.2f}, {a_mae[2]:.2f} | Mean 3D IoU: {a_iou:.3f} | Vol+-15%: {a_vol15*100:.1f}% | Latency: {a_lat:.4f}s')
    print(f'Method B MAE (L,W,H cm): {b_mae[0]:.2f}, {b_mae[1]:.2f}, {b_mae[2]:.2f} | Vol+-15%: {b_vol15*100:.1f}%')
print(f'A6 Truncation Rejection: {a6_stats}')
"""),

code("""# ============================================================
# CELL 15 — FINAL EVALUATION REPORT (SAVE TO DRIVE)
# ============================================================
import json, time, numpy as np
from pathlib import Path

DR = Path(CONFIG['drive_root'])
test_payload = json.loads((DR / 'test_results' / 'test_results_all.json').read_text())
results = test_payload['results']
a6 = test_payload['a6_stats']
history = json.loads((DR / 'training_logs' / 'training_history.json').read_text())
calib = json.loads((DR / 'calibration' / 'chessboard_calibration.json').read_text())
best_meta = json.loads((DR / 'best_model' / 'best_model_meta.json').read_text())
exp_meta = json.loads((DR / 'exported_models' / 'model_metadata.json').read_text())

ok = [r for r in results if r.get('status') == 'OK']
rej = [r for r in results if r.get('status') == 'REJECTED']

def cat_summary(sub):
    if not sub:
        return {}
    mae_a = np.mean([r['method_a']['mae_cm'] for r in sub], axis=0)
    return {
        'count': len(sub),
        'learned_corner_err_norm': round(float(np.mean([r['learned_corner_err_norm'] for r in sub])), 4),
        'classical_corner_err_norm': round(float(np.mean([r['classical_corner_err_norm'] for r in sub])), 4),
        'method_a_mae_L_W_H_cm': [round(float(x), 2) for x in mae_a],
        'method_a_mean_3d_iou': round(float(np.mean([r['method_a']['iou_3d'] for r in sub])), 3),
        'method_a_vol15_pct': round(float(np.mean([r['method_a']['vol_err_pct'] <= 0.15 for r in sub])) * 100, 1),
    }

trunc_rate = (a6['trunc_rejected'] / max(1, a6['trunc_total'])) * 100
false_rej  = (a6['vis_false_rejected'] / max(1, a6['vis_total'])) * 100

report = {
    'generated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ'),
    'dataset': {
        'train_videos': len(manifest['splits']['train']),
        'val_videos': len(manifest['splits']['val']),
        'test_videos': len(manifest['splits']['test']),
        'train_images': len(train_ds),
        'val_images': len(val_ds),
    },
    'model': {
        'architecture': 'MobileNetV3-Large (pretrained ImageNet) -> BoxCornerNet',
        'epochs_completed': len(history),
        'best_epoch': best_meta['epoch'],
        'best_val_dist_norm': best_meta['best_val_metric'],
        'onnx_parity_max_diff': exp_meta['onnx_parity_max_diff'],
    },
    'acceptance_criteria': {
        'A1_calib_rms_px': {'value': round(calib['rms_px'], 4), 'pass': calib['A1_pass']},
        'A2_method_a_mae_cm': [round(float(x), 2) for x in np.mean([r['method_a']['mae_cm'] for r in ok], axis=0)] if ok else None,
        'A3_vol15_pct': round(float(np.mean([r['method_a']['vol_err_pct'] <= 0.15 for r in ok])) * 100, 1) if ok else None,
        'A4_mean_3d_iou': round(float(np.mean([r['method_a']['iou_3d'] for r in ok])), 3) if ok else None,
        'A5_method_b_mae_cm': [round(float(x), 2) for x in np.mean([r['method_b']['mae_cm'] for r in ok], axis=0)] if ok else None,
        'A6_trunc_reject_pct': round(trunc_rate, 1),
        'A6_false_reject_pct': round(false_rej, 1),
        'A7_latency_s': round(float(np.mean([r['method_a']['time_s'] for r in ok])), 4) if ok else None,
    },
    'per_category': {
        'cereal_box': cat_summary([r for r in ok if r['category'] == 'cereal_box']),
        'book': cat_summary([r for r in ok if r['category'] == 'book']),
    },
    'rejected_test_videos': len(rej),
    'artifacts': {
        'best_checkpoint': str(DR / 'best_model' / 'best_checkpoint.pt'),
        'exported_pt': str(DR / 'exported_models' / 'boxcornernet_best.pt'),
        'exported_onnx': str(DR / 'exported_models' / 'boxcornernet_best.onnx'),
        'manifest': str(DR / 'dataset_manifest' / 'dataset_manifest.json'),
        'training_history': str(DR / 'training_logs' / 'training_history.json'),
        'test_results': str(DR / 'test_results' / 'test_results_all.json'),
    },
}

out_json = DR / 'reports' / 'final_evaluation_report.json'
out_json.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print(f'\\nSaved final report: {out_json}')
"""),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4", "mount_drive": True},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_path = Path(__file__).parent / "Objectron_BoxDim_Complete.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
print(f"All {len(cells)} cells syntax-verified & written to {out_path}")
