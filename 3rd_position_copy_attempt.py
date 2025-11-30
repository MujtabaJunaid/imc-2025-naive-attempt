import sys
import os
import shutil
import gc
import time
import warnings
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import torch
import torch.nn.functional as F
import networkx as nx
import timm
import concurrent.futures
import logging
from typing import List, Tuple, Dict, Optional

warnings.filterwarnings("ignore")
sys.modules['accelerate'] = None
START_TIME = time.time()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

print("--- Phase 0: Loading Offline Libraries ---")

INPUT_LIB_ROOT = '/kaggle/input/updtd-nb-2'
OFFLINE_PKG_NAME = 'offline_packages'
INPUT_LIB_PATH = None

for root, dirs, files in os.walk(INPUT_LIB_ROOT):
    if OFFLINE_PKG_NAME in dirs:
        INPUT_LIB_PATH = os.path.join(root, OFFLINE_PKG_NAME)
        break

if INPUT_LIB_PATH:
    if INPUT_LIB_PATH not in sys.path:
        sys.path.insert(0, INPUT_LIB_PATH)
    print(f"   Libraries added to path: {INPUT_LIB_PATH}")
else:
    print(f"   CRITICAL: '{OFFLINE_PKG_NAME}' not found.")

def local_load_state_dict_from_url(url, map_location=None, file_name=None, check_hash=False, progress=True):
    filename = os.path.basename(url)
    
    if 'aliked-n16' in filename:
        local_path = '/kaggle/input/weights-updated-4/aliked-n16.pth'
    elif 'superpoint_v1' in filename:
        local_path = '/kaggle/input/weights-updated-4/superpoint_v1.pth'
    elif 'aliked_lightglue' in filename:
        local_path = '/kaggle/input/weights-updated-4/lightglue_aliked_v0-1_arxiv.pth'
    else:
        return torch.load(filename, map_location=map_location)
        
    return torch.load(local_path, map_location=map_location)

torch.hub.load_state_dict_from_url = local_load_state_dict_from_url

try:
    import pycolmap
    HAS_PYCOLMAP = True
except ImportError:
    HAS_PYCOLMAP = False
    logger.warning("pycolmap not available - reconstruction will be skipped")

from lightglue import ALIKED, LightGlue

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    logger.warning("FAISS not available - falling back to numpy similarity")

class Config:
    BASE_PATH = Path('/kaggle/input/image-matching-challenge-2025')
    TRAIN_PATH = BASE_PATH / 'train'
    TEST_PATH = BASE_PATH / 'test'
    WORK_DIR = Path('/kaggle/working')
    
    PRE_MATCH_LONGSIDE = 960
    TILED_MATCH_LONGSIDE = 1216 
    
    GLOBAL_TOPK = 50 
    SIM_THRESHOLD = 0.2 
    
    PRE_MATCH_CONFIDENCE = 0.2
    PRE_MATCH_MIN_INLIERS = 40 
    
    RANSAC_THRESH = 3.0
    FINAL_MIN_MATCHES = 30
    
    TIME_LIMIT = 8.5 * 3600 
    BATCH_SIZE = 8
    IMAGE_CACHE_SIZE = 30 
    CLEANUP_INTERVAL = 1

NUM_GPUS = torch.cuda.device_count()
print(f"   Detected {NUM_GPUS} GPUs. Parallel Processing Active.")

def check_timeout():
    elapsed = time.time() - START_TIME
    if elapsed > Config.TIME_LIMIT:
        logger.warning(f"Timeout limit reached: {elapsed/3600:.2f} hours")
        return True
    return False

def load_image_tensor(img, device, long_side):
    """Resize image and convert to tensor for LightGlue"""
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().to(device) / 255.0
    return tensor, scale

class RonniPipelineMatcher:
    def __init__(self, device_id):
        self.device = torch.device(f'cuda:{device_id}')
        
        self.extractor = ALIKED(
            max_num_keypoints=4096, 
            detection_threshold=0.01, 
            resize=None 
        ).eval().to(self.device)
        
        self.matcher = LightGlue(features='aliked', depth_confidence=-1, width_confidence=-1).eval().to(self.device)

    def split_image(self, image_tensor):
        """
        Split image into 4 quadrants + 1 resized version (50%).
        Returns: List of 5 tensors and coordinate offsets.
        """
        _, h, w = image_tensor.shape
        h_crop = h if h % 2 == 0 else h - 1
        w_crop = w if w % 2 == 0 else w - 1
        
        img = image_tensor[:, :h_crop, :w_crop]
        h_half, w_half = h_crop // 2, w_crop // 2
        
        t1 = img[:, :h_half, :w_half]
        t2 = img[:, :h_half, w_half:]
        t3 = img[:, h_half:, :w_half]
        t4 = img[:, h_half:, w_half:]
        t5 = F.interpolate(img.unsqueeze(0), size=(h_half, w_half), mode='bilinear', align_corners=False).squeeze(0)
        
        tiles = [t1, t2, t3, t4, t5]
        
        offsets = [
            (0, 0, 1.0),            
            (w_half, 0, 1.0),       
            (0, h_half, 1.0),       
            (w_half, h_half, 1.0),  
            (0, 0, 2.0)             
        ]
        
        return tiles, offsets

    def extract_features(self, tensor):
        """Helper to extract and cache features for a single tile/image"""
        with torch.no_grad():
            return self.extractor({'image': tensor.unsqueeze(0)})

    def match_features(self, f0, f1):
        """Run LightGlue on pre-extracted features"""
        with torch.no_grad():
            matches = self.matcher({'image0': f0, 'image1': f1})
            
            kpts0 = f0['keypoints'][0]
            kpts1 = f1['keypoints'][0]
            matches_idx = matches['matches'][0]
            scores = matches['scores'][0]
            
            valid = scores > Config.PRE_MATCH_CONFIDENCE
            matches_idx = matches_idx[valid]
            
            if len(matches_idx) == 0:
                return np.empty((0, 2)), np.empty((0, 2))
                
            mkpts0 = kpts0[matches_idx[:, 0]].cpu().numpy()
            mkpts1 = kpts1[matches_idx[:, 1]].cpu().numpy()
            
            return mkpts0, mkpts1

    def restore_coords(self, kpts, w_orig):
        """
        Reverse the 90 degree CCW rotation.
        Logic: The image was rotated 90 CCW. So (x, y) in rotated image corresponds to 
        (w_orig - y, x) in original image.
        """
        if len(kpts) == 0: return kpts
        
        restored = np.zeros_like(kpts)
        restored[:, 0] = w_orig - kpts[:, 1]
        restored[:, 1] = kpts[:, 0]          
        return restored

    def run_ronni_pipeline(self, img0_raw, img1_raw):
        orig_h_1, orig_w_1 = img1_raw.shape[:2]

        t_pre0, s_pre0 = load_image_tensor(img0_raw, self.device, Config.PRE_MATCH_LONGSIDE)
        t_pre1, s_pre1 = load_image_tensor(img1_raw, self.device, Config.PRE_MATCH_LONGSIDE)
        
        feats_pre0 = self.extract_features(t_pre0)
        feats_pre1 = self.extract_features(t_pre1)
        
        mkpts0_pre, mkpts1_pre = self.match_features(feats_pre0, feats_pre1)
        
        rotation_applied = False
        
        if len(mkpts0_pre) < Config.PRE_MATCH_MIN_INLIERS:
            t_pre1_rot = torch.rot90(t_pre1, 1, [1, 2])
            feats_pre1_rot = self.extract_features(t_pre1_rot)
            
            mkpts0_rot, mkpts1_rot = self.match_features(feats_pre0, feats_pre1_rot)
            
            if len(mkpts0_rot) > len(mkpts0_pre):
                mkpts0_pre = mkpts0_rot
                mkpts1_pre = mkpts1_rot
                rotation_applied = True
                
                img1_raw = cv2.rotate(img1_raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            else:
                if len(mkpts0_pre) < Config.PRE_MATCH_MIN_INLIERS:
                    return 0
                    
        t_tile0, s_tile0 = load_image_tensor(img0_raw, self.device, Config.TILED_MATCH_LONGSIDE)
        t_tile1, s_tile1 = load_image_tensor(img1_raw, self.device, Config.TILED_MATCH_LONGSIDE)
        
        tiles0, offsets0 = self.split_image(t_tile0)
        tiles1, offsets1 = self.split_image(t_tile1)
        
        tile_feats0 = [self.extract_features(t) for t in tiles0]
        tile_feats1 = [self.extract_features(t) for t in tiles1]
        
        all_mkpts0, all_mkpts1 = [], []
        
        if len(mkpts0_pre) > 0:
            all_mkpts0.append(mkpts0_pre / s_pre0)
            all_mkpts1.append(mkpts1_pre / s_pre1)

        for i in range(5):
            for j in range(5):
                k0, k1 = self.match_features(tile_feats0[i], tile_feats1[j])
                
                if len(k0) > 0:
                    k0 = k0 * offsets0[i][2] 
                    k1 = k1 * offsets1[j][2]
                    
                    k0 = k0 + np.array([offsets0[i][0], offsets0[i][1]])
                    k1 = k1 + np.array([offsets1[j][0], offsets1[j][1]])
                    
                    all_mkpts0.append(k0 / s_tile0)
                    all_mkpts1.append(k1 / s_tile1)
        
        if not all_mkpts0: return 0
        
        final_kp0 = np.concatenate(all_mkpts0)
        final_kp1 = np.concatenate(all_mkpts1)
        
        if rotation_applied:
            final_kp1 = self.restore_coords(final_kp1, orig_w_1)

        if len(final_kp0) < 8: return 0
        
        try:
            _, mask = cv2.findFundamentalMat(
                final_kp0, final_kp1, 
                cv2.USAC_MAGSAC, 
                Config.RANSAC_THRESH, 
                0.9999, 
                maxIters=50000
            )
        except cv2.error:
            return 0
            
        if mask is None: return 0
        inliers_count = mask.sum()
        
        return inliers_count

class ImageCache:
    def __init__(self, max_size=50):
        self.cache = {}
        self.access_order = []
        self.max_size = max_size
    
    def get(self, path: str):
        path_str = str(path)
        if path_str in self.cache:
            self.access_order.remove(path_str)
            self.access_order.append(path_str)
            return self.cache[path_str].copy()
        
        img = cv2.imread(path_str)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if len(self.cache) >= self.max_size:
            oldest = self.access_order.pop(0)
            del self.cache[oldest]
        
        self.cache[path_str] = img
        self.access_order.append(path_str)
        return img.copy()

def gpu_worker_ronni(gpu_id, pair_list, img_paths, image_cache):
    """Worker function for specific GPU"""
    results = []
    matcher = RonniPipelineMatcher(device_id=gpu_id)
    
    for idx, (i, j) in enumerate(pair_list):
        if check_timeout(): break
        
        img0 = image_cache.get(img_paths[i])
        img1 = image_cache.get(img_paths[j])
        
        if img0 is None or img1 is None: continue
        
        try:
            inliers = matcher.run_ronni_pipeline(img0, img1)
            if inliers >= Config.FINAL_MIN_MATCHES:
                results.append((i, j, inliers))
        except Exception as e:
            logger.error(f"Pair ({i},{j}) failed on GPU {gpu_id}: {e}")
        
        if idx > 0 and idx % Config.CLEANUP_INTERVAL == 0:
            torch.cuda.empty_cache()
            gc.collect()

    del matcher
    torch.cuda.empty_cache()
    return results

class GlobalRetriever:
    def __init__(self):
        self.device = torch.device('cuda:0')
        weights_path = '/kaggle/input/weights-updated-4/dinov2_base_weights.pth'
        self.model = None
        
        if os.path.exists(weights_path):
            try:
                self.model = timm.create_model(
                    'vit_base_patch14_dinov2.lvd142m', 
                    pretrained=False, num_classes=0
                ).to(self.device)
                self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
                self.model.eval()
            except: pass

    def extract_batched(self, img_paths, batch_size=8):
        if self.model is None:
            return np.random.randn(len(img_paths), 768).astype('float32')
        
        all_features = []
        for i in range(0, len(img_paths), batch_size):
            if check_timeout(): break
            batch_paths = img_paths[i:i+batch_size]
            batch_imgs = []
            
            for path in batch_paths:
                img = cv2.imread(str(path))
                if img is None:
                    batch_imgs.append(torch.zeros(3, 518, 518))
                else:
                    img = cv2.resize(img, (518, 518))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    t_img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                    batch_imgs.append(t_img)
            
            batch_tensor = torch.stack(batch_imgs).to(self.device)
            with torch.no_grad():
                feats = self.model(batch_tensor)
            all_features.append(feats.cpu().numpy())
            
        return np.vstack(all_features)

def find_top_k_pairs(features, k=50):
    n = len(features)
    if HAS_FAISS and n > 100:
        faiss.normalize_L2(features)
        index = faiss.IndexFlatIP(features.shape[1])
        index.add(features)
        distances, indices = index.search(features, k + 1)
        pairs = set()
        for i, neighbors in enumerate(indices):
            for idx_j, j in enumerate(neighbors[1:]):
                if distances[i][idx_j+1] < Config.SIM_THRESHOLD:
                    continue
                if j > i: pairs.add((i, int(j)))
        return list(pairs)
    else:
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        sim = (features / (norms + 1e-6)) @ (features / (norms + 1e-6)).T
        pairs = []
        for i in range(n):
            sim[i, i] = -1
            top = np.argsort(sim[i])[::-1][:k]
            for j in top:
                if sim[i, j] < Config.SIM_THRESHOLD:
                    continue
                if j > i: pairs.append((i, j))
        return list(set(pairs))

class SceneClusterer:
    @staticmethod
    def process(G, img_paths):
        if G.number_of_nodes() == 0:
            return {'scene_0': [p.name for p in img_paths]}, []
        try:
            components = list(nx.connected_components(G))
        except:
            return {'scene_0': [p.name for p in img_paths]}, []
        
        scenes = {}
        outliers = []
        components.sort(key=len, reverse=True)
        
        for idx, comp in enumerate(components):
            if len(comp) < 3 and len(components) > 1:
                for node_idx in comp: outliers.append(img_paths[node_idx].name)
            else:
                scenes[f"scene_{idx}"] = [img_paths[n].name for n in comp]
        
        if len(scenes) == 0:
            return {'scene_0': [p.name for p in img_paths]}, []
        return scenes, outliers

class Reconstructor:
    def __init__(self, image_dir):
        self.image_dir = image_dir
    
    def run(self, scenes, output_path):
        if not HAS_PYCOLMAP: return {}
        
        all_poses = {}
        for scene_name, img_list in scenes.items():
            if check_timeout(): break
            
            scene_out = output_path / scene_name
            scene_out.mkdir(parents=True, exist_ok=True)
            db_path = scene_out / 'database.db'
            if os.path.exists(db_path): os.remove(db_path)
            
            try:
                pycolmap.extract_features(
                    str(db_path), str(self.image_dir), 
                    image_names=[str(x) for x in img_list]
                )
                pycolmap.match_exhaustive(str(db_path))
                maps = pycolmap.incremental_mapping(
                    str(db_path), str(self.image_dir), str(scene_out)
                )
                
                if maps:
                    models = list(maps.values()) if isinstance(maps, dict) else [maps]
                    
                    models.sort(key=lambda x: x.num_registered_images(), reverse=False)
                    
                    scene_poses = {}
                    for model in models:
                        for img_id, img in model.images.items():
                            pose = img.cam_from_world()
                            scene_poses[img.name] = {
                                'R': pose.rotation.matrix(), 
                                't': pose.translation
                            }
                    all_poses[scene_name] = scene_poses
            except Exception as e:
                logger.error(f"Reconstruction failed for {scene_name}: {e}")
        return all_poses

def process_dataset(dataset_name):
    print(f"\n=== Processing {dataset_name} ===")
    if check_timeout(): return []
    
    if (Config.TEST_PATH / dataset_name).exists(): 
        d_path = Config.TEST_PATH / dataset_name
    else: 
        d_path = Config.TRAIN_PATH / dataset_name
    
    img_paths = sorted(list(d_path.glob('*.png')) + list(d_path.glob('*.jpg')))
    if not img_paths:
        img_paths = sorted(list(d_path.rglob('*.png')) + list(d_path.rglob('*.jpg')))
    
    if not img_paths: return []
    
    retriever = GlobalRetriever()
    global_feats = retriever.extract_batched(img_paths, batch_size=Config.BATCH_SIZE)
    del retriever
    torch.cuda.empty_cache()
    
    pairs = find_top_k_pairs(global_feats, k=Config.GLOBAL_TOPK)
    logger.info(f"Generated {len(pairs)} candidate pairs.")
    
    G = nx.Graph()
    G.add_nodes_from(range(len(img_paths)))
    
    if pairs:
        chunk_size = (len(pairs) + NUM_GPUS - 1) // NUM_GPUS
        pair_chunks = [pairs[i:i + chunk_size] for i in range(0, len(pairs), chunk_size)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
            futures = []
            for gpu_id in range(min(NUM_GPUS, len(pair_chunks))):
                cache_instance = ImageCache(max_size=Config.IMAGE_CACHE_SIZE)
                futures.append(executor.submit(gpu_worker_ronni, gpu_id, pair_chunks[gpu_id], img_paths, cache_instance))
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    for i, j, w in future.result():
                        G.add_edge(i, j, weight=w)
                except Exception as e: 
                    logger.error(f"Batch failed: {e}")
        gc.collect()

    scenes, outliers = SceneClusterer.process(G, img_paths)
    recon = Reconstructor(d_path)
    work_out = Config.WORK_DIR / dataset_name
    poses = recon.run(scenes, work_out)
    
    results = []
    identity_R = '1.0;0.0;0.0;0.0;1.0;0.0;0.0;0.0;1.0'
    identity_t = '0.0;0.0;0.0'
    
    for p in img_paths:
        name = p.name
        R_str, t_str = identity_R, identity_t
        assigned_scene = None
        
        for scene_name, scene_poses in poses.items():
            if name in scene_poses:
                pose_data = scene_poses[name]
                R_flat = pose_data['R'].flatten()
                t_flat = pose_data['t'].flatten()
                
                if (np.isnan(R_flat).any() or np.isnan(t_flat).any() or 
                    np.isinf(R_flat).any() or np.isinf(t_flat).any()):
                      R_str, t_str = identity_R, identity_t
                else:
                    R_str = ';'.join(map(str, R_flat))
                    t_str = ';'.join(map(str, t_flat))
                
                assigned_scene = scene_name
                break
        
        if assigned_scene is None:
            found = False
            for s_name, s_imgs in scenes.items():
                if name in s_imgs: assigned_scene = s_name; found = True; break
            if not found: assigned_scene = list(scenes.keys())[0] if len(scenes) > 0 else "scene_0"

        results.append({
            'dataset': dataset_name,
            'scene': assigned_scene,
            'image': name, 
            'rotation_matrix': R_str,
            'translation_vector': t_str
        })
    return results

def main():
    all_res = []
    target_path = Config.TEST_PATH if (Config.TEST_PATH.exists() and any(Config.TEST_PATH.iterdir())) else Config.TRAIN_PATH
    datasets = [x.name for x in target_path.iterdir() if x.is_dir()]
    
    if not datasets:
        all_res.append({
            'image_id': 0, 'dataset': 'd', 'scene': 's', 'image': 'test.png', 
            'rotation_matrix': '1.0;0.0;0.0;0.0;1.0;0.0;0.0;0.0;1.0', 
            'translation_vector': '0.0;0.0;0.0'
        })
    else:
        for ds in datasets:
            if check_timeout(): break
            all_res.extend(process_dataset(ds))
        
    df = pd.DataFrame(all_res)
    
    if 'image_id' not in df.columns:
        df.reset_index(drop=True, inplace=True)
        df.insert(0, 'image_id', df.index)
        
    for col in ['dataset', 'scene', 'image']:
        if col in df.columns:
            df[col] = df[col].fillna('unknown')
            
    default_R = '1.0;0.0;0.0;0.0;1.0;0.0;0.0;0.0;1.0'
    default_t = '0.0;0.0;0.0'
    if 'rotation_matrix' not in df.columns: df['rotation_matrix'] = default_R
    if 'translation_vector' not in df.columns: df['translation_vector'] = default_t
    
    df['rotation_matrix'] = df['rotation_matrix'].fillna(default_R)
    df['translation_vector'] = df['translation_vector'].fillna(default_t)

    cols = ['image_id', 'dataset', 'scene', 'image', 'rotation_matrix', 'translation_vector']
    df[cols].to_csv('submission.csv', index=False)
    print("\n✓ Saved submission.csv")
    if not df.empty: print(df.head())

if __name__ == "__main__":
    main()
