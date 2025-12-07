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
import networkx as nx
import timm
import concurrent.futures
from functools import lru_cache
import logging
from typing import List, Tuple, Dict, Optional

# ==================================================================================
# PHASE 0: SETUP & OFFLINE OVERRIDES
# ==================================================================================
warnings.filterwarnings("ignore")
sys.modules['accelerate'] = None
START_TIME = time.time()

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

print("--- Phase 0: Loading Offline Libraries ---")

# 1. LIB PATH SETUP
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

# 2. TORCH HUB INTERCEPTOR
def local_load_state_dict_from_url(url, map_location=None, file_name=None, check_hash=False, progress=True):
    filename = os.path.basename(url)
    if 'aliked-n16' in filename:
        local_path = '/kaggle/input/weights-updated/aliked-n16.pth'
    elif 'superpoint_v1' in filename:
        local_path = '/kaggle/input/weights-updated/superpoint_v1.pth'
    elif 'aliked_lightglue' in filename:
        local_path = '/kaggle/input/weights-updated/lightglue_aliked_v0-1_arxiv.pth'
    elif 'superpoint_lightglue' in filename:
        local_path = '/kaggle/input/weights-updated/superpoint_lightglue.pth'
    else:
        return torch.load(filename, map_location=map_location)
        
    return torch.load(local_path, map_location=map_location)

torch.hub.load_state_dict_from_url = local_load_state_dict_from_url

# 3. IMPORTS
try:
    import pycolmap
    HAS_PYCOLMAP = True
except ImportError:
    HAS_PYCOLMAP = False
    logger.warning("pycolmap not available - reconstruction will be skipped")

from lightglue import ALIKED, SuperPoint, LightGlue

# Try to import FAISS for optimized similarity search
try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    logger.warning("FAISS not available - falling back to numpy similarity")

# ==================================================================================
# CONFIGURATION
# ==================================================================================
class Config:
    BASE_PATH = Path('/kaggle/input/image-matching-challenge-2025')
    TRAIN_PATH = BASE_PATH / 'train'
    TEST_PATH = BASE_PATH / 'test'
    WORK_DIR = Path('/kaggle/working')
    
    # Optimized Constants
    MAX_IMG_SIZE = 1280        
    GLOBAL_TOPK = 30           
    STEP1_MIN_MATCHES = 15     
    FINAL_MIN_MATCHES = 150    
    RANSAC_THRESH = 3.0
    TIME_LIMIT = 8.5 * 3600
    
    # New: Performance tuning
    BATCH_SIZE = 8            # For global retrieval batching
    IMAGE_CACHE_SIZE = 100    # Max images in memory
    CLEANUP_INTERVAL = 10     # GPU cleanup every N iterations

# Detect GPUs
NUM_GPUS = torch.cuda.device_count()
print(f"   Detected {NUM_GPUS} GPUs. Parallel Mode Enabled.")

# ==================================================================================
# UTILS
# ==================================================================================
def check_timeout():
    elapsed = time.time() - START_TIME
    if elapsed > Config.TIME_LIMIT:
        logger.warning(f"Timeout reached: {elapsed:.2f}s")
        return True
    return False

def resize_image(img, max_size=1280):
    h, w = img.shape[:2]
    scale = max_size / max(h, w)
    if scale < 1.0:
        new_h, new_w = int(h * scale), int(w * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale
    return img, 1.0

def get_crop_region(kpts, h, w, padding=50):
    if len(kpts) == 0: return None
    min_x, min_y = np.min(kpts, axis=0)
    max_x, max_y = np.max(kpts, axis=0)
    x1 = max(0, int(min_x - padding))
    y1 = max(0, int(min_y - padding))
    x2 = min(w, int(max_x + padding))
    y2 = min(h, int(max_y + padding))
    if x2 - x1 < 50 or y2 - y1 < 50: return None
    return (x1, y1, x2, y2)

# ==================================================================================
# IMAGE CACHE
# ==================================================================================
class ImageCache:
    """LRU cache for images to avoid redundant disk reads"""
    def __init__(self, max_size=100):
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
        if img is None:
            return None
        
        if len(self.cache) >= self.max_size:
            oldest = self.access_order.pop(0)
            del self.cache[oldest]
        
        self.cache[path_str] = img
        self.access_order.append(path_str)
        return img.copy()

# ==================================================================================
# CLASS: ENSEMBLE MATCHER (GPU Aware)
# ==================================================================================
class EnsembleMatcher:
    def __init__(self, device_id):
        self.device = torch.device(f'cuda:{device_id}')
        logger.info(f"Initializing EnsembleMatcher on GPU {device_id}")
        
        # 1. SuperPoint
        try:
            self.sp_extractor = SuperPoint(max_num_keypoints=2048).eval().to(self.device)
            self.sp_matcher = LightGlue(features='superpoint').eval().to(self.device)
            self.has_sp = True
        except Exception as e:
            self.has_sp = False
            logger.warning(f"   ✗ SuperPoint failed on GPU {device_id}: {e}")

        # 2. ALIKED
        self.aliked_extractor = ALIKED(
            max_num_keypoints=2048, 
            detection_threshold=0.01, 
            resize=Config.MAX_IMG_SIZE
        ).eval().to(self.device)
        self.aliked_matcher = LightGlue(features='aliked').eval().to(self.device)
        
        # 3. SIFT (CPU)
        self.sift = cv2.SIFT_create(nfeatures=2048)
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))

    def run_ensemble(self, img0_raw, img1_raw):
        img0, scale0 = resize_image(img0_raw, Config.MAX_IMG_SIZE)
        img1, scale1 = resize_image(img1_raw, Config.MAX_IMG_SIZE)
        
        t_img0 = torch.from_numpy(cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.device) / 255.0
        t_img1 = torch.from_numpy(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.device) / 255.0
        
        matches_collection = []
        
        # === STEP 1: SuperPoint ===
        if self.has_sp:
            with torch.no_grad():
                f0 = self.sp_extractor({'image': t_img0[None]})
                f1 = self.sp_extractor({'image': t_img1[None]})
                m_sp = self.sp_matcher({'image0': f0, 'image1': f1})
                matches = m_sp['matches'][0]
                
                if len(matches) >= Config.STEP1_MIN_MATCHES:
                    kp0 = f0['keypoints'][0][matches[:, 0]].cpu().numpy()
                    kp1 = f1['keypoints'][0][matches[:, 1]].cpu().numpy()
                    matches_collection.append((kp0, kp1))

        # === STEP 2: ALIKED ===
        with torch.no_grad():
            f0_a = self.aliked_extractor({'image': t_img0[None]})
            f1_a = self.aliked_extractor({'image': t_img1[None]})
            m_a = self.aliked_matcher({'image0': f0_a, 'image1': f1_a})
            matches = m_a['matches'][0]
            
            if len(matches) > 0:
                kp0 = f0_a['keypoints'][0][matches[:, 0]].cpu().numpy()
                kp1 = f1_a['keypoints'][0][matches[:, 1]].cpu().numpy()
                matches_collection.append((kp0, kp1))

        # === STEP 3: SIFT ===
        g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        skp0, sdes0 = self.sift.detectAndCompute(g0, None)
        skp1, sdes1 = self.sift.detectAndCompute(g1, None)
        
        if sdes0 is not None and sdes1 is not None and len(sdes0) > 2 and len(sdes1) > 2:
            try:
                knn = self.flann.knnMatch(sdes0, sdes1, k=2)
                good = []
                for match_pair in knn:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < 0.75 * n.distance:
                            good.append(m)
                
                if len(good) > 0:
                    kp0 = np.array([skp0[m.queryIdx].pt for m in good])
                    kp1 = np.array([skp1[m.trainIdx].pt for m in good])
                    matches_collection.append((kp0, kp1))
            except: pass

        if not matches_collection: return 0

        # === STEP 4: Generate Crops ===
        all_kp0 = np.concatenate([x[0] for x in matches_collection])
        all_kp1 = np.concatenate([x[1] for x in matches_collection])
        crop0_rect = get_crop_region(all_kp0, img0.shape[0], img0.shape[1])
        crop1_rect = get_crop_region(all_kp1, img1.shape[0], img1.shape[1])
        
        # === STEP 5 & 6: Crop Matching ===
        if crop0_rect and crop1_rect:
            x1a, y1a, x2a, y2a = crop0_rect
            x1b, y1b, x2b, y2b = crop1_rect
            crop0 = img0[y1a:y2a, x1a:x2a]
            crop1 = img1[y1b:y2b, x1b:x2b]
            
            if crop0.size > 0 and crop1.size > 0:
                tc0 = torch.from_numpy(cv2.cvtColor(crop0, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.device) / 255.0
                tc1 = torch.from_numpy(cv2.cvtColor(crop1, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().to(self.device) / 255.0
                
                # 5. ALIKED on Crops
                with torch.no_grad():
                    fc0 = self.aliked_extractor({'image': tc0[None]})
                    fc1 = self.aliked_extractor({'image': tc1[None]})
                    mc = self.aliked_matcher({'image0': fc0, 'image1': fc1})
                    matches = mc['matches'][0]
                    if len(matches) > 0:
                        ckp0 = fc0['keypoints'][0][matches[:, 0]].cpu().numpy() + np.array([x1a, y1a])
                        ckp1 = fc1['keypoints'][0][matches[:, 1]].cpu().numpy() + np.array([x1b, y1b])
                        matches_collection.append((ckp0, ckp1))
                
                # 6. SuperPoint on Crops
                if self.has_sp:
                    with torch.no_grad():
                        fc0s = self.sp_extractor({'image': tc0[None]})
                        fc1s = self.sp_extractor({'image': tc1[None]})
                        mcs = self.sp_matcher({'image0': fc0s, 'image1': fc1s})
                        matches = mcs['matches'][0]
                        if len(matches) > 0:
                            ckp0s = fc0s['keypoints'][0][matches[:, 0]].cpu().numpy() + np.array([x1a, y1a])
                            ckp1s = fc1s['keypoints'][0][matches[:, 1]].cpu().numpy() + np.array([x1b, y1b])
                            matches_collection.append((ckp0s, ckp1s))

        # === STEP 7: RANSAC ===
        final_kp0 = np.concatenate([x[0] for x in matches_collection])
        final_kp1 = np.concatenate([x[1] for x in matches_collection])
        
        if len(final_kp0) < 8: return 0
        
        final_kp0 /= scale0
        final_kp1 /= scale1
        
        _, mask = cv2.findFundamentalMat(
            final_kp0, final_kp1, 
            cv2.FM_RANSAC, Config.RANSAC_THRESH, 0.9999, maxIters=10000
        )
        
        if mask is None: return 0
        inliers_count = mask.sum()
        
        if inliers_count < Config.FINAL_MIN_MATCHES: return 0
        return inliers_count

# ==================================================================================
# WORKER FUNCTION
# ==================================================================================
def gpu_worker_optimized(matcher, pair_list, img_paths, image_cache):
    results = []
    device_id = matcher.device.index
    
    for idx, (i, j) in enumerate(pair_list):
        if check_timeout(): break
        
        img0 = image_cache.get(img_paths[i])
        img1 = image_cache.get(img_paths[j])
        
        if img0 is None or img1 is None: continue
        
        try:
            inliers = matcher.run_ensemble(img0, img1)
            if inliers >= Config.FINAL_MIN_MATCHES:
                results.append((i, j, inliers))
        except Exception as e:
            logger.debug(f"Pair ({i},{j}) failed: {e}")
        
        if idx > 0 and idx % Config.CLEANUP_INTERVAL == 0:
            torch.cuda.empty_cache()

    return results

# ==================================================================================
# GLOBAL RETRIEVER
# ==================================================================================
class GlobalRetriever:
    def __init__(self):
        self.device = torch.device('cuda:0')
        weights_path = '/kaggle/input/weights-updated/dinov2_base_weights.pth'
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

# ==================================================================================
# SIMILARITY SEARCH
# ==================================================================================
def find_top_k_pairs(features, k=30):
    n = len(features)
    if HAS_FAISS and n > 100:
        faiss.normalize_L2(features)
        index = faiss.IndexFlatIP(features.shape[1])
        index.add(features)
        distances, indices = index.search(features, k + 1)
        pairs = set()
        for i, neighbors in enumerate(indices):
            for j in neighbors[1:]:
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
                if j > i: pairs.append((i, j))
        return list(set(pairs))

# ==================================================================================
# SCENE PROCESSING
# ==================================================================================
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
                    scene_poses = {}
                    for model in models:
                        for img_id, img in model.images.items():
                            if img.name not in scene_poses:
                                pose = img.cam_from_world()
                                scene_poses[img.name] = {
                                    'R': pose.rotation.matrix(), 
                                    't': pose.translation
                                }
                    all_poses[scene_name] = scene_poses
            except Exception as e:
                logger.error(f"Reconstruction failed for {scene_name}: {e}")
        return all_poses

# ==================================================================================
# MAIN
# ==================================================================================
def run_gpu_batch(gpu_id, pairs_chunk, img_paths):
    if not pairs_chunk: return []
    cache = ImageCache(max_size=Config.IMAGE_CACHE_SIZE)
    matcher = EnsembleMatcher(device_id=gpu_id)
    results = gpu_worker_optimized(matcher, pairs_chunk, img_paths, cache)
    del matcher, cache
    torch.cuda.empty_cache()
    return results

def process_dataset(dataset_name):
    print(f"\n=== Processing {dataset_name} ===")
    if check_timeout(): return []
    
    if (Config.TEST_PATH / dataset_name).exists(): 
        d_path = Config.TEST_PATH / dataset_name
    else: 
        d_path = Config.TRAIN_PATH / dataset_name
    
    # FIX: Corrected globbing to support recursive search
    img_paths = sorted(list(d_path.glob('*.png')) + list(d_path.glob('*.jpg')))
    if not img_paths:
        img_paths = sorted(list(d_path.rglob('*.png')) + list(d_path.rglob('*.jpg')))
    
    if not img_paths: return []
    
    # 1. Global Retrieval
    retriever = GlobalRetriever()
    global_feats = retriever.extract_batched(img_paths, batch_size=Config.BATCH_SIZE)
    del retriever
    torch.cuda.empty_cache()
    
    # 2. Pairs
    pairs = find_top_k_pairs(global_feats, k=Config.GLOBAL_TOPK)
    
    # 3. Parallel Matching
    G = nx.Graph()
    G.add_nodes_from(range(len(img_paths)))
    
    if pairs:
        chunk_size = (len(pairs) + NUM_GPUS - 1) // NUM_GPUS
        pair_chunks = [pairs[i:i + chunk_size] for i in range(0, len(pairs), chunk_size)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
            futures = []
            for gpu_id in range(NUM_GPUS):
                if gpu_id < len(pair_chunks):
                    futures.append(executor.submit(run_gpu_batch, gpu_id, pair_chunks[gpu_id], img_paths))
            
            for future in concurrent.futures.as_completed(futures):
                try:
                    for i, j, w in future.result():
                        G.add_edge(i, j, weight=w)
                except: pass
        gc.collect()

    # 4. Reconstruction
    scenes, outliers = SceneClusterer.process(G, img_paths)
    recon = Reconstructor(d_path)
    work_out = Config.WORK_DIR / dataset_name
    poses = recon.run(scenes, work_out)
    
    # 5. Results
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
        all_res.append({'image_id':0, 'dataset':'d', 'scene':'s', 'image':'i', 'rotation_matrix':'', 'translation_vector':''})
    else:
        for ds in datasets:
            if check_timeout(): break
            all_res.extend(process_dataset(ds))
        
    df = pd.DataFrame(all_res)
    if 'image_id' not in df.columns:
        df.reset_index(drop=True, inplace=True)
        df.insert(0, 'image_id', df.index)
    
    cols = ['image_id', 'dataset', 'scene', 'image', 'rotation_matrix', 'translation_vector']
    for c in cols: 
        if c not in df.columns: df[c] = ''
    
    df['scene'] = df['scene'].fillna('scene_unknown')
    df['image'] = df['image'].fillna('unknown')
    df.loc[df['scene'] == '', 'scene'] = 'scene_unknown'
            
    df[cols].to_csv('submission.csv', index=False)
    print("\n✓ Saved submission.csv")
    if not df.empty: print(df[['image', 'dataset', 'scene']].head())

# FIX: Correct entry point check
if __name__ == "__main__":
    main()
