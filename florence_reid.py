"""
Florence-2 Re-Identification Module for Cricket Player Tracking
================================================================
This module integrates Microsoft's Florence-2-large model to extract visual 
embeddings and generate region descriptions for improved player re-identification.

Key Features:
- Visual embedding extraction from Florence-2's DaViT encoder
- Dense region captioning for semantic player identification
- Cosine similarity-based matching for ID persistence
- CPU-optimized inference with caching

Usage:
    tracker = Florence2ReID()
    embeddings = tracker.extract_embeddings(frame, bboxes)
    descriptions = tracker.get_region_descriptions(frame, bboxes)
"""

import os
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from PIL import Image
import cv2

# Setup Logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(name)s] - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("Florence2ReID")


class Florence2ReID:
    """
    Florence-2 based Re-Identification module for consistent player tracking.
    
    This class provides two main functionalities:
    1. Visual embedding extraction for appearance-based matching
    2. Dense region captioning for semantic player identification
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/Florence-2-large",
        device: str = "cpu",
        cache_embeddings: bool = True,
        embedding_buffer_size: int = 30
    ):
        """
        Initialize Florence-2 ReID module.
        
        Args:
            model_name: HuggingFace model name or local path
            device: Device to run inference on ('cpu' or 'cuda')
            cache_embeddings: Whether to cache embeddings for each track ID
            embedding_buffer_size: Number of embeddings to store per ID
        """
        self.model_name = model_name
        self.device = device
        self.cache_embeddings = cache_embeddings
        self.embedding_buffer_size = embedding_buffer_size
        
        # Model components (lazy loaded)
        self.model = None
        self.processor = None
        self.model_loaded = False
        
        # Embedding cache: {track_id: [embeddings]}
        self.embedding_store: Dict[int, List[np.ndarray]] = {}
        
        # Description cache for semantic matching
        self.description_store: Dict[int, List[str]] = {}
        
        logger.info(f"Florence2ReID initialized (device={device})")
    
    def load_model(self) -> bool:
        """
        Lazy load Florence-2 model and processor.
        
        Returns:
            True if model loaded successfully
        """
        if self.model_loaded:
            return True
        
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForCausalLM
            
            logger.info(f"Loading Florence-2 model: {self.model_name}")
            logger.info("This may take a few minutes on first download...")
            
            # Determine dtype based on device
            torch_dtype = torch.float32  # Use float32 for CPU
            
            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                trust_remote_code=True
            )
            
            # Move to device
            self.model = self.model.to(self.device)
            self.model.eval()
            
            self.model_loaded = True
            logger.info(f"Florence-2 model loaded successfully on {self.device}")
            return True
            
        except ImportError as e:
            logger.error(f"Missing dependencies: {e}")
            logger.error("Install with: pip install transformers torch einops timm")
            return False
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def _cv2_to_pil(self, cv2_image: np.ndarray) -> Image.Image:
        """Convert OpenCV BGR image to PIL RGB image."""
        rgb_image = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_image)
    
    def _crop_region(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: int = 5
    ) -> np.ndarray:
        """
        Crop a region from the image with optional padding.
        
        Args:
            image: Full frame (BGR)
            bbox: (x1, y1, x2, y2) bounding box
            padding: Pixels to add around the bbox
            
        Returns:
            Cropped region as numpy array
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # Apply padding with bounds checking
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        return image[y1:y2, x1:x2].copy()
    
    def extract_visual_embedding(
        self,
        image: np.ndarray,
        use_encoder_output: bool = True
    ) -> Optional[np.ndarray]:
        """
        Extract visual embedding from an image crop using Florence-2.
        
        This method uses Florence-2's generate method with output_hidden_states
        to extract visual feature representations suitable for re-identification.
        
        Args:
            image: Image crop (BGR format)
            use_encoder_output: If True, use encoder hidden states
            
        Returns:
            Normalized embedding vector or None if extraction fails
        """
        if not self.load_model():
            return None
        
        try:
            import torch
            
            # Convert to PIL
            pil_image = self._cv2_to_pil(image)
            
            # Use CAPTION prompt - this will process the image through the encoder
            prompt = "<CAPTION>"
            
            # Process inputs
            inputs = self.processor(
                text=prompt,
                images=pil_image,
                return_tensors="pt"
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Use generate with output_hidden_states to get encoder representations
                # This is the proper way to get hidden states from Florence-2
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=10,  # Minimal generation, we just need the encoder states
                    num_beams=1,
                    do_sample=False,
                    output_hidden_states=True,
                    return_dict_in_generate=True
                )
                
                # Extract embeddings from the encoder hidden states
                embedding = None
                
                # Try to get encoder hidden states
                if hasattr(outputs, 'encoder_hidden_states') and outputs.encoder_hidden_states is not None:
                    encoder_states = outputs.encoder_hidden_states
                    if len(encoder_states) > 0:
                        # Get last layer, mean pool across sequence
                        last_hidden = encoder_states[-1]  # [batch, seq, hidden]
                        embedding = last_hidden.mean(dim=1)  # [batch, hidden]
                
                # Fallback: try decoder hidden states
                if embedding is None and hasattr(outputs, 'decoder_hidden_states') and outputs.decoder_hidden_states is not None:
                    decoder_states = outputs.decoder_hidden_states
                    if len(decoder_states) > 0 and len(decoder_states[0]) > 0:
                        # decoder_hidden_states is a tuple of tuples for each generation step
                        # Take the hidden state from the first step, last layer
                        last_hidden = decoder_states[0][-1]  # First step, last layer
                        embedding = last_hidden.mean(dim=1)
                
                # Final fallback: use the image embeddings directly from the vision encoder
                if embedding is None:
                    # Access the vision encoder directly
                    if hasattr(self.model, 'vision_tower') or hasattr(self.model, 'image_encoder'):
                        vision_encoder = getattr(self.model, 'vision_tower', None) or getattr(self.model, 'image_encoder', None)
                        if vision_encoder is not None:
                            vision_outputs = vision_encoder(inputs["pixel_values"])
                            if hasattr(vision_outputs, 'last_hidden_state'):
                                embedding = vision_outputs.last_hidden_state.mean(dim=1)
                            elif isinstance(vision_outputs, torch.Tensor):
                                embedding = vision_outputs.mean(dim=1) if vision_outputs.dim() > 2 else vision_outputs
                
                if embedding is None:
                    return None
                
                # Convert to numpy and normalize
                embedding = embedding.cpu().numpy().flatten()
                embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
                
                return embedding
                
        except Exception as e:
            logger.warning(f"Embedding extraction failed: {e}")
            return None
    
    def get_region_description(
        self,
        image: np.ndarray,
        task: str = "<DENSE_REGION_CAPTION>"
    ) -> Optional[str]:
        """
        Get a textual description of the image region using Florence-2.
        
        Args:
            image: Image crop (BGR format)
            task: Florence-2 task prompt
            
        Returns:
            Description string or None if extraction fails
        """
        if not self.load_model():
            return None
        
        try:
            import torch
            
            # Convert to PIL
            pil_image = self._cv2_to_pil(image)
            
            # Process inputs
            inputs = self.processor(
                text=task,
                images=pil_image,
                return_tensors="pt"
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=256,
                    num_beams=3,
                    do_sample=False
                )
                
                generated_text = self.processor.batch_decode(
                    generated_ids,
                    skip_special_tokens=False
                )[0]
                
                parsed = self.processor.post_process_generation(
                    generated_text,
                    task=task,
                    image_size=(pil_image.width, pil_image.height)
                )
                
                return str(parsed)
                
        except Exception as e:
            logger.warning(f"Region description failed: {e}")
            return None
    
    def extract_embeddings_batch(
        self,
        frame: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        track_ids: Optional[List[int]] = None
    ) -> Dict[int, np.ndarray]:
        """
        Extract embeddings for multiple bounding boxes in a frame.
        
        Args:
            frame: Full video frame (BGR)
            bboxes: List of (x1, y1, x2, y2) bounding boxes
            track_ids: Optional list of track IDs for caching
            
        Returns:
            Dictionary mapping index/track_id to embedding
        """
        import time
        embeddings = {}
        total_players = len(bboxes)
        
        if total_players > 0:
            logger.info(f"  [EMBED] Extracting embeddings for {total_players} players...")
        
        for i, bbox in enumerate(bboxes):
            crop = self._crop_region(frame, bbox)
            
            if crop.size == 0:
                continue
            
            player_id = track_ids[i] if track_ids else i
            crop_start = time.time()
            
            logger.info(f"    [{i+1}/{total_players}] Processing player ID {player_id}...")
            
            embedding = self.extract_visual_embedding(crop)
            crop_time = time.time() - crop_start
            
            if embedding is not None:
                key = track_ids[i] if track_ids else i
                embeddings[key] = embedding
                logger.info(f"    [{i+1}/{total_players}] [OK] Player {player_id} done ({crop_time:.1f}s) - embedding shape: {embedding.shape}")
                
                # Update embedding store
                if self.cache_embeddings and track_ids:
                    tid = track_ids[i]
                    if tid not in self.embedding_store:
                        self.embedding_store[tid] = []
                    
                    self.embedding_store[tid].append(embedding)
                    
                    # Keep only recent embeddings
                    if len(self.embedding_store[tid]) > self.embedding_buffer_size:
                        self.embedding_store[tid].pop(0)
            else:
                logger.info(f"    [{i+1}/{total_players}] [WARN] Player {player_id} - no embedding extracted ({crop_time:.1f}s)")
        
        if total_players > 0:
            logger.info(f"  [EMBED] Done: {len(embeddings)}/{total_players} embeddings extracted")
        
        return embeddings
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        # Embeddings should already be normalized
        similarity = np.dot(embedding1, embedding2)
        return float(np.clip(similarity, 0, 1))
    
    def find_best_match(
        self,
        query_embedding: np.ndarray,
        candidate_ids: Optional[List[int]] = None,
        threshold: float = 0.7
    ) -> Tuple[Optional[int], float]:
        """
        Find the best matching track ID for a query embedding.
        
        Args:
            query_embedding: Embedding to match
            candidate_ids: Optional list of IDs to consider
            threshold: Minimum similarity threshold
            
        Returns:
            Tuple of (best_match_id, similarity_score) or (None, 0)
        """
        if not self.embedding_store:
            return None, 0.0
        
        best_match = None
        best_score = 0.0
        
        ids_to_check = candidate_ids if candidate_ids else list(self.embedding_store.keys())
        
        for tid in ids_to_check:
            if tid not in self.embedding_store:
                continue
            
            # Compare against average of stored embeddings
            stored = np.array(self.embedding_store[tid])
            avg_embedding = stored.mean(axis=0)
            avg_embedding = avg_embedding / (np.linalg.norm(avg_embedding) + 1e-8)
            
            score = self.compute_similarity(query_embedding, avg_embedding)
            
            if score > best_score and score >= threshold:
                best_score = score
                best_match = tid
        
        return best_match, best_score
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get statistics about stored embeddings."""
        stats = {
            "num_tracked_ids": len(self.embedding_store),
            "embeddings_per_id": {
                tid: len(embs) for tid, embs in self.embedding_store.items()
            },
            "total_embeddings": sum(len(e) for e in self.embedding_store.values())
        }
        return stats
    
    def clear_cache(self, track_id: Optional[int] = None):
        """
        Clear embedding cache.
        
        Args:
            track_id: If provided, clear only this ID. Otherwise clear all.
        """
        if track_id is not None:
            self.embedding_store.pop(track_id, None)
            self.description_store.pop(track_id, None)
        else:
            self.embedding_store.clear()
            self.description_store.clear()


class Florence2TrackerIntegration:
    """
    Integration layer for using Florence-2 ReID with the existing tracking pipeline.
    
    This class wraps the Florence2ReID module and provides methods specifically
    designed to work with the cricket_tracker.py workflow.
    """
    
    def __init__(
        self,
        reid_module: Optional[Florence2ReID] = None,
        process_every_n_frames: int = 5,
        reid_threshold: float = 0.75,
        validate_with_description: bool = False
    ):
        """
        Initialize tracker integration.
        
        Args:
            reid_module: Florence2ReID instance (creates new if None)
            process_every_n_frames: Extract embeddings every N frames for efficiency
            reid_threshold: Similarity threshold for ID matching
            validate_with_description: Use text descriptions for validation
        """
        self.reid = reid_module or Florence2ReID()
        self.process_every_n_frames = process_every_n_frames
        self.reid_threshold = reid_threshold
        self.validate_with_description = validate_with_description
        
        self.frame_count = 0
        
        # Track ID reassignment history
        self.id_mapping: Dict[int, int] = {}  # new_id -> original_id
        
        logger.info(f"Florence2TrackerIntegration initialized")
        logger.info(f"  - Process every {process_every_n_frames} frames")
        logger.info(f"  - ReID threshold: {reid_threshold}")
    
    def process_frame(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        force_process: bool = False
    ) -> List[Dict]:
        """
        Process a frame with Florence-2 ReID validation.
        
        Args:
            frame: Video frame (BGR)
            detections: List of detection dicts with keys:
                - 'track_id': int
                - 'x1', 'y1', 'x2', 'y2': bbox coordinates
                - 'confidence': float
            force_process: If True, process even if not at interval
            
        Returns:
            Updated detections with potentially corrected track IDs
        """
        self.frame_count += 1
        
        # Check if we should process this frame
        should_process = force_process or (self.frame_count % self.process_every_n_frames == 0)
        
        if not should_process or not detections:
            # Apply existing ID mappings
            return self._apply_id_mapping(detections)
        
        # Extract bboxes and track IDs
        bboxes = [(d['x1'], d['y1'], d['x2'], d['y2']) for d in detections]
        track_ids = [d['track_id'] for d in detections]
        
        # Extract embeddings
        embeddings = self.reid.extract_embeddings_batch(frame, bboxes, track_ids)
        
        # Validate track IDs
        updated_detections = []
        for det in detections:
            tid = det['track_id']
            det_copy = det.copy()
            
            if tid in embeddings:
                # Check if this might be a re-identified object
                best_match, score = self.reid.find_best_match(
                    embeddings[tid],
                    threshold=self.reid_threshold
                )
                
                if best_match is not None and best_match != tid:
                    # Potential ID switch detected
                    logger.debug(
                        f"Frame {self.frame_count}: ID {tid} matches "
                        f"stored ID {best_match} (score={score:.3f})"
                    )
                    # Store mapping for future frames
                    self.id_mapping[tid] = best_match
                    det_copy['original_track_id'] = tid
                    det_copy['track_id'] = best_match
                    det_copy['reid_score'] = score
                    
            updated_detections.append(det_copy)
        
        return updated_detections
    
    def _apply_id_mapping(self, detections: List[Dict]) -> List[Dict]:
        """Apply stored ID mappings to detections."""
        updated = []
        for det in detections:
            det_copy = det.copy()
            tid = det['track_id']
            if tid in self.id_mapping:
                det_copy['original_track_id'] = tid
                det_copy['track_id'] = self.id_mapping[tid]
            updated.append(det_copy)
        return updated
    
    def get_stats(self) -> Dict[str, Any]:
        """Get integration statistics."""
        return {
            "frames_processed": self.frame_count,
            "id_mappings": len(self.id_mapping),
            "reid_stats": self.reid.get_embedding_stats()
        }


# ============================================================================
# STANDALONE USAGE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    import time
    
    print("=" * 60)
    print("Florence-2 ReID Module Test")
    print("=" * 60)
    
    # Check dependencies
    print("\nChecking dependencies...")
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("  ERROR: PyTorch not installed!")
        print("  Install with: pip install torch")
        exit(1)
    
    try:
        import transformers
        print(f"  Transformers: {transformers.__version__}")
    except ImportError:
        print("  ERROR: Transformers not installed!")
        print("  Install with: pip install transformers")
        exit(1)
    
    try:
        import einops
        print(f"  Einops: installed")
    except ImportError:
        print("  WARNING: Einops not installed (may be required)")
        print("  Install with: pip install einops")
    
    try:
        import timm
        print(f"  Timm: {timm.__version__}")
    except ImportError:
        print("  WARNING: Timm not installed (required for Florence-2)")
        print("  Install with: pip install timm")
        exit(1)
    
    print("\n" + "=" * 60)
    print("Testing Florence-2 ReID Module")
    print("=" * 60)
    
    # Initialize
    reid = Florence2ReID(device="cpu")
    
    # Test with a sample image if available
    test_image_path = "Top View.png"
    if os.path.exists(test_image_path):
        print(f"\nLoading test image: {test_image_path}")
        test_image = cv2.imread(test_image_path)
        
        if test_image is not None:
            # Test embedding extraction
            print("\nExtracting visual embedding...")
            start_time = time.time()
            embedding = reid.extract_visual_embedding(test_image)
            elapsed = time.time() - start_time
            
            if embedding is not None:
                print(f"  Embedding shape: {embedding.shape}")
                print(f"  Embedding norm: {np.linalg.norm(embedding):.4f}")
                print(f"  Time: {elapsed:.2f}s")
            else:
                print("  Failed to extract embedding")
            
            # Test region description
            print("\nGetting region description...")
            start_time = time.time()
            description = reid.get_region_description(test_image, "<CAPTION>")
            elapsed = time.time() - start_time
            
            if description:
                print(f"  Description: {description[:200]}...")
                print(f"  Time: {elapsed:.2f}s")
            else:
                print("  Failed to get description")
    else:
        print(f"\nNote: Test image '{test_image_path}' not found")
        print("Run with a test image for full verification")
    
    print("\n" + "=" * 60)
    print("Module initialization successful!")
    print("=" * 60)
