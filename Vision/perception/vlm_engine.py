import torch
from transformers import AutoProcessor
try:
    from transformers import Qwen2_5_VLForConditionalGeneration
    ModelClass = Qwen2_5_VLForConditionalGeneration
except ImportError:
    # Fallback to AutoModelForCausalLM for older versions
    from transformers import AutoModelForCausalLM
    ModelClass = AutoModelForCausalLM

import cv2
from PIL import Image

class VLMEngine:
    def __init__(self, config=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
        print(f"[VISION] Loading VLM: {self.model_id} on {self.device}")
        
        from transformers import BitsAndBytesConfig
        
        # Use 4-bit quantization for extremely fast VLM inference and low VRAM usage
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = ModelClass.from_pretrained(
            self.model_id,
            quantization_config=quantization_config,
            device_map="auto"
        )
        self.model.eval()

    def analyze_image(self, frame, prompt, bbox=None):
        """
        Analyzes the frame. 
        If bbox is provided, crops the frame to focus on the object.
        """
        if frame is None:
            return "No image available."
            
        try:
            # Crop if requested
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                pad = 20
                h, w = frame.shape[:2]
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)
                img_to_process = frame[y1:y2, x1:x2]
            else:
                img_to_process = frame
                
            rgb = cv2.cvtColor(img_to_process, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            
            # Format inputs for Qwen2.5-VL
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            image_inputs, video_inputs = process_vision_info(messages) if 'process_vision_info' in globals() else (pil_img, None)
            
            # Use processor directly (it handles images natively for Qwen)
            inputs = self.processor(
                text=[text],
                images=[pil_img],
                padding=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate (Greedy decoding + strict length limits for speed)
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=24,
                    do_sample=False
                )
            
            # Trim the prompt tokens
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            answer = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            
            return answer.strip()
            
        except Exception as e:
            print(f"[VLM ERROR] {e}")
            return "Sorry, I couldn't analyze the image right now."
