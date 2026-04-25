# --- BLOCK 1: Installation & Setup ---
!pip install -U -q transformers torch matplotlib pillow
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import io
from PIL import Image
from google.colab import files
from transformers import AutoImageProcessor, AutoModelForImageClassification

# We use a fine-tuned model for "Real vs. AI" detection
# Suggested: "dima806/ai_vs_real_image_detection" (Trained on CIFAKE)
model_name = "dima806/ai_vs_real_image_detection"

print("Loading model and processor...")
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForImageClassification.from_pretrained(
    model_name, 
    output_attentions=True,       # Required for the 'Why' explanation
    attn_implementation="eager"   # Fixes the 'NoneType' error by forcing visible attention math
)
model.eval()
print("Ready!")

# --- BLOCK 2: Upload and Identify ---
print("\nPlease upload an image to test (Real or AI):")
uploaded = files.upload()

for filename in uploaded.keys():
    # 1. Load and Preprocess
    image = Image.open(io.BytesIO(uploaded[filename])).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    
    # 2. Run Inference
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # 3. Get Identification (The 'What')
    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)
    top_prob, top_idx = torch.max(probs, dim=-1)
    
    label = model.config.id2label[top_idx.item()]
    confidence = top_prob.item() * 100
    
    print(f"\n--- RESULT FOR {filename} ---")
    print(f"Identification: {label}")
    print(f"Confidence: {confidence:.2f}%")
    
    # 4. Generate Explanation (The 'Why')
    # Extract attention from the last layer
    attentions = outputs.attentions[-1] 
    nh = attentions.shape[1] # Number of heads
    attentions = attentions[0, :, 0, 1:].reshape(nh, -1)
    grid_size = int(np.sqrt(attentions.shape[-1]))
    combined_attention = attentions.mean(dim=0).reshape(grid_size, grid_size).detach().numpy()

    # 5. Visualization
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    
    ax[0].imshow(image)
    ax[0].set_title(f"Original Image: {filename}")
    ax[0].axis('off')
    
    # Overlay the 'Why' Heatmap
    ax[1].imshow(image)
    heatmap = ax[1].imshow(combined_attention, cmap='jet', alpha=0.5, 
                          extent=(0, image.size[0], image.size[1], 0), 
                          interpolation='bilinear')
    ax[1].set_title(f"Explanation (Attention Map)\nDetected: {label} ({confidence:.1f}%)")
    ax[1].axis('off')
    
    plt.colorbar(heatmap, ax=ax[1], fraction=0.046, pad=0.04)
    plt.show()
