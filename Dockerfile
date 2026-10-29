# PyTorch 2.3 + CUDA 12.1 base image (NVIDIA-official)
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

# Basic system dependencies
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Copy and install Python requirements first (better Docker layer caching)
COPY guidance/requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy all guidance code into the workspace root
COPY guidance/ /workspace/
RUN chmod +x /workspace/run_all.sh /workspace/run_hybrid.sh /workspace/run_baselines.sh

# Default run command: executes baseline sweep across all 4 rewards
CMD ["bash", "run_baselines.sh"]
