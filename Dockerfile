# CUDA-enabled base image — PyTorch 2.4.0 + CUDA 12.4 + Python 3.11
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python dependencies (web3, solc, etc.)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# torchvision (companion to PyTorch, needed for datasets)
RUN pip install --no-cache-dir torchvision --index-url https://download.pytorch.org/whl/cu124

# Project files
COPY contracts/ ./contracts/
COPY config/ ./config/
COPY deploy_contract_python.py .
COPY main_fisco_real.py .
COPY ablation_study.py .
COPY plot_results.py .
COPY generate_account.py .
COPY run_all.py .

# Generate deployer account
RUN python3 generate_account.py

# Output directories
RUN mkdir -p results plots data

CMD ["bash"]