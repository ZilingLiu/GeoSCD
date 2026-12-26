# GeoSCD ("Leveraging Geometric Priors for Unaligned Scene Change Detection",
# ICRA 2026) - inference and evaluation image.
#
# The weights and the authors' processed datasets are NOT in the image: mount
# them. docker/fetch_data.sh downloads both (7.6 GB of weights, 3.4 GB of data).
#
#   docker build -t geoscd .
#   bash docker/fetch_data.sh <data> <weights>
#   docker run --rm --gpus all --user "$(id -u):$(id -g)" \
#     -v <data>:/data:ro -v <weights>:/weights:ro -v <results>:/results geoscd
#
# The default command runs a fixed random subset of PASLCD (seed 0) and compares
# it with Table II of the paper. For the full tables, see docker/run_table.py
# and docker/evaluate.py (commands in docker/REPLICATION_LOG.md).
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

# The README's command works with a recent pip. The older pip of this base image
# (23.0.1) rejects the typing_extensions wheel of the PyTorch index and cannot
# build the source package from there, so PyPI is given as the main index.
RUN pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 numpy==1.26.4 \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu118

# requirements.txt, with the unpinned entries fixed to versions that work with
# torch 2.6 and NumPy 1.26.
RUN pip install einops==0.8.1 matplotlib==3.8.4 \
    opencv-python==4.11.0.86 pycocotools==2.0.8 scikit-image==0.25.2 \
    tqdm==4.67.1 huggingface_hub==0.30.2 pycolmap==3.10.0 \
    hydra-core==1.3.2 torchmetrics==1.7.1

RUN pip install "git+https://github.com/jytime/LightGlue.git@2f23ca2ea9638cecad7f7220795210fc6b8353c3#egg=lightglue" \
    "git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf"

WORKDIR /opt/geoscd
COPY src src
COPY docker docker
# The code reads its weights from src/pretrained (relative to src). The SAM
# file name is the one utils.py asks for, not the one in the README.
RUN mkdir -p src/pretrained \
    && ln -sf /weights/model.pt src/pretrained/model.pt \
    && ln -sf /weights/sam_vit_h.pth src/pretrained/sam_vit_h_4b8939.pth \
    && useradd --create-home demo && mkdir -p /results && chown demo /results

ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER demo
CMD ["python", "docker/demo.py"]
