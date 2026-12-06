# sourced by every job: environment, caches on scratch-shared (seen by all nodes)
export HF_HOME=/scratch-shared/$USER/hf UV_CACHE_DIR=/scratch-shared/$USER/uvcache
export UV_PYTHON_INSTALL_DIR=$HOME/.local/share/uv/python PATH=$HOME/.local/bin:$PATH
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $HOME/nlp3
export NLTK_DATA=/scratch-shared/$USER/nltk_data
