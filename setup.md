# initial setup WSL 24.04 brand nbew
C:
wget https://cloud-images.ubuntu.com/wsl/releases/24.04/current/ubuntu-noble-wsl-amd64-24.04lts.rootfs.tar.gz .
wsl --import Ubuntu-Monty C:\ubuntu-noble-wsl-amd64-24.04lts.rootfs.tar.gz 
wsl -d Ubuntu-Monty

# Initial os setup
sudo apt update

# follow instructions here:
thousandbrainsproject.readme.io/docs/getting-started

# clone repo
cd ~
git clone https://github.com/thousandbrainsproject/tbp.monty.git tbp

# setup miniconda
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh
conda init --all
source ~/miniconda3/bin/activate
conda init --all


# init env
cd ~/tbp
conda env create
conda init
conda activate tbp.monty

# downloaded YCB dataset
(Needed openGL)
sudo apt install mesa-common-dev libgl1-mesa-dev libglu1-mesa-dev
sudo apt install freeglut3-dev
python -m habitat_sim.utils.datasets_download --uids ycb --data-path ~/tbp/data/habitat

# download pretrained models
mkdir -p ~/tbp/results/monty/pretrained_models/
cd ~/tbp/results/monty/pretrained_models/
curl -L https://tbp-pretrained-models-public-c9c24aef2e49b897.s3.us-east-2.amazonaws.com/tbp.monty/pretrained_ycb_v10.tgz | tar -xzf -

# run an experiment
python benchmarks/run.py -e randrot_noise_10distinctobj_surf_agent
