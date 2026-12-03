set -eo pipefail
cd ~/cw3-lab-runs/run-IVQnzbfD/project
module load condaenv/dl2026/2026-11-03
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
{ date -Is; hostname -f; uname -a; cat /etc/os-release; lscpu; free -h; nvidia-smi; module list; command -v python; python -V; git rev-parse HEAD; sha256sum hypotheses*.md; python -c 'import utils,torch; utils.env_report(); print(torch.version.cuda, torch.backends.cudnn.version()); print(torch.cuda.get_device_name()); print((torch.ones(1,device="cuda")+1).item())'; } 2>&1 | tee ../gpu-environment.txt
python -m pip list --format=freeze >../packages.txt
test "$(git rev-parse HEAD)" = c93f4337a5d2232d5ce2e87c657cb67d96eeb0d2
mkdir -p data/FashionMNIST/raw
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do p=data/FashionMNIST/raw/$f; curl -fLsS --retry 2 https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$f.gz -o "$p.gz"; done
python - <<'PY'
import gzip,hashlib,pathlib,torchvision
root=pathlib.Path('data/FashionMNIST/raw')
for name,md5 in torchvision.datasets.FashionMNIST.resources:
 p=root/name; assert hashlib.md5(p.read_bytes()).hexdigest()==md5,name
 p.with_suffix('').write_bytes(gzip.decompress(p.read_bytes()));print(name,md5)
PY
python utils.py 2>&1 | tee ../smoke.txt
python -m pytest -q >../tests.txt 2>&1 || cat ../tests.txt
python ../execute.py quick
mv results ../historical-results
mkdir results
mv selected_lr*.json ../
python ../execute.py full
