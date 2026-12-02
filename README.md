# recog-face-402
## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Intel (x86_64) Mac users:** PyTorch's last Intel Mac release (torch 2.2.2) only supports Python 3.8–3.12. If your default `python3` is 3.13 or newer, `pip install` will fail with "no version that satisfies the requirement torch". Create the venv with an older Python instead:

```bash
python3.12 -m venv .venv
```

Apple Silicon Macs, Linux, and Windows can use Python 3.10–3.14.
