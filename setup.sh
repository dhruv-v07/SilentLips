#!/usr/bin/env bash
# Installs the lipflow engine, the Auto-AVSR LRS3 VSR checkpoint, the MediaPipe face
# landmarker and a Python 3.12 venv into ./runtime. Pins and checksums come from
# efekurucay/opensilence scripts/visual-runtime.sh and scripts/build-macos.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
runtime="$PWD/runtime"
engine="$runtime/engine"
models="$engine/models"

lipflow_commit=6104256b884c6237770ead151295b2fceea12786
lipflow_sha256=c180f1e1eceb15f3b28e4399af9987a4681c3ef229b11ff71bb92e884822e712
wheels=('numpy==1.26.4' 'mediapipe==0.10.21' 'opencv-contrib-python==4.10.0.84' 'torch==2.15.0' 'six==1.17.0')
hf_revision=b3d8e4f97e3ea2edc82fc447cfd499c051895ca5
hf="https://huggingface.co/spaces/mpc001/auto_avsr/resolve/$hf_revision/benchmarks/LRS3/models/LRS3_V_WER19.1"

command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }

verified() { [[ -f "$1" ]] && [[ "$(shasum -a 256 < "$1" | cut -d' ' -f1)" == "$2" ]]; }

fetch() {  # url target sha256
  verified "$2" "$3" && return
  echo "Downloading $(basename "$2")…"
  curl --fail --location --show-error --proto '=https' --proto-redir '=https' \
       --retry 3 --connect-timeout 15 --continue-at - "$1" --output "$2.part" \
    || curl --fail --location --show-error --proto '=https' --proto-redir '=https' \
            --retry 3 --connect-timeout 15 "$1" --output "$2.part"
  verified "$2.part" "$3" || { rm -f "$2.part"; echo "Checksum mismatch: $2" >&2; exit 1; }
  mv -f "$2.part" "$2"
}

mkdir -p "$models/vsr"

if [[ ! -f "$engine/lipflow/vsr.py" ]]; then
  fetch "https://codeload.github.com/amywork777/lipflow/tar.gz/$lipflow_commit" "$runtime/lipflow.tar.gz" "$lipflow_sha256"
  tar -xzf "$runtime/lipflow.tar.gz" -C "$runtime"
  cp -R "$runtime/lipflow-$lipflow_commit/"{lipflow,espnet,LICENSE,NOTICE} "$engine/"
  rm -rf "$runtime/lipflow-$lipflow_commit" "$runtime/lipflow.tar.gz"
fi

fetch "$hf/model.json" "$models/vsr/model.json" e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f
fetch "$hf/model.pth" "$models/vsr/model.pth" e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3
fetch "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
  "$models/face_landmarker.task" 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff

[[ -x "$runtime/.venv/bin/python" ]] || uv venv --python 3.12 "$runtime/.venv"
uv pip install --only-binary ':all:' --python "$runtime/.venv/bin/python" "${wheels[@]}"

PYTHONPATH="$engine" "$runtime/.venv/bin/python" -B -c 'from lipflow.face import FaceTracker; from lipflow.vsr import LipReader'
echo "Ready. Run: runtime/.venv/bin/python silentlips.py VIDEO"
