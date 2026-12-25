#!/usr/bin/env python3
"""Makes a translation model of Hugging Face ready for the apps: ONNX, int8, optimised for their ONNX Runtime.

    convert.py <model on Hugging Face> --id opus-mt-ko-en --from ko --to en --name OPUS-MT --licence Apache-2.0
               [--input-prefix "en: "] [--output-prefix "vi:"]

Works for Marian (OPUS-MT) and T5 models with a SentencePiece tokenizer. Needs Python 3.12 with requirements.txt and, for the last step,
build/model-check (release.sh gets it). Writes build/<id>/ and models/<id>.json, and says how to go on.
"""
import argparse
import collections
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "thanhngochoang/image-generator-model"
# The ONNX Runtime of the apps, which model-check brings along.
RUNTIME = "1.28.2"
TOKENIZER = {"marian": ["source.spm", "target.spm", "vocab.json"], "t5": ["spiece.model"]}


def download(name):
    from huggingface_hub import HfApi, snapshot_download
    revision = HfApi().model_info(name).sha
    files = ["*.json", "*.spm", "*.model", "*.safetensors", "pytorch_model.bin"]
    return Path(snapshot_download(name, revision=revision, allow_patterns=files)), revision


class OldWeights(pickle.Unpickler):
    """Reads files from before PyTorch 1.6. They are pickles, which can hold code: only what tensors need is let in."""

    KINDS = {f"{name}Storage": kind for name, kind in
             {"Float": "f4", "Half": "f2", "Double": "f8", "Long": "i8", "Int": "i4"}.items()}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: (storage, offset, size, stride)
        if module == "torch" and name in self.KINDS:
            return self.KINDS[name]
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in weights")

    def persistent_load(self, saved):
        _, kind, key, _, count, view = saved
        if view is not None:
            raise pickle.UnpicklingError("views are not supported")
        return key, kind, count

    @classmethod
    def load_file(cls, path):
        import numpy
        import torch
        with open(path, "rb") as f:
            if cls(f).load() != 0x1950A86A20F9469CFC6C:
                raise pickle.UnpicklingError("not a PyTorch file")
            cls(f).load(), cls(f).load()  # Version and system.
            tensors = cls(f).load()
            order = cls(f).load()
            kinds = {storage[0]: storage[1] for storage, *_ in tensors.values()}
            data = {}
            for key in order:
                count = int.from_bytes(f.read(8), "little")
                data[key] = torch.from_numpy(numpy.frombuffer(f.read(count * int(kinds[key][1])), "<" + kinds[key]).copy())
        return {name: data[storage[0]].as_strided(size, stride, offset)
                for name, (storage, offset, size, stride) in tensors.items()}


def as_safetensors(source, to):
    """A copy with weights that are only numbers."""
    for f in source.iterdir():
        if f.suffix in (".json", ".spm", ".model", ".safetensors"):
            shutil.copy(f, to / f.name)
    if not any(to.glob("*.safetensors")):
        import torch
        from safetensors.torch import save_file
        weights = source / "pytorch_model.bin"
        if zipfile.is_zipfile(weights):
            state = torch.load(weights, map_location="cpu", weights_only=True)
        else:
            state = OldWeights.load_file(weights)
        save_file({k: v.clone().contiguous() for k, v in state.items()}, to / "model.safetensors", metadata={"format": "pt"})


def to_onnx(source, work, out):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.onnx import merge_decoders
    program = Path(sys.executable).parent / "optimum-cli"
    subprocess.run([program, "export", "onnx", "--model", source, "--task", "text2text-generation-with-past",
                    "--no-post-process", work], check=True)
    small = dict(weight_type=QuantType.QInt8, per_channel=True, extra_options={"EnableSubgraph": True})
    quantize_dynamic(work / "encoder_model.onnx", out / "encoder_model.onnx", **small)
    quantize_dynamic(work / "decoder_model.onnx", work / "first.onnx", **small)
    quantize_dynamic(work / "decoder_with_past_model.onnx", work / "next.onnx", **small)
    merge_decoders(decoder=work / "first.onnx", decoder_with_past=work / "next.onnx",
                   save_path=out / "decoder_model_merged.onnx", strict=False)


def meta(id, family, source, decoder):
    import onnx
    config = json.loads((source / "config.json").read_text())
    past = [i.name for i in onnx.load(decoder, load_external_data=False).graph.input if i.name.startswith("past_key_values.")]
    common = {"model": id, "eos": config["eos_token_id"], "pad": config["pad_token_id"],
              "decoderStart": config["decoder_start_token_id"], "forcedBos": None, "srcLangToken": None,
              "lengthPenalty": 1.0, "earlyStopping": True, "pastInputNames": past}
    if family == "t5":
        return {**common, "unk": 2, "badWords": [], "forcedEosAtMax": False, "numLayers": config["num_decoder_layers"],
                "numHeads": config["num_heads"], "headDim": config["d_kv"]}
    heads = config["decoder_attention_heads"]
    return {**common, "unk": json.loads((source / "vocab.json").read_text())["<unk>"], "badWords": [[config["pad_token_id"]]],
            "forcedEosAtMax": True, "numLayers": config["decoder_layers"], "numHeads": heads, "headDim": config["d_model"] // heads}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("model")
    for name in ("id", "to", "name", "licence"):
        a.add_argument(f"--{name}", required=True)
    a.add_argument("--from", dest="languages", required=True, nargs="+")
    a.add_argument("--input-prefix", default="")
    a.add_argument("--output-prefix", default="")
    a = a.parse_args()
    program = HERE / "build" / "model-check"
    if not program.exists():
        sys.exit("build/model-check is missing: release.sh gets it")
    out = HERE / "build" / a.id
    out.mkdir(parents=True, exist_ok=True)

    downloaded, revision = download(a.model)
    family = json.loads((downloaded / "config.json").read_text())["model_type"]
    if family not in TOKENIZER:
        sys.exit(f"the apps cannot run models of the kind {family}")
    with tempfile.TemporaryDirectory() as tmp:
        source, work, raw = (Path(tmp) / d for d in ("source", "work", "raw"))
        for d in (source, work, raw):
            d.mkdir()
        as_safetensors(downloaded, source)
        to_onnx(source, work, raw)
        for f in raw.iterdir():
            subprocess.run([program, "optimise", f, out / f.name, HERE / "build" / "models"], check=True)
        text = json.dumps(meta(a.id, family, source, out / "decoder_model_merged.onnx"), indent=2)
        (out / "meta.json").write_text(text)
        for f in TOKENIZER[family]:
            shutil.copy(source / f, out / f)

    tag = f"translation-{a.id}"
    files = []
    for name in ["meta.json", "encoder_model.onnx", "decoder_model_merged.onnx", *TOKENIZER[family]]:
        content = (out / name).read_bytes()
        files.append({"name": name, "url": f"https://github.com/{REPO}/releases/download/{tag}/{name}",
                      "sha256": hashlib.sha256(content).hexdigest(), "size": len(content)})
    model = {"id": a.id, "name": a.name, "family": family, "from": a.languages, "to": a.to, "runtime": RUNTIME,
             "licence": a.licence, "source": f"https://huggingface.co/{a.model}/tree/{revision}",
             **({"input_prefix": a.input_prefix} if a.input_prefix else {}),
             **({"output_prefix": a.output_prefix} if a.output_prefix else {}), "files": files}
    (HERE / "models" / f"{a.id}.json").write_text(json.dumps(model, ensure_ascii=False, indent=1) + "\n")
    print(f"""
{out}: {sum(f["size"] for f in files) // 1_000_000} MB. Next:
1. gh release create {tag} --repo {REPO} --latest=false --title "{a.id}" --notes "From {model["source"]}, {a.licence}." {out}/*
2. Add "{a.id}" and any new language to list.json, raise the version, and write tests/<code>.json.
3. release.sh""")


if __name__ == "__main__":
    main()
