"""Export strict-loaded checkpoints with upstream streaming wrappers and CPU QA."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

from model_adapter import HERE, RECIPE, CHECKPOINT, TOKEN_FILE, load_model
from training_data import local_path


def main(checkpoint,output,reference=None):
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(2)
    torch.manual_seed(20261209)
    session_options=ort.SessionOptions()
    session_options.intra_op_num_threads=2
    session_options.inter_op_num_threads=1
    output.mkdir(parents=True,exist_ok=True)
    model,trainer,params,symbols = load_model("cpu",checkpoint)
    model.eval()
    spec = importlib.util.spec_from_file_location("kws_streaming_export",RECIPE/"export-onnx-streaming.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    exporter.convert_scaled_to_non_scaled(model,inplace=True)
    encoder = exporter.OnnxEncoder(model.encoder,model.encoder_embed,model.joiner.encoder_proj)
    decoder = exporter.OnnxDecoder(model.decoder,model.joiner.decoder_proj)
    joiner = exporter.OnnxJoiner(model.joiner.output_linear)
    # Export restores the wrapper's original train/eval flag recursively.
    # New wrappers default to training=True, which would reactivate dropout
    # for the post-export PyTorch comparison unless explicitly set to eval.
    encoder.eval()
    decoder.eval()
    joiner.eval()
    enc_path = output/"encoder-trained-chunk-8-left-64.onnx"
    dec_path = output/"decoder-trained-chunk-8-left-64.onnx"
    join_path = output/"joiner-trained-chunk-8-left-64.onnx"
    with torch.no_grad():
        exporter.export_encoder_model_onnx(encoder,str(enc_path),opset_version=13,feature_dim=80)
        exporter.export_decoder_model_onnx(decoder,str(dec_path),opset_version=13)
        exporter.export_joiner_model_onnx(joiner,str(join_path),opset_version=13)
        states = encoder.get_init_states()
        x = torch.randn(1,29,80)
        encoded,new_states = encoder(x,[s.clone() for s in states])
        enc_session = ort.InferenceSession(str(enc_path),sess_options=session_options,providers=["CPUExecutionProvider"])
        enc_outputs = enc_session.run(None,{i.name:t.numpy() for i,t in zip(enc_session.get_inputs(),[x]+states)})
        checks = {}
        errors = []
        for output_info,actual,expected in zip(enc_session.get_outputs(),enc_outputs,[encoded]+new_states):
            expected = expected.numpy()
            if not np.allclose(actual,expected,atol=2e-4,rtol=1e-3):
                raise RuntimeError(f"Exported encoder differs at {output_info.name}: max abs {np.max(np.abs(actual-expected))}")
            errors.append(float(np.max(np.abs(actual-expected))))
        checks["encoder_max_absolute_error"] = max(errors)
        y = torch.zeros(1,2,dtype=torch.int64)
        dec_session = ort.InferenceSession(str(dec_path),sess_options=session_options,providers=["CPUExecutionProvider"])
        actual = dec_session.run(None,{"y":y.numpy()})[0]
        expected = decoder(y).numpy()
        if not np.allclose(actual,expected,atol=2e-4,rtol=1e-3):
            raise RuntimeError("Decoder export mismatch")
        checks["decoder_max_absolute_error"] = float(np.max(np.abs(actual-expected)))
        a,b = torch.randn(1,320),torch.randn(1,320)
        join_session = ort.InferenceSession(str(join_path),sess_options=session_options,providers=["CPUExecutionProvider"])
        actual = join_session.run(None,{"encoder_out":a.numpy(),"decoder_out":b.numpy()})[0]
        expected = joiner(a,b).numpy()
        if not np.allclose(actual,expected,atol=2e-4,rtol=1e-3):
            raise RuntimeError("Joiner export mismatch")
        checks["joiner_max_absolute_error"] = float(np.max(np.abs(actual-expected)))
        if reference:
            reference_errors={}
            for role,inputs,expected_outputs in [("encoder",[x]+states,[encoded]+new_states),("decoder",[y],[decoder(y)]),("joiner",[a,b],[joiner(a,b)])]:
                original=next(p for p in sorted(reference.glob(f"{role}-*-chunk-8-left-64.onnx")) if ".int8." not in p.name)
                session=ort.InferenceSession(str(original),sess_options=session_options,providers=["CPUExecutionProvider"])
                values=session.run(None,{info.name:t.numpy() for info,t in zip(session.get_inputs(),inputs)})
                if len(values)!=len(expected_outputs) or not all(np.allclose(v,e.numpy(),atol=2e-4,rtol=1e-3) for v,e in zip(values,expected_outputs)):
                    raise RuntimeError(f"Untrained checkpoint is not numerically equivalent to published {role}")
                reference_errors[role]=max(float(np.max(np.abs(v-e.numpy()))) for v,e in zip(values,expected_outputs))
            checks["published_reference_equivalence"]={"status":"passed","max_absolute_errors":reference_errors}
    for path in [enc_path,dec_path,join_path]:
        onnx.checker.check_model(str(path))
    shutil.copyfile(TOKEN_FILE,output/"tokens.txt")
    shutil.copyfile(HERE/"keywords_two.txt",output/"keywords_two.txt")
    info = {"checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "onnx_format_check":"passed","pytorch_onnx_cpu_comparison":"passed",**checks,
            "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [enc_path,dec_path,join_path]},
            "deployed":False}
    (output/"export-info.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),**info},indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",default=str(CHECKPOINT))
    parser.add_argument("--output",required=True)
    parser.add_argument("--reference-dir")
    args = parser.parse_args()
    main(local_path(args.checkpoint),local_path(args.output),local_path(args.reference_dir) if args.reference_dir else None)
