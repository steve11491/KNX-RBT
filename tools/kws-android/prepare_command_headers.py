"""Cache pinned MIT-licensed ONNX Runtime 1.24.3 C API headers."""
from pathlib import Path
from prepare_tools import fetch
HEADERS={
    'onnxruntime_c_api.h':'9ed0d7054a4e74249467365b25b415d36f51a44a6349e2a994a1812e4723d1e2',
    'onnxruntime_ep_c_api.h':'e94ac3490697bdb107844fa9d403952ee7136134132a057eae5c1207b57ce352',
}


def main():
    runtime=Path(__file__).resolve().parent/'runtime';runtime.mkdir(exist_ok=True)
    for name,digest in HEADERS.items():
        fetch('https://raw.githubusercontent.com/microsoft/onnxruntime/v1.24.3/include/onnxruntime/core/session/'+name,runtime/name,'sha256',digest)


if __name__=='__main__':main()
