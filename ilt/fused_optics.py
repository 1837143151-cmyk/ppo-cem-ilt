"""Exact-operation-order FP32 optical energy kernel; all three FFTs are retained.

Fuse abs(complex)->square->scale, retaining hypotf and two rounded FP32
multiplications. Leave torch.sum and every FFT/sigmoid unchanged. No fast math,
reduced precision, dose reuse, optical-kernel pruning or changed reduction order.
NVRTC is bundled with the installed PyTorch CUDA runtime; no system install.
"""

import ctypes as c
from pathlib import Path
import types
import torch

SOURCE = r"""
extern "C" __global__ void weighted_energy(
    const float2* field, const float* scales, float* output,
    unsigned long long n, unsigned long long plane) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float2 z = field[i];
        float magnitude = hypotf(z.x, z.y);
        float squared = __fmul_rn(magnitude, magnitude);
        output[i] = __fmul_rn(scales[i / plane], squared);
    }
}
"""


class EnergyKernel:
    def __init__(self):
        # The Driver API needs the same current primary context as PyTorch.
        torch.empty(1, device=torch.device("cuda", torch.cuda.current_device()))
        self.driver = c.CDLL("libcuda.so.1")
        runtime = (
            Path(torch.__file__).resolve().parent.parent
            / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"
        )
        self.nvrtc = c.CDLL(str(runtime))
        program = c.c_void_p()
        self._rtc(
            self.nvrtc.nvrtcCreateProgram(
                c.byref(program), SOURCE.encode(), b"energy.cu", 0, None, None
            )
        )
        major, minor = torch.cuda.get_device_capability()
        options = (c.c_char_p * 2)(
            "--gpu-architecture=compute_{}{}".format(major, minor).encode(),
            b"--std=c++11",
        )
        status = self.nvrtc.nvrtcCompileProgram(program, 2, options)
        length = c.c_size_t()
        self.nvrtc.nvrtcGetProgramLogSize(program, c.byref(length))
        log = c.create_string_buffer(length.value)
        self.nvrtc.nvrtcGetProgramLog(program, log)
        if status:
            raise RuntimeError("NVRTC compilation failed: " + log.value.decode())
        length = c.c_size_t()
        self._rtc(self.nvrtc.nvrtcGetPTXSize(program, c.byref(length)))
        ptx = c.create_string_buffer(length.value)
        self._rtc(self.nvrtc.nvrtcGetPTX(program, ptx))
        self._rtc(self.nvrtc.nvrtcDestroyProgram(c.byref(program)))
        self.module = c.c_void_p()
        self._cuda(self.driver.cuModuleLoadData(c.byref(self.module), ptx))
        self.function = c.c_void_p()
        self._cuda(
            self.driver.cuModuleGetFunction(
                c.byref(self.function), self.module, b"weighted_energy"
            )
        )
        self.ptx = ptx.value.decode()

    def _rtc(self, code):
        if code:
            raise RuntimeError("NVRTC error {}".format(code))

    def _cuda(self, code):
        if code:
            message = c.c_char_p()
            self.driver.cuGetErrorString(code, c.byref(message))
            raise RuntimeError("CUDA driver error {}: {}".format(code, message.value))

    def __call__(self, field, scales):
        assert (
            field.dtype == torch.complex64 and field.is_contiguous() and field.ndim == 3
        )
        assert scales.dtype == torch.float32 and scales.is_contiguous()
        assert field.device == scales.device and field.is_cuda
        assert field.shape[0] <= scales.numel()
        output = torch.empty(field.shape, device=field.device, dtype=torch.float32)
        n = field.numel()
        args = [
            c.c_void_p(field.data_ptr()),
            c.c_void_p(scales.data_ptr()),
            c.c_void_p(output.data_ptr()),
            c.c_ulonglong(n),
            c.c_ulonglong(field.shape[1] * field.shape[2]),
        ]
        params = (c.c_void_p * len(args))(
            *[c.cast(c.byref(arg), c.c_void_p) for arg in args]
        )
        stream = c.c_void_p(torch.cuda.current_stream(field.device).cuda_stream)
        self._cuda(
            self.driver.cuLaunchKernel(
                self.function,
                c.c_uint((n + 255) // 256),
                c.c_uint(1),
                c.c_uint(1),
                c.c_uint(256),
                c.c_uint(1),
                c.c_uint(1),
                c.c_uint(0),
                stream,
                params,
                None,
            )
        )
        return output


def install(simulator):
    from pylitho import exact

    energy = EnergyKernel()

    def forward(self, mask):
        assert not torch.is_grad_enabled(), "Fused optics is for inference only"
        assert mask.ndim == 2 and mask.dtype == torch.float32
        cfg = self._config
        aerial = []
        for dose, kind in [
            ("DoseNom", "focus"),
            ("DoseMax", "focus"),
            ("DoseMin", "defocus"),
        ]:
            kernel = self._kernels[kind]
            field = exact._convMask(
                mask, cfg[dose], kernel.kernels, kernel.scales, cfg["KernelNum"]
            )
            weighted = energy(field, kernel.scales[: cfg["KernelNum"]])
            aerial.append(torch.sum(weighted, dim=0))
        return tuple(
            torch.sigmoid(cfg["PrintSteepness"] * (x - cfg["TargetDensity"]))
            for x in aerial
        )

    simulator._original_inference_forward = simulator.forward
    simulator._energy_kernel = energy
    simulator.forward = types.MethodType(forward, simulator)
    return simulator
