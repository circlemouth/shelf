#include <shelf/kernels/fused/plamo3/megakernel.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>

// The normal per-operation path is available; never admit a gfx12-only
// cooperative grid here, even if a caller forces a low-level launch.
namespace shelf::kernel {

bool plamo3_megakernel_supported() { return false; }
hipError_t launch_plamo3_megakernel(const Plamo3MegakernelArgs&, hipStream_t) {
    return hipErrorNotSupported;
}

bool qwen4_35b_megakernel_supported() { return false; }
hipError_t launch_qwen4_35b_megakernel(const Qwen4_35bMegakernelArgs&, hipStream_t) {
    return hipErrorNotSupported;
}

bool qwen4_35b_verify_megakernel_supported() { return false; }
hipError_t launch_qwen4_35b_verify_megakernel(const Qwen4_35bMegakernelArgs&, hipStream_t) {
    return hipErrorNotSupported;
}

bool qwen4_flashnext_megakernel_supported() { return false; }
hipError_t launch_qwen4_flashnext_megakernel(const Qwen4FlashNextMegakernelArgs&, hipStream_t) {
    return hipErrorNotSupported;
}

bool qwen4_flashnext_verify_megakernel_supported() { return false; }
hipError_t launch_qwen4_flashnext_verify_megakernel(const Qwen4FlashNextMegakernelArgs&, hipStream_t) {
    return hipErrorNotSupported;
}

}  // namespace shelf::kernel
