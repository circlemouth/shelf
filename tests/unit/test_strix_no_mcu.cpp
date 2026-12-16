#include <shelf/kernels/fused/plamo3/megakernel.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/gpu_mcu/p2p/p2p_allreduce_mcu.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>

#include <cstdio>
#include <cstdlib>

int main() {
    using namespace shelf::runtime::gpu_mcu;
    static_assert(!kMcuImagesBuilt);
    const GpuMcuWorkerImage images[]{
        gpu_mcu_worker_image(),
        gpu_mcu_fsm_kernel_image(),
        gpu_mcu_moe_router_image(),
        gpu_mcu_exl3_grouped_image(),
        gpu_mcu_moe_combine_image(),
        gpu_mcu_bf16_linear_pair_image(),
        gpu_mcu_hyper_connection_image(),
        gpu_mcu_gdn_conv1d_image(),
        gpu_mcu_gdn_recurrence_image(),
        gpu_mcu_qsa_key_cache_image(),
        gpu_mcu_qsa_select_image(),
        gpu_mcu_qsa_sparse_image(),
        gpu_mcu_qwen4_verify_image(),
        gpu_mcu_qwen4_batch_decode_image(),
        gpu_mcu_qwen4_batch_decode_m16_image(),
        gpu_mcu_qwen4_mtp_draft_image(),
        gpu_mcu_head_screen_image(),
        gpu_mcu_mtp_batch_ops_image(),
        gpu_mcu_ple_gather_image(),
        gpu_mcu_p2p_allreduce_image(),
        shelf::qwen4::gpu_mcu_qwen4_batch_mtp_image(),
    };
    for (const auto& image : images) {
        if (image.data != nullptr || image.bytes != 0u) return 1;
    }
    setenv("SHELF_MCU", "1", 1);
    setenv("SHELF_MCU_TP_P2P", "1", 1);
    setenv("SHELF_MCU_MTP", "2", 1);
    if (mcu_p2p_tp2_opt_in_enabled() || mcu_mtp_resolved_mode() != 0u ||
        resolve_runtime_mcu_policy(0, false).master_enabled) return 1;
    using namespace shelf::kernel;
    if (plamo3_megakernel_supported() ||
        launch_plamo3_megakernel(Plamo3MegakernelArgs{}, nullptr) != hipErrorNotSupported)
        return 1;
    if (qwen4_35b_megakernel_supported() ||
        launch_qwen4_35b_megakernel(Qwen4_35bMegakernelArgs{}, nullptr) != hipErrorNotSupported)
        return 1;
    if (qwen4_35b_verify_megakernel_supported() ||
        launch_qwen4_35b_verify_megakernel(Qwen4_35bMegakernelArgs{}, nullptr) != hipErrorNotSupported)
        return 1;
    if (qwen4_flashnext_megakernel_supported() ||
        launch_qwen4_flashnext_megakernel(Qwen4FlashNextMegakernelArgs{}, nullptr) != hipErrorNotSupported)
        return 1;
    if (qwen4_flashnext_verify_megakernel_supported() ||
        launch_qwen4_flashnext_verify_megakernel(Qwen4FlashNextMegakernelArgs{}, nullptr) != hipErrorNotSupported)
        return 1;
    std::puts("PASS: gfx1151 has no MCU images, opt-in path or gfx12-only cooperative grids");
    return 0;
}
