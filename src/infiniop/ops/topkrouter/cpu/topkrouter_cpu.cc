#include "topkrouter_cpu.h"
#include "../../../devices/cpu/common_cpu.h"
#include "../../../reduce/cpu/reduce.h"

namespace op::topkrouter::cpu {

Descriptor::~Descriptor() {}

// infiniStatus_t Descriptor::create(
//     infiniopHandle_t handle,
//     Descriptor **desc_ptr,
//     infiniopTensorDescriptor_t x_desc,
//     infiniopTensorDescriptor_t correction_bias_desc) {

//     printf("infiniStatus_t Descriptor::create   cpu not \n");
//     return INFINI_STATUS_NOT_IMPLEMENTED;
// }

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t x_desc,
    infiniopTensorDescriptor_t correction_bias_desc) {
    auto result = TopkrouterInfo::create(x_desc);
    CHECK_RESULT(result);
    auto info = result.take();

    if (info.x_strides[1] != 1) {
        return INFINI_STATUS_BAD_TENSOR_STRIDES;
    }

    *desc_ptr = new Descriptor(
        nullptr,
        std::move(info),
        0,
        handle->device, handle->device_id);
    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(
    void *workspace,
    size_t workspace_size,
    float *values, int *indices, void *x, float *correction_bias,
    float routed_scaling_factor,
    size_t topk,
    void *stream) const {

    // size_t N = _info.N;
    // size_t width = _info.width; // 256

    // size_t n_routed_experts = 256;
    // size_t n_group = 8;
    // size_t topk_group = 4;

    // if (256 == width) {
    //     launch_topkrouter<256>(values, indices, x, correction_bias, routed_scaling_factor, N, width, topk, _info.xtype, cuda_stream);
    // } else {
    //     return INFINI_STATUS_INTERNAL_ERROR;
    // }

    return INFINI_STATUS_SUCCESS;
}
} // namespace op::topkrouter::cpu

// infiniStatus_t Descriptor::calculate(
//     void *workspace, size_t workspace_size,
//     void *y, const void *x, const void *w,
//     void *stream) const {
//     if (_info.atype == INFINI_DTYPE_F16) {
//         if (_info.wtype == INFINI_DTYPE_F16) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (fp16_t *)y, (const fp16_t *)x, (const fp16_t *)w));
//         } else if (_info.wtype == INFINI_DTYPE_F32) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (fp16_t *)y, (const fp16_t *)x, (const float *)w));
//         } else if (_info.wtype == INFINI_DTYPE_BF16) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (fp16_t *)y, (const fp16_t *)x, (const bf16_t *)w));
//         } else {
//             return INFINI_STATUS_BAD_TENSOR_DTYPE;
//         }
//     } else if (_info.atype == INFINI_DTYPE_BF16) {
//         if (_info.wtype == INFINI_DTYPE_BF16) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (bf16_t *)y, (const bf16_t *)x, (const bf16_t *)w));
//         } else if (_info.wtype == INFINI_DTYPE_F32) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (bf16_t *)y, (const bf16_t *)x, (const float *)w));
//         } else if (_info.wtype == INFINI_DTYPE_F16) {
//             CHECK_STATUS(rmsnormHalfPrecision(&_info, (bf16_t *)y, (const bf16_t *)x, (const fp16_t *)w));
//         } else {
//             return INFINI_STATUS_BAD_TENSOR_DTYPE;
//         }
//     } else if (_info.atype == INFINI_DTYPE_F32) {
//         CHECK_STATUS(rmsnorm(&_info, (float *)y, (const float *)x, (const float *)w));
//     } else if (_info.atype == INFINI_DTYPE_F64) {
//         CHECK_STATUS(rmsnorm(&_info, (double *)y, (const double *)x, (const double *)w));
//     } else {
//         return INFINI_STATUS_BAD_TENSOR_DTYPE;
//     }

//     return INFINI_STATUS_SUCCESS;
// }