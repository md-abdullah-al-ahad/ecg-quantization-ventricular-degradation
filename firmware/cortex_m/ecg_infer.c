#include "ecg_infer.h"
#include <string.h>

void conv1d_forward(
    const float *input, int in_channels, int in_length,
    const float *weights, const float *bias,
    int out_channels, int kernel_size, int stride, int padding,
    float *output
) {
    int out_length = (in_length + 2 * padding - kernel_size) / stride + 1;

    for (int oc = 0; oc < out_channels; oc++) {
        float b = bias ? bias[oc] : 0.0f;
        for (int ol = 0; ol < out_length; ol++) {
            float sum = b;
            int in_start = ol * stride - padding;

            for (int ic = 0; ic < in_channels; ic++) {
                const float *w_ptr = &weights[(oc * in_channels + ic) * kernel_size];
                const float *in_ptr = &input[ic * in_length];

                for (int k = 0; k < kernel_size; k++) {
                    int pos = in_start + k;
                    if (pos >= 0 && pos < in_length) {
                        sum += in_ptr[pos] * w_ptr[k];
                    }
                }
            }
            output[oc * out_length + ol] = sum;
        }
    }
}

void batchnorm1d_forward(
    float *input, int channels, int length,
    const float *gamma, const float *beta,
    const float *mean, const float *var,
    float eps
) {
    for (int c = 0; c < channels; c++) {
        float inv_std = 1.0f / sqrtf(var[c] + eps);
        float scale = gamma[c] * inv_std;
        float shift = beta[c] - mean[c] * scale;
        float *ch_ptr = &input[c * length];
        for (int i = 0; i < length; i++) {
            ch_ptr[i] = ch_ptr[i] * scale + shift;
        }
    }
}

void maxpool1d_forward(
    const float *input, int channels, int in_length,
    int kernel_size, int stride,
    float *output
) {
    int out_length = (in_length - kernel_size) / stride + 1;
    for (int c = 0; c < channels; c++) {
        const float *in_ch = &input[c * in_length];
        float *out_ch = &output[c * out_length];

        for (int ol = 0; ol < out_length; ol++) {
            int start = ol * stride;
            float max_val = in_ch[start];
            for (int k = 1; k < kernel_size; k++) {
                if (in_ch[start + k] > max_val) {
                    max_val = in_ch[start + k];
                }
            }
            out_ch[ol] = max_val;
        }
    }
}

void dense_forward(
    const float *input, int in_features,
    const float *weights, const float *bias,
    int out_features,
    float *output
) {
    for (int of = 0; of < out_features; of++) {
        float sum = bias ? bias[of] : 0.0f;
        const float *w_row = &weights[of * in_features];
        for (int inf = 0; inf < in_features; inf++) {
            sum += input[inf] * w_row[inf];
        }
        output[of] = sum;
    }
}

#include "cnn_fp32_weights.h"

// Static state matching Cortex-M SRAM layout
static ECG_InferenceState g_state;

int cnn_infer_beat(const float *ecg_samples, const float *rr_feats, float *out_logits) {
    // Stage 1: Conv1D (1 -> 16, k=7, s=2, p=3) -> BatchNorm1D -> ReLU -> MaxPool1D (k=2, s=2)
    // Input: (1, 198), Output: (16, 99)
    float *buf_stage1 = g_state.arena_a; // 16 * 99 = 1,584 floats
    conv1d_forward(
        ecg_samples, 1, 198,
        stage1_0_weight, stage1_0_bias,
        16, 7, 2, 3,
        buf_stage1
    );
    batchnorm1d_forward(buf_stage1, 16, 99, stage1_1_weight, stage1_1_bias, stage1_1_running_mean, stage1_1_running_var, 1e-5f);
    for (int i = 0; i < 16 * 99; i++) {
        buf_stage1[i] = relu_f(buf_stage1[i]);
    }

    // MaxPool1D (k=2, s=2): 99 -> 49
    float *buf_pool1 = g_state.arena_b; // 16 * 49 = 784 floats
    maxpool1d_forward(buf_stage1, 16, 99, 2, 2, buf_pool1);

    // Stage 2: Conv1D (16 -> 32, k=5, s=2, p=2) -> BatchNorm1D -> ReLU -> MaxPool1D (k=2, s=2)
    // Input: (16, 49), Output: (32, 25)
    float *buf_stage2 = g_state.arena_a; // 32 * 25 = 800 floats
    conv1d_forward(
        buf_pool1, 16, 49,
        stage2_0_weight, stage2_0_bias,
        32, 5, 2, 2,
        buf_stage2
    );
    batchnorm1d_forward(buf_stage2, 32, 25, stage2_1_weight, stage2_1_bias, stage2_1_running_mean, stage2_1_running_var, 1e-5f);
    for (int i = 0; i < 32 * 25; i++) {
        buf_stage2[i] = relu_f(buf_stage2[i]);
    }

    // MaxPool1D (k=2, s=2): 25 -> 12
    float *buf_pool2 = g_state.arena_b; // 32 * 12 = 384 floats
    maxpool1d_forward(buf_stage2, 32, 25, 2, 2, buf_pool2);

    // Stage 3: Conv1D (32 -> 64, k=3, s=1, p=1) -> BatchNorm1D -> ReLU -> AdaptiveAvgPool1D (to 1)
    // Input: (32, 12), Output: (64, 12)
    float *buf_stage3 = g_state.arena_a; // 64 * 12 = 768 floats
    conv1d_forward(
        buf_pool2, 32, 12,
        stage3_0_weight, stage3_0_bias,
        64, 3, 1, 1,
        buf_stage3
    );
    batchnorm1d_forward(buf_stage3, 64, 12, stage3_1_weight, stage3_1_bias, stage3_1_running_mean, stage3_1_running_var, 1e-5f);
    for (int i = 0; i < 64 * 12; i++) {
        buf_stage3[i] = relu_f(buf_stage3[i]);
    }

    // AdaptiveAvgPool1D to 1: (64, 12) -> (64)
    float conv_feats[64];
    for (int c = 0; c < 64; c++) {
        float avg = 0.0f;
        for (int l = 0; l < 12; l++) {
            avg += buf_stage3[c * 12 + l];
        }
        conv_feats[c] = avg / 12.0f;
    }

    // RR projection: Linear (2 -> 16) + ReLU
    float rr_proj[16];
    dense_forward(rr_feats, 2, rr_fc_0_weight, rr_fc_0_bias, 16, rr_proj);
    for (int i = 0; i < 16; i++) {
        rr_proj[i] = relu_f(rr_proj[i]);
    }

    // Concatenate conv_feats (64) + rr_proj (16) = combined (80)
    float combined[80];
    for (int i = 0; i < 64; i++) combined[i] = conv_feats[i];
    for (int i = 0; i < 16; i++) combined[64 + i] = rr_proj[i];

    // Classifier Dense 1: Linear (80 -> 32) + ReLU
    float hidden[32];
    dense_forward(combined, 80, classifier_0_weight, classifier_0_bias, 32, hidden);
    for (int i = 0; i < 32; i++) {
        hidden[i] = relu_f(hidden[i]);
    }

    // Classifier Dense 2: Linear (32 -> 5)
    dense_forward(hidden, 32, classifier_3_weight, classifier_3_bias, 5, out_logits);

    // Argmax
    int best_cls = 0;
    float max_val = out_logits[0];
    for (int c = 1; c < NUM_CLASSES; c++) {
        if (out_logits[c] > max_val) {
            max_val = out_logits[c];
            best_cls = c;
        }
    }
    return best_cls;
}

