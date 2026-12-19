#ifndef ECG_INFER_H
#define ECG_INFER_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#define NUM_CLASSES 5
#define INPUT_SAMPLES 198
#define INPUT_RR 2

// Memory arenas sized precisely to peak intermediate buffers:
// Stage 1 output: 16 channels * 99 samples = 1,584 floats
// Stage 2 output: 32 channels * 25 samples = 800 floats
#define ARENA_A_SIZE 1584
#define ARENA_B_SIZE 800

typedef struct {
    float arena_a[ARENA_A_SIZE];
    float arena_b[ARENA_B_SIZE];
    float logits[NUM_CLASSES];
    int predicted_class;
} ECG_InferenceState;

// Activation functions
static inline float relu_f(float x) {
    return x > 0.0f ? x : 0.0f;
}

// 1D Convolution with stride, padding, and bias
void conv1d_forward(
    const float *input, int in_channels, int in_length,
    const float *weights, const float *bias,
    int out_channels, int kernel_size, int stride, int padding,
    float *output
);

// 1D Batch Normalization
void batchnorm1d_forward(
    float *input, int channels, int length,
    const float *gamma, const float *beta,
    const float *mean, const float *var,
    float eps
);

// Max Pooling 1D
void maxpool1d_forward(
    const float *input, int channels, int in_length,
    int kernel_size, int stride,
    float *output
);

// Dense / Linear layer
void dense_forward(
    const float *input, int in_features,
    const float *weights, const float *bias,
    int out_features,
    float *output
);

// End-to-end 1D CNN Inference
int cnn_infer_beat(const float *ecg_samples, const float *rr_feats, float *out_logits);

#endif // ECG_INFER_H

