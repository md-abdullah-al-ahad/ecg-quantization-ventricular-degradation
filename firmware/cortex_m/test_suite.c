#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "ecg_infer.h"
#include "cnn_fp32_weights.h"

#define EXPECTED_MAGIC 0x45434754 // "ECGT"

typedef struct {
    const char *name;
    int size;
    float max_diff;
    float mean_diff;
    int passed;
} LayerCheckResult;

static float compute_max_and_mean_diff(const float *a, const float *b, int len, float *out_mean) {
    float max_d = 0.0f;
    double sum_d = 0.0;
    for (int i = 0; i < len; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > max_d) max_d = d;
        sum_d += d;
    }
    if (out_mean) *out_mean = (float)(sum_d / len);
    return max_d;
}

int main(int argc, char **argv) {
    const char *bin_paths[] = {
        "test_suite_data.bin",
        "firmware/cortex_m/test_suite_data.bin",
        "../cortex_m/test_suite_data.bin",
        NULL
    };
    FILE *fp = NULL;
    for (int i = 0; bin_paths[i] != NULL; i++) {
        fp = fopen(bin_paths[i], "rb");
        if (fp) {
            printf("[TEST SUITE] Opened dataset: %s\n", bin_paths[i]);
            break;
        }
    }
    if (!fp) {
        fprintf(stderr, "FATAL: Could not locate test_suite_data.bin\n");
        return 1;
    }

    // Read header
    uint32_t header[5];
    if (fread(header, sizeof(uint32_t), 5, fp) != 5) {
        fprintf(stderr, "FATAL: Failed reading header\n");
        fclose(fp);
        return 1;
    }

    uint32_t magic = header[0];
    uint32_t n_beats = header[1];
    uint32_t ecg_len = header[2];
    uint32_t rr_len = header[3];
    uint32_t num_classes = header[4];

    if (magic != EXPECTED_MAGIC) {
        fprintf(stderr, "FATAL: Header magic mismatch (got 0x%08X, expected 0x%08X)\n", magic, EXPECTED_MAGIC);
        fclose(fp);
        return 1;
    }

    printf("[TEST SUITE] Header verified: n_beats=%u, ecg_len=%u, rr_len=%u, num_classes=%u\n",
           n_beats, ecg_len, rr_len, num_classes);

    // Allocate intermediate Beat 0 buffers
    float ref_s1_conv[1584];
    float ref_s1_bn[1584];
    float ref_s1_relu[1584];
    float ref_s1_pool[784];
    float ref_s2_conv[800];
    float ref_s2_bn[800];
    float ref_s2_relu[800];
    float ref_s2_pool[384];
    float ref_s3_conv[768];
    float ref_s3_bn[768];
    float ref_s3_relu[768];
    float ref_s3_pool[64];
    float ref_rr_feat[16];
    float ref_dense1[32];
    float ref_dense2_logits[5];

    if (fread(ref_s1_conv, sizeof(float), 1584, fp) != 1584 ||
        fread(ref_s1_bn, sizeof(float), 1584, fp) != 1584 ||
        fread(ref_s1_relu, sizeof(float), 1584, fp) != 1584 ||
        fread(ref_s1_pool, sizeof(float), 784, fp) != 784 ||
        fread(ref_s2_conv, sizeof(float), 800, fp) != 800 ||
        fread(ref_s2_bn, sizeof(float), 800, fp) != 800 ||
        fread(ref_s2_relu, sizeof(float), 800, fp) != 800 ||
        fread(ref_s2_pool, sizeof(float), 384, fp) != 384 ||
        fread(ref_s3_conv, sizeof(float), 768, fp) != 768 ||
        fread(ref_s3_bn, sizeof(float), 768, fp) != 768 ||
        fread(ref_s3_relu, sizeof(float), 768, fp) != 768 ||
        fread(ref_s3_pool, sizeof(float), 64, fp) != 64 ||
        fread(ref_rr_feat, sizeof(float), 16, fp) != 16 ||
        fread(ref_dense1, sizeof(float), 32, fp) != 32 ||
        fread(ref_dense2_logits, sizeof(float), 5, fp) != 5) {
        fprintf(stderr, "FATAL: Failed reading Beat 0 reference intermediate activations\n");
        fclose(fp);
        return 1;
    }

    // Allocate batch test data
    float *X_test = (float *)malloc(n_beats * ecg_len * sizeof(float));
    float *rr_test = (float *)malloc(n_beats * rr_len * sizeof(float));
    int32_t *y_test = (int32_t *)malloc(n_beats * sizeof(int32_t));
    int32_t *pytorch_preds = (int32_t *)malloc(n_beats * sizeof(int32_t));
    float *pytorch_logits = (float *)malloc(n_beats * num_classes * sizeof(float));

    if (!X_test || !rr_test || !y_test || !pytorch_preds || !pytorch_logits) {
        fprintf(stderr, "FATAL: Out of memory allocating batch arrays\n");
        fclose(fp);
        return 1;
    }

    if (fread(X_test, sizeof(float), n_beats * ecg_len, fp) != n_beats * ecg_len ||
        fread(rr_test, sizeof(float), n_beats * rr_len, fp) != n_beats * rr_len ||
        fread(y_test, sizeof(int32_t), n_beats, fp) != n_beats ||
        fread(pytorch_preds, sizeof(int32_t), n_beats, fp) != n_beats ||
        fread(pytorch_logits, sizeof(float), n_beats * num_classes, fp) != n_beats * num_classes) {
        fprintf(stderr, "FATAL: Failed reading batch test data\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);
    printf("[TEST SUITE] Successfully loaded %u test beats from binary image\n\n", n_beats);

    // =========================================================================
    // PART 1: Beat 0 Intermediate Layer Activation Checks
    // =========================================================================
    printf("==================================================================\n");
    printf("PART 1: INTERMEDIATE ACTIVATION NUMERICAL EQUIVALENCE (BEAT 0)\n");
    printf("==================================================================\n");

    float c_s1_conv[1584];
    float c_s1_bn[1584];
    float c_s1_relu[1584];
    float c_s1_pool[784];
    float c_s2_conv[800];
    float c_s2_bn[800];
    float c_s2_relu[800];
    float c_s2_pool[384];
    float c_s3_conv[768];
    float c_s3_bn[768];
    float c_s3_relu[768];
    float c_s3_pool[64];
    float c_rr_feat[16];
    float c_dense1[32];
    float c_dense2_logits[5];

    // Stage 1
    conv1d_forward(X_test, 1, 198, stage1_0_weight, stage1_0_bias, 16, 7, 2, 3, c_s1_conv);
    memcpy(c_s1_bn, c_s1_conv, sizeof(c_s1_conv));
    batchnorm1d_forward(c_s1_bn, 16, 99, stage1_1_weight, stage1_1_bias, stage1_1_running_mean, stage1_1_running_var, 1e-5f);
    for (int i = 0; i < 1584; i++) c_s1_relu[i] = relu_f(c_s1_bn[i]);
    maxpool1d_forward(c_s1_relu, 16, 99, 2, 2, c_s1_pool);

    // Stage 2
    conv1d_forward(c_s1_pool, 16, 49, stage2_0_weight, stage2_0_bias, 32, 5, 2, 2, c_s2_conv);
    memcpy(c_s2_bn, c_s2_conv, sizeof(c_s2_conv));
    batchnorm1d_forward(c_s2_bn, 32, 25, stage2_1_weight, stage2_1_bias, stage2_1_running_mean, stage2_1_running_var, 1e-5f);
    for (int i = 0; i < 800; i++) c_s2_relu[i] = relu_f(c_s2_bn[i]);
    maxpool1d_forward(c_s2_relu, 32, 25, 2, 2, c_s2_pool);

    // Stage 3
    conv1d_forward(c_s2_pool, 32, 12, stage3_0_weight, stage3_0_bias, 64, 3, 1, 1, c_s3_conv);
    memcpy(c_s3_bn, c_s3_conv, sizeof(c_s3_conv));
    batchnorm1d_forward(c_s3_bn, 64, 12, stage3_1_weight, stage3_1_bias, stage3_1_running_mean, stage3_1_running_var, 1e-5f);
    for (int i = 0; i < 768; i++) c_s3_relu[i] = relu_f(c_s3_bn[i]);

    // AdaptiveAvgPool
    for (int c = 0; c < 64; c++) {
        float avg = 0.0f;
        for (int l = 0; l < 12; l++) avg += c_s3_relu[c * 12 + l];
        c_s3_pool[c] = avg / 12.0f;
    }

    // RR projection
    dense_forward(rr_test, 2, rr_fc_0_weight, rr_fc_0_bias, 16, c_rr_feat);
    for (int i = 0; i < 16; i++) c_rr_feat[i] = relu_f(c_rr_feat[i]);

    // Combined
    float c_combined[80];
    memcpy(c_combined, c_s3_pool, 64 * sizeof(float));
    memcpy(c_combined + 64, c_rr_feat, 16 * sizeof(float));

    // Classifier Dense 1
    dense_forward(c_combined, 80, classifier_0_weight, classifier_0_bias, 32, c_dense1);
    for (int i = 0; i < 32; i++) c_dense1[i] = relu_f(c_dense1[i]);

    // Classifier Dense 2
    dense_forward(c_dense1, 32, classifier_3_weight, classifier_3_bias, 5, c_dense2_logits);

    LayerCheckResult layer_checks[] = {
        {"Stage1 Conv1D", 1584, 0.0f, 0.0f, 0},
        {"Stage1 BatchNorm", 1584, 0.0f, 0.0f, 0},
        {"Stage1 ReLU", 1584, 0.0f, 0.0f, 0},
        {"Stage1 MaxPool", 784, 0.0f, 0.0f, 0},
        {"Stage2 Conv1D", 800, 0.0f, 0.0f, 0},
        {"Stage2 BatchNorm", 800, 0.0f, 0.0f, 0},
        {"Stage2 ReLU", 800, 0.0f, 0.0f, 0},
        {"Stage2 MaxPool", 384, 0.0f, 0.0f, 0},
        {"Stage3 Conv1D", 768, 0.0f, 0.0f, 0},
        {"Stage3 BatchNorm", 768, 0.0f, 0.0f, 0},
        {"Stage3 ReLU", 768, 0.0f, 0.0f, 0},
        {"Stage3 AvgPool", 64, 0.0f, 0.0f, 0},
        {"RR Projection", 16, 0.0f, 0.0f, 0},
        {"Classifier Dense1", 32, 0.0f, 0.0f, 0},
        {"Classifier Dense2 Logits", 5, 0.0f, 0.0f, 0}
    };

    const float *layer_c_ptrs[] = {
        c_s1_conv, c_s1_bn, c_s1_relu, c_s1_pool,
        c_s2_conv, c_s2_bn, c_s2_relu, c_s2_pool,
        c_s3_conv, c_s3_bn, c_s3_relu, c_s3_pool,
        c_rr_feat, c_dense1, c_dense2_logits
    };

    const float *layer_ref_ptrs[] = {
        ref_s1_conv, ref_s1_bn, ref_s1_relu, ref_s1_pool,
        ref_s2_conv, ref_s2_bn, ref_s2_relu, ref_s2_pool,
        ref_s3_conv, ref_s3_bn, ref_s3_relu, ref_s3_pool,
        ref_rr_feat, ref_dense1, ref_dense2_logits
    };

    int num_layer_checks = sizeof(layer_checks) / sizeof(layer_checks[0]);
    int intermediate_passed = 1;

    printf("%-26s | %-8s | %-12s | %-12s | %-6s\n", "Layer", "Size", "Max Diff", "Mean Diff", "Status");
    printf("------------------------------------------------------------------\n");

    for (int l = 0; l < num_layer_checks; l++) {
        layer_checks[l].max_diff = compute_max_and_mean_diff(
            layer_c_ptrs[l], layer_ref_ptrs[l], layer_checks[l].size, &layer_checks[l].mean_diff
        );
        layer_checks[l].passed = (layer_checks[l].max_diff < 1e-4f);
        if (!layer_checks[l].passed) intermediate_passed = 0;

        printf("%-26s | %-8d | %-12.2e | %-12.2e | %s\n",
               layer_checks[l].name, layer_checks[l].size,
               layer_checks[l].max_diff, layer_checks[l].mean_diff,
               layer_checks[l].passed ? "PASS" : "FAIL");
    }
    printf("------------------------------------------------------------------\n");
    printf("Beat 0 Intermediate Verification: %s\n\n", intermediate_passed ? "PASSED ALL CHECKS" : "FAILED");

    // =========================================================================
    // PART 2: Full 1,000-beat Test Suite Evaluation
    // =========================================================================
    printf("==================================================================\n");
    printf("PART 2: BATCH INFERENCE ON %u REAL HELD-OUT TEST BEATS\n", n_beats);
    printf("==================================================================\n");

    int pred_matches = 0;
    int c_correct = 0;
    int pytorch_correct = 0;
    float max_logit_diff = 0.0f;
    double sum_logit_diff = 0.0;
    uint64_t total_logits_tested = (uint64_t)n_beats * num_classes;

    for (uint32_t i = 0; i < n_beats; i++) {
        float beat_logits[5];
        int c_pred = cnn_infer_beat(&X_test[i * ecg_len], &rr_test[i * rr_len], beat_logits);

        int pt_pred = pytorch_preds[i];
        int gt_label = y_test[i];

        if (c_pred == pt_pred) pred_matches++;
        if (c_pred == gt_label) c_correct++;
        if (pt_pred == gt_label) pytorch_correct++;

        for (uint32_t c = 0; c < num_classes; c++) {
            float d = fabsf(beat_logits[c] - pytorch_logits[i * num_classes + c]);
            if (d > max_logit_diff) max_logit_diff = d;
            sum_logit_diff += d;
        }
    }

    double agreement_pct = (100.0 * pred_matches) / n_beats;
    double c_acc_pct = (100.0 * c_correct) / n_beats;
    double pt_acc_pct = (100.0 * pytorch_correct) / n_beats;
    double mean_logit_diff = sum_logit_diff / total_logits_tested;

    printf("Total beats evaluated               : %u\n", n_beats);
    printf("PyTorch prediction matches          : %d / %u (%.2f%%)\n", pred_matches, n_beats, agreement_pct);
    printf("C Host Inference Accuracy           : %d / %u (%.2f%%)\n", c_correct, n_beats, c_acc_pct);
    printf("PyTorch Reference Accuracy          : %d / %u (%.2f%%)\n", pytorch_correct, n_beats, pt_acc_pct);
    printf("Max absolute logit error            : %.2e\n", max_logit_diff);
    printf("Mean absolute logit error           : %.2e\n", mean_logit_diff);
    printf("Total logit comparisons             : %llu\n", (unsigned long long)total_logits_tested);
    printf("==================================================================\n");

    int batch_passed = (pred_matches == (int)n_beats) && (max_logit_diff < 1e-4f);
    int overall_pass = intermediate_passed && batch_passed;

    printf("OVERALL FIRMWARE VERIFICATION STATUS: %s\n", overall_pass ? "SUCCESS (PASS)" : "FAILURE (FAIL)");
    printf("==================================================================\n\n");

    // Write JSON results
    const char *out_json_paths[] = {
        "../../results/firmware_verification_results.json",
        "results/firmware_verification_results.json",
        NULL
    };
    FILE *jfp = NULL;
    for (int i = 0; out_json_paths[i] != NULL; i++) {
        jfp = fopen(out_json_paths[i], "w");
        if (jfp) {
            printf("[TEST SUITE] Writing JSON verification results to %s\n", out_json_paths[i]);
            break;
        }
    }

    if (jfp) {
        fprintf(jfp, "{\n");
        fprintf(jfp, "  \"status\": \"%s\",\n", overall_pass ? "PASS" : "FAIL");
        fprintf(jfp, "  \"checkpoint_sha256\": \"%s\",\n", ECG_FP32_CHECKPOINT_SHA256);
        fprintf(jfp, "  \"total_beats_tested\": %u,\n", n_beats);
        fprintf(jfp, "  \"pytorch_prediction_matches\": %d,\n", pred_matches);
        fprintf(jfp, "  \"pytorch_prediction_agreement_pct\": %.4f,\n", agreement_pct);
        fprintf(jfp, "  \"c_accuracy_pct\": %.4f,\n", c_acc_pct);
        fprintf(jfp, "  \"pytorch_accuracy_pct\": %.4f,\n", pt_acc_pct);
        fprintf(jfp, "  \"max_logit_abs_difference\": %.8e,\n", max_logit_diff);
        fprintf(jfp, "  \"mean_logit_abs_difference\": %.8e,\n", mean_logit_diff);
        fprintf(jfp, "  \"intermediate_layer_checks\": [\n");
        for (int l = 0; l < num_layer_checks; l++) {
            fprintf(jfp, "    {\"layer\": \"%s\", \"size\": %d, \"max_diff\": %.8e, \"mean_diff\": %.8e, \"passed\": %s}%s\n",
                    layer_checks[l].name, layer_checks[l].size,
                    layer_checks[l].max_diff, layer_checks[l].mean_diff,
                    layer_checks[l].passed ? "true" : "false",
                    (l == num_layer_checks - 1) ? "" : ",");
        }
        fprintf(jfp, "  ]\n");
        fprintf(jfp, "}\n");
        fclose(jfp);
    } else {
        fprintf(stderr, "WARNING: Could not open output JSON file for writing\n");
    }

    // Cleanup
    free(X_test);
    free(rr_test);
    free(y_test);
    free(pytorch_preds);
    free(pytorch_logits);

    return overall_pass ? 0 : 1;
}
