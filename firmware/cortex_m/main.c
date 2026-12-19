#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "ecg_infer.h"
#include "sample_ecg_beats.h"


int main(void) {
    const char *class_names[] = {"N (Normal)", "S (SVEB)", "V (VEB)", "F (Fusion)", "Q (Unknown)"};

    printf("========================================================\n");
    printf("ARM Cortex-M ECG Inference Testbench (C-Simulation)\n");
    printf("========================================================\n\n");

    // Test Beat 1: Class N
    float logits[NUM_CLASSES];
    int pred_n = cnn_infer_beat(sample_beat_N, sample_rr_N, logits);
    printf("Sample Beat N -> Predicted: Class %d (%s) | Expected: %d\n", pred_n, class_names[pred_n], sample_label_N);
    printf("  Logits: [%.2f, %.2f, %.2f, %.2f, %.2f]\n\n", logits[0], logits[1], logits[2], logits[3], logits[4]);

    // Test Beat 2: Class V
    int pred_v = cnn_infer_beat(sample_beat_V, sample_rr_V, logits);
    printf("Sample Beat V -> Predicted: Class %d (%s) | Expected: %d\n", pred_v, class_names[pred_v], sample_label_V);
    printf("  Logits: [%.2f, %.2f, %.2f, %.2f, %.2f]\n\n", logits[0], logits[1], logits[2], logits[3], logits[4]);

    // Verify model equivalence
    if (pred_n == sample_label_N && pred_v == sample_label_V) {
        printf("Inference verification completed successfully: All sample predictions match expected labels.\n");
        return 0;
    } else {
        printf("ERROR: Inference verification FAILED: Predictions do not match expected labels.\n");
        return 1;
    }
}
