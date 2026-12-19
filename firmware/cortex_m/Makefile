CC = arm-none-eabi-gcc
SIZE = arm-none-eabi-size
OBJDUMP = arm-none-eabi-objdump
PYTHON ?= ../../.venv/bin/python

.PHONY: all clean test_host test_suite

CFLAGS = -mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16 -O3 -Wall -ffunction-sections -fdata-sections --specs=nosys.specs
LDFLAGS = -Wl,--gc-sections -lm

SRCS = main.c ecg_infer.c
OBJS = $(SRCS:.c=.o)
TARGET = ecg_cortex_m4.elf

all: $(TARGET)

$(TARGET): $(SRCS) ecg_infer.h cnn_fp32_weights.h sample_ecg_beats.h
	$(CC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)
	$(SIZE) $(TARGET)
	@echo "=== CORTEX-M4 FLASH AND SRAM FOOTPRINT ==="
	$(SIZE) -B $(TARGET)

clean:
	rm -f $(OBJS) $(TARGET) test_host test_suite

test_host: $(SRCS)
	gcc -O3 -Wall $(SRCS) -o test_host -lm
	./test_host

test_suite: test_suite.c ecg_infer.c cnn_fp32_weights.h test_suite_data.bin sample_ecg_beats.h cnn_fp32_verification_manifest.json
	$(PYTHON) ../../src/export_firmware_test_data.py --verify-only
