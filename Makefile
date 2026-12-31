CC ?= cc
NASM ?= nasm
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic
BUILD ?= build
ifeq ($(shell uname -s),Darwin)
FORMAT = macho64
ARCH = -arch x86_64
else ifeq ($(BITS),32)
FORMAT = elf32
ARCH = -m32 -no-pie
else
FORMAT = elf64
ARCH = -m64
endif

.PHONY: all check clean shell numerics
all: shell numerics
shell: $(BUILD)/minish
numerics: $(BUILD)/integrate

$(BUILD):
	mkdir -p $@

$(BUILD)/minish: shell.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/curves-$(FORMAT).o: curves.asm | $(BUILD)
	$(NASM) -f $(FORMAT) $< -o $@

$(BUILD)/integrate: integrate.c $(BUILD)/curves-$(FORMAT).o | $(BUILD)
	$(CC) $(CFLAGS) $(ARCH) $^ -lm -o $@

$(BUILD)/chord: integrate.c $(BUILD)/curves-$(FORMAT).o | $(BUILD)
	$(CC) $(CFLAGS) $(ARCH) -DCHORD $^ -lm -o $@

check: all $(BUILD)/chord
	$(BUILD)/integrate --test
	$(BUILD)/chord --test
	python3 test_systems.py $(BUILD)

clean:
	$(RM) $(BUILD)/minish $(BUILD)/integrate $(BUILD)/chord $(BUILD)/curves-$(FORMAT).o
